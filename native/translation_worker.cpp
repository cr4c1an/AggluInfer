// SPDX-License-Identifier: Apache-2.0
// Incremental translation with source-state reuse and historical drafts.
#include "llm/llm.hpp"
#include "llmconfig.hpp"
#include "core/KVMeta.hpp"
#include "core/TensorUtils.hpp"
#include "core/Backend.hpp"
#include "json.hpp"
#include "RetranslationGate.hpp"
#include "runtime_api.h"
#include <limits>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <map>
#include <memory>
#include <stdexcept>
#include <unistd.h>

using namespace MNN::Express;
using MNN::Transformer::Llm;
using MNN::Transformer::LlmConfig;
using MNN::Transformer::LlmStatus;
using json=nlohmann::json;
using Clock=std::chrono::steady_clock;
static double elapsed(Clock::time_point t) { return std::chrono::duration<double,std::milli>(Clock::now()-t).count(); }

struct Target { std::vector<int> top; std::vector<double> gaps; int rows=0; };

class Model : public Llm {
public:
    Model(const char* path) : Llm(std::make_shared<LlmConfig>(path)) {}
    std::vector<int> targetVocab,selectedTrace;
    std::vector<std::vector<int>> previousTranslations;
    json selectionRoutes=json::object();
    bool selectionIsInt=false;
    std::vector<int> cachedSource;
    size_t sourceId=0,sourceBytes=0;
    bool isNpu() const {return mConfig->backend_type()=="hexagon";}
    void mConfigForSourceSave(size_t id){mMeta->state_checkpoint=MNN::KVMeta::SaveStateCheckpoint;mMeta->state_checkpoint_id=id;}
    size_t restoreSource(const std::vector<int>& ids,size_t prefix,bool enabled){
        if(isNpu()) {
            // A source rewind invalidates the prefill execution plan, not its shared KV/GDN state.
            // Clone from the stable base; only one request's mutable prefill plan stays resident.
            mRuntimeManager->setHintPtr(MNN::Interpreter::KVCACHE_INFO,mMeta.get());
            mModulePool[{mPrefillKey,false}].reset(Module::clone(mModule.get()));
        }
        const bool hit=enabled && prefix>0 && !cachedSource.empty() && cachedSource.size()<=prefix && ids.size()>cachedSource.size() && std::equal(cachedSource.begin(),cachedSource.end(),ids.begin());
        if(!hit){begin();cachedSource.clear();return 0;}
        prefix=cachedSource.size();
        if(history()<prefix)throw std::runtime_error("source KV discarded");
        if(isNpu()){
            int count=AggluInferSourceState(mMeta.get(),sourceId,prefix,0,&sourceBytes);
            if(count!=18)throw std::runtime_error("source restore failed "+std::to_string(count));
            // Retain the erase request until Attention's KV manager consumes it.
            mMeta->remove=mMeta->previous-prefix;mMeta->add=0;mMeta->reserve=nullptr;mMeta->n_reserve=0;mMeta->state_checkpoint=MNN::KVMeta::NoStateCheckpoint;
        }else{
            mMeta->remove=mMeta->previous-prefix;mMeta->reserve=nullptr;mMeta->n_reserve=0;mMeta->state_checkpoint=MNN::KVMeta::RestoreStateCheckpoint;mMeta->state_checkpoint_id=sourceId;
        }
        mContext->status=LlmStatus::RUNNING;mContext->all_seq_len=prefix;mContext->gen_seq_len=0;
        return prefix;
    }
    void captureSource(const std::vector<int>& ids,size_t prefix){
        if(isNpu()){
            int count=AggluInferSourceState(mMeta.get(),sourceId,prefix,1,&sourceBytes);
            if(count!=18)throw std::runtime_error("source snapshot failed "+std::to_string(count));
        }
        cachedSource.assign(ids.begin(),ids.begin()+prefix);
    }

    bool init() {
        if(const char* vp=std::getenv("AGGLU_TARGET_VOCAB")){
            json vocabulary;std::ifstream file(vp);file>>vocabulary;
            targetVocab=vocabulary.at("ids").get<std::vector<int>>();
        }
        return load();
    }
    void begin() {reset();mContext->status=LlmStatus::RUNNING;}
    bool tokenStop(int id) { const auto saved=mContext->status;mContext->status=LlmStatus::RUNNING;const bool stop=Llm::is_stop(id);mContext->status=saved;return stop; }

    Target target(const std::vector<int>& ids,bool all,bool prefill=false,bool save=false) {
        if(prefill) mContext->gen_seq_len=0;
        if(prefill){
            // Isolate mutable per-chunk plans while preserving shared KV/GDN resource state.
            mRuntimeManager->setHintPtr(MNN::Interpreter::KVCACHE_INFO,mMeta.get());
            mModulePool[{mPrefillKey,false}].reset(Module::clone(mModule.get()));
        }

        mConfig->config_["all_logits"]=all;
        if(save) mMeta->state_checkpoint=static_cast<MNN::KVMeta::StateCheckpoint>(3);
        auto outputs=forwardVec(embedding(ids));
        if(outputs.empty() || !outputs[0].get()) throw std::runtime_error("missing target outputs");
        auto logits=_Convert(outputs[0],NCHW);auto info=logits->getInfo();
        if(!info)throw std::runtime_error("Missing selection info");
        Target result;result.rows=ids.size();
        selectionIsInt=info->type.code==halide_type_int;
        if(selectionIsInt){
            const auto* p=logits->readMap<int32_t>();
            const int rows=info->size;if(!p || rows!=(all?int(ids.size()):1))throw std::runtime_error("Top1 shape/type mismatch");
            for(int r=0;r<rows;++r){if(p[r]<0 || p[r]>=248320)throw std::runtime_error("Invalid top1 index");result.top.push_back(targetVocab.empty()?p[r]:targetVocab.at(p[r]));result.gaps.push_back(0);}
        }else{
            const auto* p=logits->readMap<float>();const int vocab=info->dim.back(),rows=info->size/vocab;
            if(!p || rows!=(all?int(ids.size()):1))throw std::runtime_error("Score shape mismatch");
            if(!targetVocab.empty() && vocab!=int(targetVocab.size()))throw std::runtime_error("Candidate vocab mismatch");
            for(int r=0;r<rows;++r){
                const float* row=p+r*vocab;const auto* best=std::max_element(row,row+vocab);
                if(!std::isfinite(*best))throw std::runtime_error("Nonfinite selected score");
                const int local=int(best-row);result.top.push_back(targetVocab.empty()?local:targetVocab[local]);result.gaps.push_back(0);
            }
        }
        selectedTrace.insert(selectedTrace.end(),result.top.begin(),result.top.end());
        mContext->all_seq_len=mMeta->previous;++mContext->gen_seq_len;
        return result;
    }

    size_t history() const {return mMeta->previous;}
    void checkpoint(size_t id) {mMeta->state_checkpoint_id=id;}
    int commitPrefix(size_t retained,size_t id) {
        restore(retained,id);
        int count=AggluInferRestorePrefix(mMeta.get(),id,retained);
        if(count!=18)throw std::runtime_error("prefix checkpoint restore count="+std::to_string(count));
        mMeta->previous=retained;mMeta->remove=0;mMeta->add=0;mMeta->reserve=nullptr;mMeta->n_reserve=0;
        mMeta->state_checkpoint=MNN::KVMeta::NoStateCheckpoint;mContext->all_seq_len=retained;
        return count;
    }
    void restore(size_t retained,size_t id) {
        mMeta->remove=mMeta->previous-retained;
        mMeta->reserve=nullptr;mMeta->n_reserve=0;
        mMeta->state_checkpoint=MNN::KVMeta::RestoreStateCheckpoint;
        mMeta->state_checkpoint_id=id;mContext->all_seq_len=retained;
    }
};




static std::vector<int> oldDraft(const std::vector<std::vector<int>>& bank,const std::vector<int>& committed,int anchor,int cap){
    const int observed=int(committed.size())+1;
    for(int n=std::min(12,observed);n>=3;--n){
        for(int b=int(bank.size())-1;b>=std::max(0,int(bank.size())-8);--b){
            const auto& old=bank[b];
            for(int pos=int(old.size())-n;pos>=0;--pos){
                bool match=true;
                for(int j=0;j<n;++j){const int k=observed-n+j;const int token=k<int(committed.size())?committed[k]:anchor;
                    if(old[pos+j]!=token){match=false;break;}}
                if(match && pos+n<int(old.size()))return {old.begin()+pos+n,old.begin()+std::min(int(old.size()),pos+n+cap)};
            }
        }
    }
    return {};
}
static json runOne(Model& model,const json& request,bool natural){
    model.selectedTrace.clear();
    double seedMs=0;int seededContextTokens=0;
    if(model.previousTranslations.empty() && request.contains("history_translation")){
        auto tick=Clock::now();
        auto prior=model.tokenizer_encode(request.at("history_translation").get<std::string>());
        seededContextTokens=prior.size();
        if(!prior.empty())model.previousTranslations.push_back(std::move(prior));
        seedMs=elapsed(tick);
    }

    auto ids=model.tokenizer_encode(request.at("prompt").get<std::string>());
    if(request.contains("expected_input_ids") && ids!=request.at("expected_input_ids").get<std::vector<int>>())
        throw std::runtime_error("Tokenizer mismatch against provided input IDs");
    const int budget=request.value("steps",64),chunk=256;
    const bool stopAtEos=request.value("stop_at_eos",false);bool finished=false;int repeatPeriod=0;
    bool usePrefix=request.value("use_prefix_cache",false);
    size_t prefix=request.value("cache_prefix_tokens",0);
    if(usePrefix && std::getenv("AGGLU_CACHE_PAGE")){
        prefix=(prefix/256)*256;
        if(prefix==0)usePrefix=false;
    }
    if(prefix>=ids.size() || (usePrefix && prefix==0))throw std::runtime_error("invalid source prefix");
    auto start=Clock::now();
    const size_t reused=model.restoreSource(ids,prefix,usePrefix);
    double sourceRestoreMs=elapsed(start),sourceSaveMs=0;
    Target last;
    for(size_t i=reused;i<ids.size();){
        size_t end=std::min(ids.size(),i+chunk);
        if(usePrefix && i<prefix && end>prefix)end=prefix;
        if(std::getenv("AGGLU_BINARY_PREFILL")){
            size_t count=1;while(count*2<=end-i)count*=2;end=i+count;
        }
        const bool save=usePrefix && end==prefix && prefix>reused;
        if(save){++model.sourceId;if(!model.isNpu()){model.mConfigForSourceSave(model.sourceId);}}
        last=model.target({ids.begin()+i,ids.begin()+end},false,true);
        if(save){auto tick=Clock::now();model.captureSource(ids,prefix);sourceSaveMs+=elapsed(tick);}
        i=end;
    }
    double prefillMs=elapsed(start);if(model.history()!=ids.size())throw std::runtime_error("truncated prefix");


    auto fixed=natural?std::vector<int>():request.at("fixed_decode_ids").get<std::vector<int>>();
    if(!natural && fixed.empty())throw std::runtime_error("Empty replay sequence");
    int current=natural?last.top.back():fixed.front();
    const char* re=std::getenv("AGGLU_VERIFY_ROWS");const int rows=re?std::atoi(re):8;
    if(rows<1 || rows>8)throw std::runtime_error("AR=1 or verification rows2..8");
    std::vector<int> committed;committed.reserve(natural?budget:fixed.size());
    int singles=0,blocks=0,accepted=0,rejected=0,refRestricted=0;size_t branch=0;
    double lookupMs=0,singleMs=0,verifyMs=0,restoreMs=0;json shapes=json::object();
    start=Clock::now();
    while(natural?int(committed.size())<budget:committed.size()<fixed.size()){
        if(natural && model.tokenStop(current)){finished=true;break;}
        const int remaining=natural?budget-int(committed.size()):int(fixed.size()-committed.size());
        auto t=Clock::now();auto draft=rows>1?oldDraft(model.previousTranslations,committed,current,std::min(rows,remaining)-1):std::vector<int>{};lookupMs+=elapsed(t);
        if(draft.empty()){
            t=Clock::now();auto out=model.target({current},false);singleMs+=elapsed(t);++singles;committed.push_back(current);
            if(natural)current=out.top.front();else if(committed.size()<fixed.size())current=fixed[committed.size()];
            continue;
        }
        std::vector<int> input={current};input.insert(input.end(),draft.begin(),draft.end());
        const size_t past=model.history();model.checkpoint(++branch);
        t=Clock::now();auto out=model.target(input,true,false,true);const double cost=elapsed(t);verifyMs+=cost;++blocks;
        const auto key=std::to_string(input.size());if(!shapes.contains(key))shapes[key]={{"calls",0},{"ms",0.0}};
        shapes[key]["calls"]=shapes[key]["calls"].get<int>()+1;shapes[key]["ms"]=shapes[key]["ms"].get<double>()+cost;
        int keep=1;
        for(int i=1;i<int(input.size());++i){
            if(input[i]!=out.top[i-1] || model.tokenStop(input[i]))break;
            if(!natural && input[i]!=fixed[committed.size()+i]){++refRestricted;break;}
            ++keep;
        }
        accepted+=keep-1;
        committed.insert(committed.end(),input.begin(),input.begin()+keep);
        if(keep<int(input.size())){t=Clock::now();model.commitPrefix(past+keep,branch);restoreMs+=elapsed(t);++rejected;}
        if(model.history()!=ids.size()+committed.size())throw std::runtime_error("Block history mismatch");
        if(natural)current=out.top[keep-1];else if(committed.size()<fixed.size())current=fixed[committed.size()];
    }
    const double decodeMs=elapsed(start)+seedMs;
    if(natural && model.tokenStop(current))finished=true;
    if(!natural && committed!=fixed)throw std::runtime_error("Frozen sequence mismatch");
    if(model.history()!=ids.size()+committed.size())throw std::runtime_error("History mismatch");
    model.previousTranslations.push_back(committed);
    if(model.previousTranslations.size()>8)model.previousTranslations.erase(model.previousTranslations.begin());
    std::string text;if(natural)for(int token:committed)text+=model.tokenizer_decode(token);
    return json{{"input_tokens",ids.size()},{"input_ids_match",(!request.contains("expected_input_ids") || ids==request.at("expected_input_ids").get<std::vector<int>>())},
        {"output_tokens",committed.size()},{"output_ids",committed},{"selected_predictions",model.selectedTrace},
        {"prefill_ms",prefillMs},{"decode_ms",decodeMs},{"final_history",model.history()},
        {"reused_prefix_tokens",reused},{"processed_prefill_tokens",ids.size()-reused},
        {"source_save_ms",sourceSaveMs},{"source_restore_ms",sourceRestoreMs},
        {"integer_selection_output",model.selectionIsInt},{"selection_routes_cumulative",model.selectionRoutes},
        {"finished",natural?finished:true},{"finish_reason",natural?(finished?"eos":"length"):"replay_sequence_end"},
        {"text",text},{"single_calls",singles},{"verify_calls",blocks},{"accepted_drafts",accepted},
        {"rejected_blocks",rejected},{"extra_frozen_rejections",refRestricted},{"lookup_ms",lookupMs},
        {"seed_ms",seedMs},{"seeded_context_tokens",seededContextTokens},{"single_ms",singleMs},{"verify_ms",verifyMs},{"restore_ms",restoreMs},{"verification_by_rows",shapes}};
}
int main(int argc,char**argv){
    if(argc!=4){std::cerr<<"Usage: aggluinfer_translate CONFIG POLICIES natural|replay\n";return 2;}
    try{
        const bool natural=std::string(argv[3])=="natural";
        if(!natural && std::string(argv[3])!="replay")throw std::runtime_error("Invalid mode");
        if(!std::getenv("AGGLU_WORKSPACE_LIMIT"))setenv("AGGLU_WORKSPACE_LIMIT","1",1);
        json policies;std::ifstream pf(argv[2]);pf>>policies;translate_stream::RetranslationGate gate(policies);
        Model model(argv[1]);ExecutorScope scope(model.getExecutor());
        model.setDebugCallback([](const auto&,const auto*){return true;},[&](const std::vector<MNN::Tensor*>& tensors,const MNN::OperatorInfo* op){
            if(op->type()=="TopKV2"){
                for(auto* tensor:tensors){auto* backend=MNN::TensorUtils::getDescribeOrigin(tensor)->getBackend();
                    auto key=std::to_string(backend?int(backend->type()):-1);model.selectionRoutes[key]=model.selectionRoutes.value(key,0)+1;}
            }return true;
        });
        auto load=Clock::now();if(!model.init())throw std::runtime_error("Load failed");
        auto active=model.getExecutor()->activte();
        std::cout<<"@@READY@@"<<json{{"pid",getpid()},{"load_ms",elapsed(load)},{"draft_method","history"}}.dump()<<std::endl;
        for(std::string line;std::getline(std::cin,line);){
            if(line.empty())continue;auto request=json::parse(line);auto start=Clock::now();auto decision=gate.decide(request);json inf=nullptr;
            if(request.value("reset_draft",false)){model.previousTranslations.clear();model.cachedSource.clear();}
            if(decision.generate){inf=runOne(model,request,natural);auto output=inf.at("output_ids").get<std::vector<int>>();
                gate.accept(request,output,std::vector<double>(output.size(),0.0),natural?inf.at("text").get<std::string>():"");}
            std::cout<<"@@EVENT@@"<<json{{"id",request.at("id")},{"generated",decision.generate},{"reason",decision.reason},{"total_ms",elapsed(start)},{"inference",inf}}.dump()<<std::endl;
        }
    }catch(const std::exception&e){std::cerr<<"@@ERROR@@"<<e.what()<<std::endl;return 1;}return 0;
}
