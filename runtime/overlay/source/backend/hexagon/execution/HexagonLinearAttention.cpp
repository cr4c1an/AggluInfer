// SPDX-License-Identifier: Apache-2.0
// Derived from MNN; original notices are preserved below.
// Modified for AggluInfer source-state, compact-weight or verification integration.
//
//  HexagonLinearAttention.cpp
//  MNN
//
//  See HexagonLinearAttention.hpp. State handling mirrors CPULinearAttention without the prefix-cache
//  files (HexagonAttention does not implement those either): the conv / recurrent state is zeroed when
//  the whole history is reset, kept for decode and reuse-kv continuations, and a partial erase is refused.
//

#ifdef MNN_SUPPORT_TRANSFORMER_FUSE

#include "HexagonLinearAttention.hpp"
#include <cstdlib>

#include <cstring>
#include <mutex>
#include <set>
#include <algorithm>

#include "backend/hexagon/backend/HexagonBackend.hpp"
#include "backend/hexagon/backend/HexagonRuntime.hpp"
#include "core/KVMeta.hpp"
#include "core/TensorUtils.hpp"

namespace MNN {

// Private action used by the isolated draft replay probe, as in the archived prototype.
static constexpr auto kSaveBeforeStateCheckpoint = static_cast<KVMeta::StateCheckpoint>(3);
static constexpr auto kSaveFirstStateCheckpoint = static_cast<KVMeta::StateCheckpoint>(3);
static bool prefixEnabled() { const char* p=std::getenv("AGGLU_PREFIX_CHECKPOINT"); return p && p[0]=='1' && p[1]==0; }
static std::mutex& prefixMutex() { static std::mutex mutex; return mutex; }
std::vector<HexagonLinearAttention*>& HexagonLinearAttention::prefixRegistry() {
    static std::vector<HexagonLinearAttention*> entries; return entries;
}
HexagonLinearAttention::~HexagonLinearAttention() {
    std::lock_guard<std::mutex> lock(prefixMutex());
    auto& entries=prefixRegistry(); entries.erase(std::remove(entries.begin(),entries.end(),this),entries.end());
}
int HexagonLinearAttention::restoreFirstCheckpoint(KVMeta* meta,size_t id,size_t retained) {
    std::lock_guard<std::mutex> lock(prefixMutex());
    if(!meta || meta->state_checkpoint_id!=id || meta->previous-meta->remove!=retained) return -1;
    std::set<State*> seen; std::vector<HexagonLinearAttention*> selected;
    for(auto* e:prefixRegistry()) if(e->mMeta==meta && e->mParam.seqLen==e->mState->checkpointSpan+1 && !e->mRestoreStateCmd.empty()) {
        if(e->mState->checkpointId!=id || retained<=e->mState->checkpointLength || retained>e->mState->checkpointLength+e->mState->checkpointSpan) return -2;
        if(seen.insert(e->mState.get()).second) selected.push_back(e);
    }
    if(selected.empty())return -3;
    std::set<HexagonBackend*> backends;
    for(auto* e:selected) {
        if(e->copyStateCheckpoint(false)!=NO_ERROR)return -4;
        backends.insert(static_cast<HexagonBackend*>(e->backend()));
    }
    for(auto* backend:backends)backend->flushCommand();
    return static_cast<int>(selected.size());
}
extern "C" MNN_PUBLIC int AggluInferRestorePrefix(void* meta,size_t id,size_t retained) {
    return HexagonLinearAttention::restoreFirstCheckpoint(static_cast<KVMeta*>(meta),id,retained);
}


// Long-lived source-prefix snapshots are separate from the short speculative slots.
int HexagonLinearAttention::sourceCheckpoint(KVMeta* meta,size_t id,size_t retained,bool save,size_t* totalBytes) {
    std::lock_guard<std::mutex> lock(prefixMutex());
    if(!meta || !id || meta->n_reserve || meta->spec_block || meta->remove>meta->previous) return -1;
    if((save && meta->previous!=retained) || (!save && meta->previous<retained))return -2;
    std::set<State*> seen;std::vector<HexagonLinearAttention*> selected;
    for(auto* e:prefixRegistry())if(e->mMeta==meta && !e->mZeroCmd.empty() && e->mState->convState && !e->mState->needZero)
        if(seen.insert(e->mState.get()).second)selected.push_back(e);
    if(selected.size()!=18)return -3;
    for(auto* e:selected)if(!save && (e->mState->sourceId!=id || e->mState->sourceLength!=retained))return -4;
    struct CopyParam {int regionCount,bytes,srcNumber;int srcIndex,srcOffset,dstOffset;int size[3],srcStride[3],dstStride[3];};
    std::vector<HexagonCommand> commands;commands.reserve(36);
    std::set<HexagonBackend*> backends;size_t total=0;
    for(auto* e:selected){
        auto* backend=static_cast<HexagonBackend*>(e->backend());backends.insert(backend);
        for(auto pair:{std::make_pair(e->mState->convState,&e->mState->sourceConv),std::make_pair(e->mState->rnnState,&e->mState->sourceRnn)}){
            if(!pair.first)continue;
            int bytes=pair.first->elementSize();total+=bytes;
            if(save && !*pair.second){
                pair.second->reset(Tensor::createDevice<int8_t>({bytes}));
                if(!backend->onAcquireBuffer(pair.second->get(),Backend::STATIC)){pair.second->reset();return -5;}
            }
            if(!*pair.second || (*pair.second)->elementSize()!=bytes)return -6;
            auto* src=save?pair.first.get():pair.second->get();auto* dst=save?pair.second->get():pair.first.get();
            CopyParam p={1,1,1,0,0,0,{1,1,bytes},{bytes,bytes,1},{bytes,bytes,1}};
            commands.emplace_back();commands.back().build(backend,DSP_OP_RASTER_BLIT,&p,sizeof(p),
                {HexagonBackend::getDevicePtr(src)},{HexagonBackend::getDevicePtr(dst)},{src},{dst});
        }
    }
    for(auto& cmd:commands)if(cmd.execute()!=0)return -7;
    for(auto* backend:backends)backend->flushCommand();
    for(auto* e:selected){if(save){e->mState->sourceId=id;e->mState->sourceLength=retained;e->mState->sourceRestorePending=false;}else{e->mState->needZero=false;e->mState->sourceRestorePending=true;}}
    if(totalBytes)*totalBytes=total;
    return static_cast<int>(selected.size());
}
extern "C" MNN_PUBLIC int AggluInferSourceState(void* meta,size_t id,size_t retained,int save,size_t* bytes){
    return HexagonLinearAttention::sourceCheckpoint(static_cast<KVMeta*>(meta),id,retained,save!=0,bytes);
}

static bool _isC4(const Tensor* t) {
    return t != nullptr && TensorUtils::getDescribe(t)->dimensionFormat == MNN_DATA_FORMAT_NC4HW4;
}

// Packed [tokens, channels, 1, 1] fp16 tensor.
static bool _isPackedTokens(const Tensor* t, int channels) {
    return _isC4(t) && t->dimensions() == 4 && t->length(2) == 1 && t->length(3) == 1 && t->length(0) > 0 &&
           t->length(1) == channels && HexagonBackend::getBytes(t) == 2;
}

HexagonLinearAttention::State::~State() {
    if (allocBackend == nullptr) {
        return;
    }
    for (auto t : {&convState, &rnnState, &gateConst, &convCheckpoint, &rnnCheckpoint, &sourceConv, &sourceRnn}) {
        if (*t != nullptr) {
            allocBackend->onReleaseBuffer(t->get(), Backend::STATIC);
            t->reset();
        }
    }
}

HexagonLinearAttention::HexagonLinearAttention(Backend* backend, const DSPLinearAttnParam& param,
                                               std::vector<float> gateConst, std::shared_ptr<State> state)
    : HexagonExecution(backend), mParam(param), mGateConstHost(std::move(gateConst)), mState(std::move(state)) {
    mMeta = (KVMeta*)(backend->getMetaPtr());
    std::lock_guard<std::mutex> lock(prefixMutex()); prefixRegistry().push_back(this);
}

// Shape checks shared by creation (when tensors are known) and resize. StaticModule pre-creates this op
// with no tensors so prefill and decode share one state, so creation alone cannot rely on them.
static bool _tensorsSupported(const DSPLinearAttnParam& p, const std::vector<Tensor*>& inputs,
                              const std::vector<Tensor*>& outputs) {
    if (inputs.size() < 4 || outputs.size() != 1 || inputs[0] == nullptr || inputs[3] == nullptr) {
        return false;
    }
    auto qkv = inputs[0];
    auto convW = inputs[3];
    if (!_isC4(qkv) || !_isC4(outputs[0]) || HexagonBackend::getBytes(outputs[0]) != 2) {
        return false;
    }
    const int D = qkv->length(1);
    if (!_isPackedTokens(qkv, D) || _isC4(convW) || convW->dimensions() != 3 || convW->length(1) != 1 ||
        HexagonBackend::getBytes(convW) != 2 || convW->length(2) < 1 || convW->length(2) > 8) {
        return false;
    }
    if (p.type == DSP_LINEAR_ATTN_SHORT_CONV) {
        return D % 192 == 0 && convW->length(0) == D / 3;
    }
    return D == 2 * p.numKHeads * p.headKDim + p.numVHeads * p.headVDim && convW->length(0) == D &&
           _isPackedTokens(inputs[1], p.numVHeads) && _isPackedTokens(inputs[2], p.numVHeads) &&
           inputs[1]->length(0) == qkv->length(0) && inputs[2]->length(0) == qkv->length(0);
}

HexagonLinearAttention* HexagonLinearAttention::create(Backend* backend, const Op* op,
                                                       const std::vector<Tensor*>& inputs,
                                                       const std::vector<Tensor*>& outputs) {
    auto runtime = static_cast<const HexagonRuntime*>(backend->getRuntime());
    if (runtime == nullptr || (runtime->info().capabilities & DSP_CAP_LINEAR_ATTN) == 0) {
        return nullptr;
    }
    auto param = op->main_as_LinearAttentionParam();
    if (param == nullptr || param->attn_type() == nullptr) {
        return nullptr;
    }
    const auto type = param->attn_type()->str();
    DSPLinearAttnParam p;
    ::memset(&p, 0, sizeof(p));
    p.numKHeads = param->num_k_heads();
    p.numVHeads = param->num_v_heads();
    p.headKDim = param->head_k_dim();
    p.headVDim = param->head_v_dim();
    p.useL2Norm = param->use_qk_l2norm() ? 1 : 0;
    std::vector<float> gateConst;
    if (type == "short_conv") {
        p.type = DSP_LINEAR_ATTN_SHORT_CONV;
    } else if (type == "gated_delta_rule") {
        p.type = DSP_LINEAR_ATTN_GATED_DELTA;
        const int Hk = p.numKHeads, Hv = p.numVHeads, dk = p.headKDim, dv = p.headVDim;
        if (Hk <= 0 || Hv <= 0 || Hv % Hk != 0 || dk % 64 != 0 || dv % 64 != 0 || dk > 256 || dv > 256) {
            return nullptr;
        }
        if (param->gate_fold()) {
            // A folded graph has no gate chain left: malformed constants must be rejected, never ignored.
            if (param->gate_coef() == nullptr || param->gate_bias() == nullptr ||
                (int)param->gate_coef()->size() != Hv || (int)param->gate_bias()->size() != Hv) {
                return nullptr;
            }
            p.gateFold = 1;
            gateConst.assign(param->gate_coef()->begin(), param->gate_coef()->end());
            gateConst.insert(gateConst.end(), param->gate_bias()->begin(), param->gate_bias()->end());
        }
    } else {
        return nullptr;
    }
    if (!inputs.empty() && !_tensorsSupported(p, inputs, outputs)) {
        return nullptr;
    }
    auto state = std::make_shared<State>();
    if (op->name() != nullptr) {
        const char* name = op->name()->c_str();
        constexpr char prefix[] = "/layers.";
        if (::strncmp(name, prefix, sizeof(prefix) - 1) == 0) {
            const char* first = name + sizeof(prefix) - 1;
            char* end = nullptr;
            const long layer = std::strtol(first, &end, 10);
            if (end != first && *end == '/' && layer >= 0 && layer < 32) state->layerIndex = (int)layer;
        }
    }
    return new HexagonLinearAttention(backend, p, std::move(gateConst), std::move(state));
}

bool HexagonLinearAttention::onClone(Backend* bn, const Op* op, Execution** dst) {
    if (dst == nullptr) {
        return true;
    }
    // Prefill and decode executions share the recurrent state, as on the CPU.
    *dst = new HexagonLinearAttention(bn, mParam, mGateConstHost, mState);
    return true;
}

ErrorCode HexagonLinearAttention::onBuildCmd(const std::vector<Tensor*>& inputs, const std::vector<Tensor*>& outputs,
                                             std::vector<HexagonCommand>& dst) {
    auto hexBackend = static_cast<HexagonBackend*>(backend());
    const bool gdr = mParam.type == DSP_LINEAR_ATTN_GATED_DELTA;
    if (!_tensorsSupported(mParam, inputs, outputs)) {
        MNN_ERROR("[Hexagon] LinearAttention: unsupported tensor layout (needs packed C4, batch 1)\n");
        return NOT_SUPPORT;
    }
    const int L = inputs[0]->length(0);
    if (mParam.convDim != 0 && (mParam.convDim != inputs[0]->length(1) || mParam.kernelSize != inputs[3]->length(2))) {
        return NOT_SUPPORT; // the persistent state was sized for another shape
    }
    mParam.convDim = inputs[0]->length(1);
    mParam.kernelSize = inputs[3]->length(2);
    mParam.seqLen = L;
    const int blocks = gdr ? mParam.convDim / 64 : mParam.convDim / 192;

    // Persistent buffers: allocated once and shared with the clones.
    auto acquireStatic = [&](std::shared_ptr<Tensor>& t, size_t bytes) {
        if (t != nullptr) {
            return true;
        }
        t.reset(Tensor::createDevice<int8_t>({(int)std::max<size_t>(bytes, 128)}));
        if (!backend()->onAcquireBuffer(t.get(), Backend::STATIC)) {
            t.reset();
            return false;
        }
        mState->allocBackend = backend();
        mState->needZero = true;
        return true;
    };
    const char* convHistory = std::getenv("MNN_EXPERIMENT_FP16_CONV_HISTORY");
    const bool fp16History = gdr && convHistory && convHistory[0] == '1' && convHistory[1] == '\0';
    const char* convHistoryI8 = std::getenv("MNN_EXPERIMENT_INT8_CONV_HISTORY");
    const bool int8History = gdr && convHistoryI8 && convHistoryI8[0] == '1' && convHistoryI8[1] == '\0';
    const char* convHistoryI4 = std::getenv("MNN_EXPERIMENT_INT4_CONV_HISTORY");
    const bool int4History = gdr && convHistoryI4 && convHistoryI4[0] == '1' && convHistoryI4[1] == '\0';
    const size_t historyRows = (size_t)blocks * (mParam.kernelSize - 1);
    const size_t convBytes = (int4History || int8History) ? historyRows * ((int4History ? 32 : 64) + sizeof(float))
                                        : historyRows * 64 * (fp16History ? 2 : sizeof(float));
    const bool logAllocation = (fp16History || int8History || int4History) && mState->convState == nullptr;
    if (!acquireStatic(mState->convState, convBytes)) {
        return OUT_OF_MEMORY;
    }
    if (logAllocation) MNN_PRINT("MNN_%s_CONV_HISTORY bytes=%zu\n", int4History ? "INT4" : (int8History ? "INT8" : "FP16"), convBytes);
    const char* recurrent = std::getenv("MNN_EXPERIMENT_FP16_RECURRENT");
    const bool fp16Recurrent = gdr && recurrent && recurrent[0] == '1' && recurrent[1] == '\0';
    const char* recurrentI8 = std::getenv("MNN_EXPERIMENT_INT8_RECURRENT");
    const bool int8Recurrent = gdr && recurrentI8 && recurrentI8[0] == '1' && recurrentI8[1] == '\0';
    const char* recurrentI4 = std::getenv("MNN_EXPERIMENT_INT4_RECURRENT");
    const char* layerMask = std::getenv("MNN_EXPERIMENT_INT4_RECURRENT_MASK");
    const unsigned long mask = layerMask ? std::strtoul(layerMask, nullptr, 10) : 0;
    const bool selected = layerMask == nullptr ||
                          (mState->layerIndex >= 0 && (mask & (1UL << mState->layerIndex)) != 0);
    const bool int4Recurrent = gdr && selected && recurrentI4 && recurrentI4[0] == '1' && recurrentI4[1] == '\0';
    const char* narrowGroup = std::getenv("MNN_EXPERIMENT_INT4_RECURRENT_G32");
    const bool int4G32 = int4Recurrent && narrowGroup && narrowGroup[0] == '1' && narrowGroup[1] == '\0';
    const size_t elements = (size_t)mParam.numVHeads * mParam.headKDim * mParam.headVDim;
    const size_t recurrentBytes = (int4Recurrent || int8Recurrent)
        ? (int4Recurrent ? elements / 2 : elements) + elements / (int4G32 ? 32 : DSP_LINEAR_RECURRENT_I8_GROUP) * sizeof(float)
        : elements * (fp16Recurrent ? 2 : sizeof(float));
    const bool logRecurrent = (int4Recurrent || int8Recurrent || fp16Recurrent) && mState->rnnState == nullptr;
    if (gdr && !acquireStatic(mState->rnnState, recurrentBytes)) {
        return OUT_OF_MEMORY;
    }
    if (logRecurrent) {
        MNN_PRINT("MNN_%s_RECURRENT bytes=%zu layer=%d\n",
                  int4Recurrent ? "INT4" : (int8Recurrent ? "INT8" : "FP16"), recurrentBytes, mState->layerIndex);
    }
    if (mParam.gateFold && mState->gateConst == nullptr) {
        mState->gateConst.reset(Tensor::createDevice<float>({(int)mGateConstHost.size()}));
        if (!backend()->onAcquireBuffer(mState->gateConst.get(), Backend::STATIC)) {
            mState->gateConst.reset();
            return OUT_OF_MEMORY;
        }
        ::memcpy(HexagonBackend::getPtr(mState->gateConst.get()), mGateConstHost.data(),
                 mGateConstHost.size() * sizeof(float));
        hexBackend->markHostInput(mState->gateConst.get());
        mState->allocBackend = backend();
    }

    mSaveStateCmd.clear();
    mRestoreStateCmd.clear();
    const bool checkpoint = mMeta != nullptr;
    if (checkpoint) {
        for (auto pair : {std::make_pair(mState->convState, &mState->convCheckpoint),
                          std::make_pair(mState->rnnState, &mState->rnnCheckpoint)}) {
            if (pair.first == nullptr) continue;
            const int bytes = pair.first->elementSize();
            if (*pair.second == nullptr) {
                pair.second->reset(Tensor::createDevice<int8_t>({bytes*(prefixEnabled()?7:1)}));
                if (!backend()->onAcquireBuffer(pair.second->get(), Backend::STATIC)) return OUT_OF_MEMORY;
            }
            struct CopyParam {
                int regionCount, bytes, srcNumber;
                int srcIndex, srcOffset, dstOffset;
                int size[3], srcStride[3], dstStride[3];
            };
            CopyParam param = {1, 1, 1, 0, 0, 0, {1,1,bytes}, {bytes,bytes,1}, {bytes,bytes,1}};
            auto state = pair.first.get();
            auto saved = pair.second->get();
            mSaveStateCmd.emplace_back();
            mSaveStateCmd.back().build(hexBackend, DSP_OP_RASTER_BLIT, &param, sizeof(param),
                {HexagonBackend::getDevicePtr(state)}, {HexagonBackend::getDevicePtr(saved)}, {state}, {saved});
            mRestoreStateCmd.emplace_back();
            mRestoreStateCmd.back().build(hexBackend, DSP_OP_RASTER_BLIT, &param, sizeof(param),
                {HexagonBackend::getDevicePtr(saved)}, {HexagonBackend::getDevicePtr(state)}, {saved}, {state});
        }
    }

    // Zeroing commands, issued from onExecute when the sequence restarts.
    mZeroCmd.clear();
    for (auto state : {mState->convState.get(), mState->rnnState.get()}) {
        if (state == nullptr) {
            continue;
        }
        int size = (int)state->elementSize();
        mZeroCmd.emplace_back();
        mZeroCmd.back().build(hexBackend, DSP_OP_ZERO, &size, sizeof(size), {}, {HexagonBackend::getDevicePtr(state)},
                              {}, {state});
    }

    mWorkspace.reset();
    if (gdr) {
        const size_t bytes = (size_t)L * mParam.convDim * sizeof(float) +
                             (size_t)DSP_LINEAR_ATTN_MAX_WORKERS * DSP_LINEAR_ATTN_SCRATCH_BYTES;
        mWorkspace.reset(Tensor::createDevice<int8_t>({(int)bytes}));
        if (!backend()->onAcquireBuffer(mWorkspace.get(), Backend::DYNAMIC)) {
            mWorkspace.reset();
            return OUT_OF_MEMORY;
        }
    }
    const std::pair<int, int> none = {-1, 0};
    std::vector<std::pair<int, int>> inputFds = {
        HexagonBackend::getDevicePtr(inputs[0]),
        gdr ? HexagonBackend::getDevicePtr(inputs[1]) : none,
        gdr ? HexagonBackend::getDevicePtr(inputs[2]) : none,
        HexagonBackend::getDevicePtr(inputs[3]),
        mState->gateConst ? HexagonBackend::getDevicePtr(mState->gateConst.get()) : none,
    };
    std::vector<std::pair<int, int>> outputFds = {
        HexagonBackend::getDevicePtr(outputs[0]),
        HexagonBackend::getDevicePtr(mState->convState.get()),
        gdr ? HexagonBackend::getDevicePtr(mState->rnnState.get()) : none,
        gdr ? HexagonBackend::getDevicePtr(mWorkspace.get()) : none,
    };
    std::vector<Tensor*> cmdInputs = {inputs[0], gdr ? inputs[1] : nullptr, gdr ? inputs[2] : nullptr, inputs[3],
                                      mState->gateConst.get()};
    std::vector<Tensor*> cmdOutputs = {outputs[0], mState->convState.get(), mState->rnnState.get(), mWorkspace.get()};
    const char* prefixEnv=std::getenv("AGGLU_PREFIX_CHECKPOINT");
    const bool prefixSave=gdr && L>=2 && L<=8 && prefixEnv && prefixEnv[0]=='1';
    if(prefixSave) {
        if(!fp16History || !fp16Recurrent || int4Recurrent || int8Recurrent) return NOT_SUPPORT;
        outputFds.push_back(HexagonBackend::getDevicePtr(mState->convCheckpoint.get()));
        outputFds.push_back(HexagonBackend::getDevicePtr(mState->rnnCheckpoint.get()));
        cmdOutputs.push_back(mState->convCheckpoint.get());cmdOutputs.push_back(mState->rnnCheckpoint.get());
    }
    dst.emplace_back();
    // Old DSP builds reject the extra word before accessing the state buffer.
    const int32_t storageFlags = (int4History ? 128 : (int8History ? 64 : (fp16History ? 2 : 0))) | (int4G32 ? 32 : (int4Recurrent ? 16 : (int8Recurrent ? 8 : (fp16Recurrent ? 4 : 0))));
    struct { DSPLinearAttnParam op; int32_t storageFlags; } wire = {mParam, storageFlags | (prefixSave?256:0)};
    dst.back().build(hexBackend, DSP_OP_LINEAR_ATTN, &wire, storageFlags ? sizeof(wire) : sizeof(mParam),
                     inputFds, outputFds, cmdInputs, cmdOutputs);
    if (mWorkspace) {
        backend()->onReleaseBuffer(mWorkspace.get(), Backend::DYNAMIC);
    }
    return NO_ERROR;
}

ErrorCode HexagonLinearAttention::copyStateCheckpoint(bool save) {
    if (mMeta == nullptr || mMeta->state_checkpoint_id == 0 || mMeta->n_reserve != 0 ||
        mMeta->remove > mMeta->previous || mMeta->spec_block != 0) {
        return NOT_SUPPORT;
    }
    const size_t retained = mMeta->previous - mMeta->remove;
    const bool prefix=prefixEnabled() && !save;
    const bool validLength=prefix ? (retained>mState->checkpointLength && retained<=mState->checkpointLength+mState->checkpointSpan) : mState->checkpointLength==retained;
    if (!save && (mState->checkpointId != mMeta->state_checkpoint_id || !validLength)) {
        return NOT_SUPPORT;
    }
    auto& commands = save ? mSaveStateCmd : mRestoreStateCmd;
    if (commands.empty()) return NOT_SUPPORT;
    for (auto& command : commands) {
        if(prefix) {
            auto* params=static_cast<int*>(command.getParam());
            if(!params || mState->checkpointSpan<1 || mState->checkpointSpan>7) return NOT_SUPPORT;
            params[4]=static_cast<int>(retained-mState->checkpointLength-1)*params[8];
        }
        if (command.execute(prefix) != 0) return OUT_OF_MEMORY;
    }
    if (save) {
        mState->checkpointId = mMeta->state_checkpoint_id;
        mState->checkpointLength = retained +
            (mMeta->state_checkpoint == kSaveBeforeStateCheckpoint ? 0 : mMeta->add);
    } else {
        mState->needZero = false;
    }
    return NO_ERROR;
}

ErrorCode HexagonLinearAttention::onExecute(const std::vector<Tensor*>& inputs, const std::vector<Tensor*>& outputs) {
    if (!mValid) {
        return NOT_SUPPORT;
    }
    // Same decisions as CPULinearAttention (checked here because onResize may be skipped). The recurrent
    // state folds every past token, so it can only continue or reset: erasing part of the history is refused.
    const bool restore = mMeta != nullptr && mMeta->state_checkpoint == KVMeta::RestoreStateCheckpoint;
    const bool sourceRestore=mState->sourceRestorePending;
    if(sourceRestore){
        if(!mMeta || mMeta->remove>mMeta->previous || mMeta->previous-mMeta->remove!=mState->sourceLength || mMeta->spec_block)return NOT_SUPPORT;
        mState->sourceRestorePending=false;
    }
    if (restore) {
        auto code = copyStateCheckpoint(false);
        if (code != NO_ERROR) return code;
    }
    if (mMeta != nullptr && mMeta->remove > 0 && (mMeta->previous != mMeta->remove || mMeta->n_reserve > 0) && !restore && !sourceRestore) {
        MNN_ERROR("[Hexagon] LinearAttention: cannot erase part of the %zu-token history; reset all of it instead\n",
                  mMeta->previous);
        return NOT_SUPPORT;
    }
    const bool restart = mMeta == nullptr ? mParam.seqLen > 1 : mMeta->previous == mMeta->remove;
    if (mState->needZero || restart) {
        for (auto& cmd : mZeroCmd) {
            if (cmd.execute() != 0) {
                return OUT_OF_MEMORY;
            }
        }
        mState->needZero = false;
    }
    if (!prefixEnabled() && mMeta != nullptr && mMeta->state_checkpoint == kSaveBeforeStateCheckpoint) {
        if (restart) return NOT_SUPPORT;
        auto code = copyStateCheckpoint(true);
        if (code != NO_ERROR) return code;
    }
    const bool saveFirst=prefixEnabled() && mMeta && mMeta->state_checkpoint==kSaveFirstStateCheckpoint;
    if(saveFirst && (mParam.seqLen<2 || mParam.seqLen>8 || !std::getenv("AGGLU_PREFIX_CHECKPOINT")))return NOT_SUPPORT;
    auto code = HexagonExecution::onExecute(inputs, outputs);
    if(code==NO_ERROR && saveFirst) {
        mState->checkpointId=mMeta->state_checkpoint_id;
        mState->checkpointLength=mMeta->previous-mMeta->remove;
        mState->checkpointSpan=mParam.seqLen-1;
    }
    if (code == NO_ERROR && mMeta != nullptr && mMeta->state_checkpoint == KVMeta::SaveStateCheckpoint) {
        code = copyStateCheckpoint(true);
    }
    return code;
}

} // namespace MNN

#endif /* MNN_SUPPORT_TRANSFORMER_FUSE */
