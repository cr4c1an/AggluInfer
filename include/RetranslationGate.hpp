#pragma once
#include "json.hpp"
#include "linguistic_prior.hpp"
#include "JapaneseBoundaryGate.hpp"
#include "KoreanBoundaryGate.hpp"
#include <algorithm>
#include <cmath>
#include <map>
#include <numeric>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace translate_stream {
using json=nlohmann::json;

struct Observation {
    std::string source, text, selectedId;
    std::vector<int> ids;
    std::vector<double> gaps;
    int arrivalMs=0;
};

struct Decision {
    bool generate=false;
    std::string reason;
    double predictedChange=-1;
    std::vector<double> features;
};

class RetranslationGate {
public:
    explicit RetranslationGate(json policies,int maximumWaitMs=3000)
        : mPolicies(std::move(policies)),mMaximumWait(maximumWaitMs) {
        if(maximumWaitMs<=0)throw std::runtime_error("maximum wait must be positive");
    }

    const Observation& observation(const std::string& stream,const std::string& mode) {
        return mStates[{stream,mode}];
    }

    Decision decide(const json& request) {
        const std::string stream=request.at("stream_id"),mode=request.at("mode");
        auto& state=mStates[{stream,mode}];
        if(request.value("reset_draft",false))state=Observation();
        const std::string source=request.at("source");
        const int arrival=request.at("arrival_ms");
        if(!state.ids.empty() && arrival<state.arrivalMs)
            throw std::runtime_error("arrival time moved backwards without reset");
        const auto policy=mPolicies.at("policies").at(mode);
        const std::string family=policy.at("family");
        const std::string language=request.value("source_lang",std::string("ja"));
        Decision result;
        result.features=features(state,source,arrival);
        if(state.ids.empty()){result.generate=true;result.reason="first";}
        else if(request.value("is_final",false)){result.generate=true;result.reason="final";}
        else if(source.compare(0,state.source.size(),state.source)!=0){
            result.generate=true;result.reason="source_revision";
        }
        else if(arrival-state.arrivalMs>=mMaximumWait){result.generate=true;result.reason="maximum_wait";}
        else if(language!="ja"&&language!="ko"){
            result.generate=true;result.reason="language_bypass";
        }
        else if(family=="source_boundary"||family=="ja_source_boundary"){
            if(language=="ko"){
                auto d=KoreanBoundaryGate::decide(state.source,source);
                result.generate=d.generate;result.reason=d.reason;
            }else{
                auto d=JapaneseBoundaryGate::decide(state.source,source);
                result.generate=d.generate;result.reason=d.reason;
            }
        }
        else if(family=="always"){result.generate=true;result.reason="always";}
        else if(family=="interval"){
            result.generate=arrival-state.arrivalMs>=policy.at("value").get<double>();result.reason="interval";
        }
        else if(family=="characters"){
            result.generate=result.features[2]>=policy.at("value").get<double>();result.reason="characters";
        }
        else if(family=="punctuation"){result.generate=result.features[4]>0;result.reason="punctuation";}
        else {
            result.predictedChange=predict(mPolicies.at("models").at(family),result.features);
            result.generate=result.predictedChange>=policy.at("value").get<double>();
            result.reason="predicted_change";
        }
        return result;
    }

    // Call only after the backend returns successfully. Held or failed updates
    // never consume source text or move the last-translated arrival time.
    void accept(const json& request,const std::vector<int>& ids,
                const std::vector<double>& gaps,const std::string& text) {
        auto& state=mStates[{request.at("stream_id").get<std::string>(),request.at("mode").get<std::string>()}];
        state.source=request.at("source");state.arrivalMs=request.at("arrival_ms");
        state.selectedId=request.at("id");state.ids=ids;state.gaps=gaps;state.text=text;
    }

private:
    static std::vector<double> features(const Observation& state,const std::string& source,int arrival) {
        auto structure=LinguisticPrior::features(state.source,source);
        const int oldChars=LinguisticPrior::characters(state.source);
        const int newChars=LinguisticPrior::characters(source);
        const bool append=source.compare(0,state.source.size(),state.source)==0;
        const std::string delta=append?source.substr(state.source.size()):source;
        const double punctuation=structure[3]+LinguisticPrior::occurrences(delta,"！")+LinguisticPrior::occurrences(delta,"!");
        const size_t count=state.gaps.empty()?0:state.gaps.size()-1;
        double mean=0,minimum=0;
        if(count){mean=std::accumulate(state.gaps.begin(),state.gaps.begin()+count,0.0)/count;
            minimum=*std::min_element(state.gaps.begin(),state.gaps.begin()+count);}
        std::vector<double> out={1.0,double(newChars),double(newChars-oldChars),double(oldChars),punctuation,
            double(newChars-oldChars)/std::max(1,newChars),double(arrival-state.arrivalMs),double(state.ids.size()),mean,minimum};
        out.insert(out.end(),structure.begin()+4,structure.end());
        return out;
    }

    static double predict(const json& model,const std::vector<double>& values) {
        const auto indices=model.at("indices").get<std::vector<int>>();
        const auto mean=model.at("mean").get<std::vector<double>>();
        const auto scale=model.at("scale").get<std::vector<double>>();
        const auto weights=model.at("weights").get<std::vector<double>>();
        if(values.size()!=mean.size() || scale.size()!=mean.size() || indices.size()!=weights.size())
            throw std::runtime_error("gate schema mismatch");
        double result=0;
        for(size_t i=0;i<indices.size();++i){const int j=indices[i];
            if(j<0 || size_t(j)>=values.size() || scale[j]==0 || !std::isfinite(values[j]))
                throw std::runtime_error("invalid gate feature");
            result+=weights[i]*(values[j]-mean[j])/scale[j];
        }
        return std::max(0.0,std::min(1.0,result));
    }

    json mPolicies;
    int mMaximumWait;
    std::map<std::pair<std::string,std::string>,Observation> mStates;
};
} // namespace translate_stream
