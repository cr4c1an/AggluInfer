// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "linguistic_prior.hpp"
#include <sstream>
#include <string>
#include <vector>

namespace KoreanBoundaryGate {
struct Result {bool generate;std::string reason;};

// Korean word spacing is meaningful. Remove ASR punctuation jitter, but retain
// one separator between eojeol (space-delimited word/particle/ending groups).
inline std::string normalize(std::string text){
    for(const auto* mark:{"。","、","，","．",".",",","？","?","！","!","…"}){
        const std::string part(mark);size_t at=0;
        while((at=text.find(part,at))!=std::string::npos)text.erase(at,part.size());
    }
    std::istringstream input(text);std::string word,out;
    while(input>>word){if(!out.empty())out+=' ';out+=word;}
    return out;
}
inline std::vector<std::string> words(const std::string& text){
    std::istringstream input(text);std::vector<std::string> out;std::string word;
    while(input>>word)out.push_back(word);return out;
}
inline bool backchannel(const std::string& word){
    for(const auto* item:{"네","예","응","음","어","아","맞아요","그렇군요"})if(word==item)return true;
    return false;
}
inline int negatives(const std::string& text){
    int count=0;
    for(const auto& word:words(text)){
        if(word=="안"||word=="못"||word.find("않")!=std::string::npos||word.find("없")!=std::string::npos)++count;
        else for(const auto* start:{"아니","아닙","아닌","아닐","못하","못해","못했","못한","못할","못합"})
            if(word.rfind(start,0)==0){++count;break;}
    }
    return count;
}
inline bool formalEnding(const std::string& word,const char* ending){
    const std::string suffix(ending);
    if(!LinguisticPrior::endsAny(word,{ending})||word.size()<suffix.size()+3)return false;
    const auto at=word.size()-suffix.size()-3;
    const auto syllable=((static_cast<unsigned char>(word[at])&15)<<12)|
        ((static_cast<unsigned char>(word[at+1])&63)<<6)|(static_cast<unsigned char>(word[at+2])&63);
    // Formal -ㅂ니까 / -ㅂ니다: the preceding Hangul syllable ends in ㅂ.
    return syllable>=0xac00&&syllable<=0xd7a3&&(syllable-0xac00)%28==17;
}
inline Result decide(const std::string& previous,const std::string& source){
    if(source.compare(0,previous.size(),previous)!=0)return {true,"ko_source_revision"};
    const auto delta=normalize(source.substr(previous.size()));
    if(negatives(source)>negatives(previous)||LinguisticPrior::addedAny(previous,source,{"하지만","그러나","그런데","그렇지만","반면","다만"}))
        return {true,"ko_revision_cue"};
    for(unsigned char c:delta)if(c>='0'&&c<='9')return {true,"ko_number"};
    auto tokens=words(delta);bool onlyResponses=!tokens.empty();std::string tail;
    for(const auto& token:tokens){if(!backchannel(token)){onlyResponses=false;tail=token;}}
    if(onlyResponses)return {false,"ko_backchannel"};
    // Check full polite endings before connective suffixes: e.g. 합니까 is
    // a question, while 하니까 can introduce a reason. Do not hold bare 는데:
    // it can also end a conversational turn. Nor treat every 고/면 as a suffix
    // (사고, 라면 can be nouns). This is a small heuristic, not a parser.
    if(formalEnding(tail,"니까")||formalEnding(tail,"니다")||LinguisticPrior::endsAny(tail,{"습니다","합니다","입니다","됩니다","갑니다","옵니다",
        "습니까","합니까","입니까","됩니까","어요","아요","해요","예요","에요","죠","네요","군요","거든요","나요","까요","세요","십시오",
        "했다","한다","된다","있다","없다","이다"}))return {true,"ko_sentence_end"};
    if(LinguisticPrior::endsAny(tail,{"지만","으면","다면","려면","면서","려고","니까","므로","어서","아서","해서","하고","되고","이고","으며","거나"}))
        return {false,"ko_open_clause"};
    if(LinguisticPrior::endsAny(tail,{"에서는","에게는","으로는","까지는","부터는","에서","에게","으로","까지","부터"}))
        return {false,"ko_pending_predicate"};
    return {true,"ko_content_boundary"};
}
}
