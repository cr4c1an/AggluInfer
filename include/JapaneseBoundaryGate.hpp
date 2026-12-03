#pragma once
#include "linguistic_prior.hpp"
#include <sstream>
#include <string>
#include <vector>

namespace JapaneseBoundaryGate {
struct Result {bool generate;std::string reason;};
inline std::string contentOnly(const std::string& source) {
    std::istringstream lines(source);std::string out,line;
    while(std::getline(lines,line)) {
        if(line.compare(0,std::string("話者").size(),"話者")==0) {
            auto p=line.find("：");size_t width=std::string("：").size();
            if(p==std::string::npos){p=line.find(':');width=1;}
            if(p!=std::string::npos && p<32)line.erase(0,p+width);
        }
        if(!out.empty())out+='\n';out+=line;
    }
    return out;
}
inline std::string compact(std::string s) {
    for(const auto* mark:{" ","\n","\r","\t","。","、","，","！","!","？","?","…","ー","．",".",",","　"}) {
        const std::string part(mark);size_t p=0;
        while((p=s.find(part,p))!=std::string::npos)s.erase(p,part.size());
    }
    return s;
}
inline bool onlyBackchannels(const std::string& content) {
    const auto s=compact(content);if(s.empty())return false;
    size_t p=0;
    while(p<s.size()) {
        bool found=false;
        for(const auto* token:{"そうだよね","そうですね","そうだね","なるほど","わかる","うん","はい","ええ"}) {
            const std::string word(token);
            if(s.compare(p,word.size(),word)==0){p+=word.size();found=true;break;}
        }
        if(!found)return false;
    }
    return true;
}
inline Result decide(const std::string& previous,const std::string& source) {
    if(source.compare(0,previous.size(),previous)!=0)return {true,"ling_source_revision"};
    const std::string delta=contentOnly(source.substr(previous.size()));
    // Check the entire prefix pair so a negation split across arrivals is still detected.
    if(LinguisticPrior::addedAny(previous,source,{"ない","なかった","ません","なく","ずに","しかし","けれど","ところが","ただし","でも","けど"}))
        return {true,"ling_revision_cue"};
    for(unsigned char c:delta)if(c>='0' && c<='9')return {true,"ling_number"};
    if(onlyBackchannels(delta))return {false,"ling_backchannel"};
    // An interlocutor's backchannel does not close the other speaker's unfinished clause.
    std::istringstream lines(delta);std::string line,semantic;
    while(std::getline(lines,line)) {
        if(compact(line).empty() || onlyBackchannels(line))continue;
        if(!semantic.empty())semantic+='\n';semantic+=line;
    }
    const auto tail=compact(semantic);
    if(LinguisticPrior::endsAny(tail,{"ので","から","けど","とか","なんか","そんな","みたいな","たり","ながら","ても","て","で","し"}))
        return {false,"ling_open_clause"};
    return {true,"ling_content_boundary"};
}
}
