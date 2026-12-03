// SPDX-License-Identifier: Apache-2.0
// Loopback adapter for the unchanged translation worker.
#include "httplib.h"
#include "json.hpp"
#include "KoreanBoundaryGate.hpp"
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <dlfcn.h>
#include <iostream>
#include <map>
#include <mutex>
#include <signal.h>
#include <string>
#include <thread>
#include <unistd.h>
#include <sys/wait.h>
#include <sys/prctl.h>

using json=nlohmann::json;

static std::string languageName(const std::string& code){
    if(code=="ja")return "日语";if(code=="ko")return "韩语";return "简体中文";
}

static std::string gateContent(std::string source){
    // Keep lexical marks such as the Japanese long-vowel mark and quotation marks.
    for(const auto* mark:{" ","\n","\r","\t","　","。","、","，","．",".",",","？","?","！","!"}){
        const std::string part(mark);size_t at=0;
        while((at=source.find(part,at))!=std::string::npos)source.erase(at,part.size());
    }
    return source;
}

class Worker {
public:
    std::atomic<bool> ready{false},alive{true},backendFailed{false};
    Worker(char** argv) {
        int input[2],output[2];pipe(input);pipe(output);
        pid=fork();
        if(pid==0){
            prctl(PR_SET_PDEATHSIG,SIGTERM);
            dup2(input[0],STDIN_FILENO);dup2(output[1],STDOUT_FILENO);dup2(output[1],STDERR_FILENO);
            close(input[0]);close(input[1]);close(output[0]);close(output[1]);
            execl(argv[1],argv[1],argv[2],argv[3],"natural",nullptr);_exit(127);
        }
        close(input[0]);close(output[1]);
        in=fdopen(input[1],"w");out=fdopen(output[0],"r");
        reader=std::thread([this]{
            char* line=nullptr;size_t cap=0;
            while(getline(&line,&cap,out)>0){
                std::string s(line);
                if(s.rfind("@@EVENT@@",0)!=0)std::cerr<<s;
                if(s.find("Open libcdsprpc.so failed")!=std::string::npos || s.find("Can't Find type=10 backend")!=std::string::npos){
                    backendFailed=true;ready=false;kill(pid,SIGTERM);
                }
                if(s.rfind("@@READY@@",0)==0&&!backendFailed)ready=true;
                if(s.rfind("@@EVENT@@",0)==0){
                    auto event=json::parse(s.substr(9));
                    {std::lock_guard<std::mutex> lock(mutex);events[event.at("id")]=event;}
                    changed.notify_all();
                }
            }
            free(line);alive=false;ready=false;changed.notify_all();
        });
    }
    ~Worker(){fclose(in);kill(pid,SIGTERM);if(reader.joinable())reader.join();fclose(out);waitpid(pid,nullptr,0);}

    json translate(const json& body){
        std::lock_guard<std::mutex> serial(invocation);
        const std::string source=body.at("source"),session=body.value("session",std::string("app"));
        const std::string from=body.value("from",std::string("ja")),to=body.value("to",std::string("zh"));
        if(source.empty())return {{"text",""},{"generated",false}};
        const bool reset=session!=lastSession || from!=lastFrom || to!=lastTo;
        if(reset){lastInputTokens=0;lastSource.clear();lastText.clear();}
        const bool append=source.compare(0,lastSource.size(),lastSource)==0;
        const std::string fromName=languageName(from),toName=languageName(to);
        const std::string system="你是一名专业口译员。将用户提供的"+fromName+"翻译成"+toName+"。只输出译文，不要解释，不要补充原文没有的信息。";
        const std::string prompt="<|im_start|>system\n"+system+"<|im_end|>\n<|im_start|>user\n"+source+
            "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n";
        const std::string id="app-"+std::to_string(++sequence);
        const int prefix=append?std::max(0,lastInputTokens-64):0;
        // Growing transcripts need more room than the short-utterance budget.
        const int outputBudget=std::max(256,std::min(2048,int(source.size())));
        // ASR revises spacing and punctuation on each snapshot. Compare lexical
        // content for scheduling, while the model prompt retains the full text.
        const auto gateSource=from=="ko"?KoreanBoundaryGate::normalize(source):
            from=="ja"&&body.value("asr",false)?gateContent(source):source;
        json request={{"id",id},{"stream_id",session},{"source_lang",from},{"source",gateSource},
            {"system",system},{"prompt",prompt},{"arrival_ms",body.value("arrival_ms",0)},
            {"mode",body.value("smart",true)?"linguistic":"always"},{"reset_draft",reset},
            {"is_final",body.value("final",true)},{"steps",outputBudget},{"use_prefix_cache",prefix>0},
            {"cache_prefix_tokens",prefix}};
        const auto line=request.dump()+"\n";fwrite(line.data(),1,line.size(),in);fflush(in);
        std::unique_lock<std::mutex> lock(mutex);
        if(!changed.wait_for(lock,std::chrono::seconds(90),[&]{return events.count(id)||!alive;}))
            throw std::runtime_error("Translation timeout");
        if(!events.count(id))throw std::runtime_error("Translation worker exited");
        auto event=events.at(id);events.erase(id);lock.unlock();
        json result={{"generated",event.at("generated")},{"reason",event.at("reason")}};
        result["gate_source"]=gateSource;
        result["output_budget"]=outputBudget;
        if(event.at("generated")){
            const auto& inference=event.at("inference");lastText=inference.at("text");
            lastInputTokens=inference.at("input_tokens");lastSource=source;
            result["work_ms"]=event.at("total_ms");
            result["output_tokens"]=inference.at("output_tokens");
            result["finish_reason"]=inference.at("finish_reason");
        }
        lastSession=session;lastFrom=from;lastTo=to;result["text"]=lastText;
        return result;
    }
private:
    pid_t pid;FILE *in,*out;std::thread reader;
    std::mutex invocation,mutex;std::condition_variable changed;std::map<std::string,json> events;
    std::string lastSession,lastFrom,lastTo,lastSource,lastText;int lastInputTokens=0,sequence=0;
};

int main(int argc,char** argv){
    if(argc!=5){std::cerr<<"Usage: aggluinfer_bridge WORKER CONFIG POLICIES PORT\n";return 2;}
    // Fail visibly rather than starting a CPU fallback when Android cannot
    // resolve the vendor DSP transport library in the app's process namespace.
    if(std::getenv("AGGLU_REQUIRE_DSP")&&!dlopen("libcdsprpc.so",RTLD_LAZY|RTLD_LOCAL)){
        std::cerr<<"DSP transport unavailable: "<<dlerror()<<std::endl;return 3;
    }
    signal(SIGPIPE,SIG_IGN);
    Worker worker(argv);httplib::Server server;
    server.set_payload_max_length(1024*1024);
    server.Get("/health",[&](const auto&,auto& response){
        response.set_content(json{{"ready",bool(worker.ready)},{"alive",bool(worker.alive)},
            {"name","AggluInfer"},{"model","Index-Translate-2B"},{"backend","MNN · Hexagon V79"},
            {"backend_failed",bool(worker.backendFailed)}}.dump(),"application/json");
    });
    server.Post("/translate",[&](const auto& request,auto& response){
        if(!worker.ready){response.status=503;response.set_content("{\"error\":\"Engine is loading\"}","application/json");return;}
        try{response.set_content(worker.translate(json::parse(request.body)).dump(),"application/json");}
        catch(const std::exception& e){response.status=500;response.set_content(json{{"error",e.what()}}.dump(),"application/json");}
    });
    std::cout<<"AggluInfer app bridge listening on loopback\n"<<std::flush;
    return server.listen("127.0.0.1",std::atoi(argv[4]))?0:1;
}
