// SPDX-License-Identifier: Apache-2.0
#include <jni.h>
#include "c-api.h"
#include <string>
#include <vector>

struct Speech {
    const SherpaOnnxOfflineRecognizer* recognizer=nullptr;
    const SherpaOnnxVoiceActivityDetector* vad=nullptr;
    ~Speech(){
        if(recognizer)SherpaOnnxDestroyOfflineRecognizer(recognizer);
        if(vad)SherpaOnnxDestroyVoiceActivityDetector(vad);
    }
};

extern "C" JNIEXPORT jlong JNICALL
Java_io_aggluinfer_app_OfflineSpeech_create(JNIEnv* env,jclass,jstring directory){
    const char* path=env->GetStringUTFChars(directory,nullptr);
    std::string base(path);env->ReleaseStringUTFChars(directory,path);
    auto* speech=new Speech;
    const auto model=base+"/model.int8.onnx",tokens=base+"/tokens.txt",vad=base+"/silero_vad.onnx";
    SherpaOnnxOfflineRecognizerConfig config{};
    config.decoding_method="greedy_search";
    config.model_config.provider="cpu";config.model_config.num_threads=2;
    config.model_config.tokens=tokens.c_str();
    config.model_config.sense_voice.model=model.c_str();
    config.model_config.sense_voice.language="auto";
    config.model_config.sense_voice.use_itn=1;
    speech->recognizer=SherpaOnnxCreateOfflineRecognizer(&config);
    SherpaOnnxVadModelConfig vc{};
    vc.provider="cpu";vc.num_threads=1;vc.sample_rate=16000;
    vc.silero_vad.model=vad.c_str();vc.silero_vad.threshold=0.5f;
    vc.silero_vad.min_speech_duration=0.2f;vc.silero_vad.min_silence_duration=0.55f;
    vc.silero_vad.max_speech_duration=30;vc.silero_vad.window_size=512;
    speech->vad=SherpaOnnxCreateVoiceActivityDetector(&vc,20);
    if(!speech->recognizer||!speech->vad){delete speech;return 0;}
    return reinterpret_cast<jlong>(speech);
}

static std::vector<float> samples(JNIEnv* env,jshortArray input,jint n){
    std::vector<jshort> pcm(n);env->GetShortArrayRegion(input,0,n,pcm.data());
    std::vector<float> out(n);for(int i=0;i<n;++i)out[i]=pcm[i]/32768.0f;
    return out;
}

extern "C" JNIEXPORT jboolean JNICALL
Java_io_aggluinfer_app_OfflineSpeech_detect(JNIEnv* env,jclass,jlong handle,jshortArray input,jint n){
    auto* speech=reinterpret_cast<Speech*>(handle);auto data=samples(env,input,n);
    SherpaOnnxVoiceActivityDetectorAcceptWaveform(speech->vad,data.data(),n);
    const bool detected=SherpaOnnxVoiceActivityDetectorDetected(speech->vad);
    while(!SherpaOnnxVoiceActivityDetectorEmpty(speech->vad))SherpaOnnxVoiceActivityDetectorPop(speech->vad);
    return detected;
}

extern "C" JNIEXPORT jstring JNICALL
Java_io_aggluinfer_app_OfflineSpeech_recognize(JNIEnv* env,jclass,jlong handle,jshortArray input){
    auto* speech=reinterpret_cast<Speech*>(handle);auto data=samples(env,input,env->GetArrayLength(input));
    const auto* stream=SherpaOnnxCreateOfflineStream(speech->recognizer);
    SherpaOnnxAcceptWaveformOffline(stream,16000,data.data(),data.size());
    SherpaOnnxDecodeOfflineStream(speech->recognizer,stream);
    const auto* result=SherpaOnnxGetOfflineStreamResult(stream);
    auto text=env->NewStringUTF(result->text);
    SherpaOnnxDestroyOfflineRecognizerResult(result);SherpaOnnxDestroyOfflineStream(stream);
    return text;
}

extern "C" JNIEXPORT void JNICALL
Java_io_aggluinfer_app_OfflineSpeech_reset(JNIEnv*,jclass,jlong handle){
    SherpaOnnxVoiceActivityDetectorReset(reinterpret_cast<Speech*>(handle)->vad);
}
extern "C" JNIEXPORT void JNICALL
Java_io_aggluinfer_app_OfflineSpeech_destroy(JNIEnv*,jclass,jlong handle){delete reinterpret_cast<Speech*>(handle);}
