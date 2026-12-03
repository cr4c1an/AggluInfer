"""Compile the in-app speech JNI adapter against an official sherpa-onnx release."""
import argparse
from pathlib import Path
import shutil
import subprocess

ROOT=Path(__file__).resolve().parents[1]

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--ndk',type=Path,required=True)
    p.add_argument('--sherpa',type=Path,required=True,help='Directory containing c-api.h and jniLibs/')
    p.add_argument('--output',type=Path,default=ROOT/'build/android-app/native-libs/arm64-v8a')
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
    platform='windows-x86_64' if (a.ndk/'toolchains/llvm/prebuilt/windows-x86_64').exists() else 'linux-x86_64'
    cc=a.ndk/'toolchains/llvm/prebuilt'/platform/'bin'/('clang++.exe' if platform.startswith('windows') else 'clang++')
    libs=a.sherpa/'jniLibs/arm64-v8a'
    for name in ['libsherpa-onnx-c-api.so','libonnxruntime.so']:shutil.copy2(libs/name,a.output/name)
    notices=a.output.parent.parent/'assets/licenses';notices.mkdir(parents=True,exist_ok=True)
    for source,name in [('LICENSE','sherpa-onnx.txt'),('onnxruntime-LICENSE','onnxruntime.txt'),('onnxruntime-ThirdPartyNotices','onnxruntime-third-party.txt')]:
        if (a.sherpa/source).exists():shutil.copy2(a.sherpa/source,notices/name)
    subprocess.run([str(cc),'--target=aarch64-linux-android29','-std=c++17','-O2','-shared','-fPIC',
        '-static-libstdc++','-I'+str(a.sherpa),str(ROOT/'android/app/src/main/cpp/offline_speech.cpp'),
        '-L'+str(libs),'-lsherpa-onnx-c-api','-Wl,-z,max-page-size=16384','-Wl,--build-id=none',
        '-o',str(a.output/'libaggluinfer_speech.so')],check=True)
    print('Built speech libraries in '+str(a.output))

if __name__=='__main__':main()
