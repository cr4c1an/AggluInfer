"""Compile the loopback adapter; the parent translation worker stays unchanged."""
import argparse
from pathlib import Path
import subprocess

ROOT=Path(__file__).resolve().parents[1]

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--ndk',type=Path,required=True)
    p.add_argument('--output',type=Path,default=ROOT/'build/android-app/aggluinfer_bridge')
    a=p.parse_args();platform='windows-x86_64' if (a.ndk/'toolchains/llvm/prebuilt/windows-x86_64').exists() else 'linux-x86_64'
    cc=a.ndk/'toolchains/llvm/prebuilt'/platform/'bin'/('clang++.exe' if platform.startswith('windows') else 'clang++')
    a.output.parent.mkdir(parents=True,exist_ok=True)
    subprocess.run([str(cc),'--target=aarch64-linux-android29','-std=c++17','-O2','-static-libstdc++',
        '-I'+str(ROOT/'include'),'-I'+str(ROOT/'third_party/nlohmann'),'-I'+str(ROOT/'third_party/mnn/transformers/llm/engine/src'),
        str(ROOT/'native/android_bridge.cpp'),'-ldl','-Wl,--build-id=none','-o',str(a.output)],check=True)

if __name__=='__main__':main()
