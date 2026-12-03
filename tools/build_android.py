"""Configure/build the vendored Android host library and native worker."""
import argparse
from pathlib import Path
import subprocess

ROOT=Path(__file__).resolve().parents[1]

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--ndk',type=Path,required=True)
    p.add_argument('--cmake',default='cmake')
    p.add_argument('--build-dir',type=Path,default=ROOT/'build/android')
    p.add_argument('--jobs',type=int,default=2)
    p.add_argument('--configure-only',action='store_true')
    p.add_argument('--generator',default='Ninja')
    a=p.parse_args()
    source=ROOT/'third_party/mnn'
    build=a.build_dir.resolve();toolchain=a.ndk.resolve()/'build/cmake/android.toolchain.cmake'
    common=['-G',a.generator,'-DCMAKE_TOOLCHAIN_FILE='+str(toolchain),
        '-DANDROID_ABI=arm64-v8a','-DANDROID_PLATFORM=android-29',
        '-DCMAKE_BUILD_TYPE=Release','-DCMAKE_SHARED_LINKER_FLAGS=-Wl,--build-id=none',
        '-DCMAKE_EXE_LINKER_FLAGS=-Wl,--build-id=none']
    subprocess.run([a.cmake,'-S',str(source),'-B',str(build/'mnn'),*common,
        '-DMNN_BUILD_LLM=ON','-DMNN_BUILD_LLM_OMNI=OFF','-DMNN_SUPPORT_TRANSFORMER_FUSE=ON',
        '-DMNN_HEXAGON=ON','-DMNN_OPENCL=OFF','-DMNN_VULKAN=OFF','-DMNN_CUDA=OFF',
        '-DMNN_METAL=OFF','-DMNN_SEP_BUILD=OFF','-DMNN_BUILD_TOOLS=OFF',
        '-DMNN_BUILD_DEMO=OFF','-DMNN_BUILD_TEST=OFF','-DMNN_BUILD_PROTOBUFFER=OFF',
        '-DMNN_BUILD_FOR_ANDROID_COMMAND=ON','-DMNN_BUILD_CONVERTER=OFF',
        '-DMNN_LLM_BUILD_DEMO=OFF','-DLLM_SUPPORT_HTTP_RESOURCE=OFF',
        '-DMNN_GPU_TIME_PROFILE=ON'],check=True)
    # Keep the profiling switch required by the preserved host runtime declarations.
    library=build/'mnn/libMNN.so'
    if not a.configure_only:
        subprocess.run([a.cmake,'--build',str(build/'mnn'),'--target','MNN','--parallel',str(a.jobs)],check=True)
        subprocess.run([a.cmake,'-S',str(ROOT),'-B',str(build/'worker'),*common,
            '-DAGGLU_BUILD_TRANSLATOR=ON','-DMNN_SOURCE_DIR='+str(source),
            '-DMNN_LIBRARY='+str(library)],check=True)
        subprocess.run([a.cmake,'--build',str(build/'worker'),'--target','aggluinfer_translate',
            '--parallel',str(a.jobs)],check=True)

if __name__=='__main__': main()
