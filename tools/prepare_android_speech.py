"""Download official speech assets to an ignored local directory (no translation weights)."""
import argparse
from pathlib import Path
import tarfile
import urllib.request
import shutil

ROOT=Path(__file__).resolve().parents[1]
SHERPA='https://github.com/k2-fsa/sherpa-onnx'
MODEL='https://huggingface.co/csukuangfj/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17/resolve/main/'

def download(url,path):
    path.parent.mkdir(parents=True,exist_ok=True)
    if path.exists() and path.stat().st_size:return
    temporary=path.with_name(path.name+'.part')
    print('Downloading '+path.name,flush=True)
    urllib.request.urlretrieve(url,temporary);temporary.replace(path)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,default=ROOT/'local/speech')
    p.add_argument('--onnx-notices',type=Path,help='Optional official ONNX Runtime package containing LICENSE and ThirdPartyNotices.txt')
    a=p.parse_args();runtime=a.output/'runtime';models=a.output/'models';version='v2.0.3'
    archive=runtime/'android.tar.bz2'
    download(SHERPA+'/releases/download/'+version+'/sherpa-onnx-'+version+'-android.tar.bz2',archive)
    with tarfile.open(archive) as tar:
        for member in tar.getmembers():
            if member.isfile() and '/arm64-v8a/' in member.name and Path(member.name).name in ['libsherpa-onnx-c-api.so','libonnxruntime.so']:
                dest=runtime/'jniLibs/arm64-v8a'/Path(member.name).name;dest.parent.mkdir(parents=True,exist_ok=True)
                dest.write_bytes(tar.extractfile(member).read())
    for name,url in {
        'c-api.h':SHERPA+'/raw/'+version+'/sherpa-onnx/c-api/c-api.h',
        'LICENSE':SHERPA+'/raw/'+version+'/LICENSE',
    }.items():download(url,runtime/name)
    for source,name in [('LICENSE','onnxruntime-LICENSE'),('ThirdPartyNotices.txt','onnxruntime-ThirdPartyNotices')]:
        if a.onnx_notices:shutil.copy2(a.onnx_notices/source,runtime/name)
        else:download('https://raw.githubusercontent.com/microsoft/onnxruntime/main/'+source,runtime/name)
    for name in ['model.int8.onnx','tokens.txt','LICENSE']:download(MODEL+name,models/name)
    download(SHERPA+'/releases/download/asr-models/silero_vad.onnx',models/'silero_vad.onnx')
    download('https://raw.githubusercontent.com/snakers4/silero-vad/master/LICENSE',models/'silero-LICENSE')
    print('Runtime: '+str(runtime)+'\nModels: '+str(models))

if __name__=='__main__':main()
