"""Start a loopback service around an already-deployed parent worker/model."""
import argparse
import json
from pathlib import Path
import shlex
import subprocess
import tempfile

ROOT=Path(__file__).resolve().parents[1]

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--adb',default='adb');p.add_argument('--serial',required=True)
    p.add_argument('--bridge',type=Path,required=True)
    p.add_argument('--worker',required=True,help='Existing worker executable on Android')
    p.add_argument('--model-dir',required=True)
    p.add_argument('--runtime-dir',required=True,help='Existing libMNN.so, RPC stub and dsp/ directory')
    p.add_argument('--remote-dir',default='/data/local/tmp/aggluinfer-app')
    p.add_argument('--port',type=int,default=8768)
    p.add_argument('--verify-rows',type=int,choices=range(1,9),default=8)
    p.add_argument('--output-dir',type=Path,default=ROOT/'outputs/android-service')
    a=p.parse_args();adb=[a.adb,'-s',a.serial];remote=a.remote_dir
    def call(*args):return subprocess.run(adb+list(args),check=True,capture_output=True,text=True)
    a.output_dir.mkdir(parents=True,exist_ok=True)
    cfg=json.loads((ROOT/'configs/model.example.json').read_text())
    cfg.update(base_dir=a.model_dir.rstrip('/')+'/',tmp_path=remote+'/cache')
    call('shell',shlex.join(['mkdir','-p',remote+'/cache']))
    with tempfile.TemporaryDirectory(dir=a.output_dir) as tmp:
        file=Path(tmp)/'config.json';file.write_text(json.dumps(cfg),encoding='utf-8')
        for local,name in [(a.bridge,'aggluinfer_bridge'),(file,'config.json'),(ROOT/'configs/policies.json','policies.json')]:
            call('push',str(local),remote+'/'+name)
    call('shell',shlex.join(['chmod','755',remote+'/aggluinfer_bridge']))
    env={'LD_LIBRARY_PATH':a.runtime_dir,'ADSP_LIBRARY_PATH':a.runtime_dir+'/dsp',
        'MNN_EXPERIMENT_COMPACT_K4V4':'1','MNN_EXPERIMENT_K4V4_G64':'1','MNN_EXPERIMENT_K4V4_G64_PEAK':'1',
        'MNN_EXPERIMENT_FP16_CONV_HISTORY':'1','MNN_EXPERIMENT_FP16_RECURRENT':'1',
        'AGGLU_BINARY_PREFILL':'1','AGGLU_CACHE_PAGE':'256','AGGLU_HALF_SCORE':'1',
        'AGGLU_VERIFY_ROWS':str(a.verify_rows),'AGGLU_PREFIX_CHECKPOINT':'1'}
    command=shlex.join(['nohup','env',*[k+'='+v for k,v in env.items()],remote+'/aggluinfer_bridge',
        a.worker,remote+'/config.json',remote+'/policies.json',str(a.port)])
    command+=' > '+shlex.quote(remote+'/service.log')+' 2>&1 < /dev/null & echo $!'
    result=call('shell',command)
    (a.output_dir/'service-state.json').write_text(json.dumps({'pid':result.stdout.strip(),'port':a.port,
        'remote_dir':remote},indent=2),encoding='utf-8')
    print(result.stdout.strip())

if __name__=='__main__':main()
