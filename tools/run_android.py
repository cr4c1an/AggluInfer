"""Deploy one explicitly requested worker run. No tuning, pairing, cleanup or retry."""
import argparse
import json
from pathlib import Path
import re
import shlex
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[1]

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--adb', default='adb')
    p.add_argument('--serial', required=True)
    p.add_argument('--binary', type=Path, required=True)
    p.add_argument('--config', type=Path, default=ROOT/'configs/model.example.json')
    p.add_argument('--policies', type=Path, default=ROOT/'configs/policies.json')
    p.add_argument('--requests', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--remote-dir', default='/data/local/tmp/aggluinfer')
    p.add_argument('--model-dir', required=True, help='Already deployed model directory on Android')
    p.add_argument('--host-lib', type=Path)
    p.add_argument('--rpc-lib', type=Path)
    p.add_argument('--dsp-lib', type=Path)
    p.add_argument('--candidate-vocab', type=Path)
    p.add_argument('--compact-weight', help='Remote compact model weight path')
    p.add_argument('--verify-rows', type=int, choices=range(1,9), default=1)
    p.add_argument('--mode', choices=['natural','replay'], default='natural')
    p.add_argument('--timeout', type=int, default=1800)
    p.add_argument('--dry-run', action='store_true')
    a = p.parse_args()
    if not re.fullmatch(r'/data/local/tmp/[A-Za-z0-9_/-]+', a.remote_dir) or '..' in a.remote_dir:
        p.error('remote-dir must be a simple directory below /data/local/tmp')
    adb = [a.adb, '-s', a.serial]
    remote = a.remote_dir
    env = {'LD_LIBRARY_PATH':remote, 'ADSP_LIBRARY_PATH':remote+'/dsp',
        'MNN_EXPERIMENT_COMPACT_K4V4':'1','MNN_EXPERIMENT_K4V4_G64':'1',
        'MNN_EXPERIMENT_K4V4_G64_PEAK':'1','MNN_EXPERIMENT_FP16_CONV_HISTORY':'1',
        'MNN_EXPERIMENT_FP16_RECURRENT':'1','AGGLU_BINARY_PREFILL':'1',
        'AGGLU_CACHE_PAGE':'256','AGGLU_HALF_SCORE':'1',
        'AGGLU_VERIFY_ROWS':str(a.verify_rows),'AGGLU_PREFIX_CHECKPOINT':'1'}
    if a.compact_weight: env['AGGLU_COMPACT_WEIGHT'] = a.compact_weight
    if a.candidate_vocab: env['AGGLU_TARGET_VOCAB'] = remote+'/target-vocab.json'
    command = shlex.join(['env', *[k+'='+v for k,v in env.items()], remote+'/aggluinfer_translate',
        remote+'/config.json', remote+'/policies.json', a.mode])
    if a.dry_run:
        print(json.dumps({'adb':adb, 'command':command, 'executes':False}, indent=2)); return
    a.output.parent.mkdir(parents=True, exist_ok=True)
    cfg = json.loads(a.config.read_text(encoding='utf-8'))
    cfg.update(base_dir=a.model_dir.rstrip('/')+'/', tmp_path=remote+'/cache')
    subprocess.run(adb+['shell','mkdir','-p',remote+'/dsp',remote+'/cache'],check=True)
    with tempfile.TemporaryDirectory(dir=a.output.parent) as tmp:
        conf = Path(tmp)/'config.json'; conf.write_text(json.dumps(cfg),encoding='utf-8')
        files = [(a.binary,'aggluinfer_translate'),(conf,'config.json'),(a.policies,'policies.json')]
        for local, name in [(a.host_lib,'libMNN.so'),(a.rpc_lib,'libMNN_htpops.so'),
                            (a.dsp_lib,'dsp/libMNN_htpops_skelV79.so'),(a.candidate_vocab,'target-vocab.json')]:
            if local: files.append((local,name))
        for local, name in files:
            subprocess.run(adb+['push',str(local),remote+'/'+name],check=True)
    subprocess.run(adb+['shell','chmod','755',remote+'/aggluinfer_translate'],check=True)
    with a.output.open('w',encoding='utf-8') as out:
        result = subprocess.run(adb+['shell','-T',command],input=a.requests.read_text(encoding='utf-8'),
            text=True,encoding='utf-8',stdout=out,stderr=subprocess.STDOUT,timeout=a.timeout)
    result.check_returncode()

if __name__ == '__main__':
    main()
