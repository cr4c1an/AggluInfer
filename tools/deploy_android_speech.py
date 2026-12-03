"""Deploy speech models after the app creates its own scoped-storage directory."""
import argparse
from pathlib import Path
import shlex
import subprocess
import time

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--adb',default='adb');p.add_argument('--serial',required=True)
    p.add_argument('--models',type=Path,required=True)
    a=p.parse_args();adb=[a.adb,'-s',a.serial]
    def run(*args):return subprocess.run(adb+list(args),check=True,capture_output=True,text=True)
    run('shell','am start -n io.aggluinfer.app/.MainActivity')
    remote='/sdcard/Android/data/io.aggluinfer.app/files/asr'
    # Let Android create the directory under the application UID; shell-created
    # directories can be inaccessible to the app despite readable model files.
    for _ in range(20):
        if subprocess.run(adb+['shell',shlex.join(['test','-d',remote])],capture_output=True).returncode==0:break
        time.sleep(0.5)
    else:raise RuntimeError('The app has not created its speech directory; unlock the device and open it first')
    for name in ['model.int8.onnx','tokens.txt','silero_vad.onnx']:
        print(run('push',str(a.models/name),remote+'/'+name).stdout.strip())
    run('shell','am force-stop io.aggluinfer.app')
    print(run('shell','am start -n io.aggluinfer.app/.MainActivity').stdout.strip())

if __name__=='__main__':main()
