"""Build the platform-only Android app without downloading Gradle dependencies."""
import argparse
import os
from pathlib import Path
import shutil
import subprocess
import zipfile

ROOT=Path(__file__).resolve().parents[1]

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--android-sdk',type=Path,required=True)
    p.add_argument('--jdk',type=Path)
    p.add_argument('--output',type=Path,default=ROOT/'build/android-app')
    p.add_argument('--native-libs',type=Path,help='ABI directories containing speech libraries; defaults to OUTPUT/native-libs')
    p.add_argument('--translation-runtime',type=Path,help='Existing worker, libMNN.so, RPC stub and dsp/ files to package for app startup')
    a=p.parse_args()
    jdk=a.jdk or Path(shutil.which('javac')).resolve().parent.parent
    suffix='.exe' if (jdk/'bin/java.exe').exists() else ''
    def java_tool(name):return str(jdk/'bin'/(name+suffix))
    sdk=a.android_sdk.resolve();platform=sdk/'platforms/android-35/android.jar';tools=sdk/'build-tools/35.0.0'
    app=ROOT/'android/app/src/main';out=a.output.resolve();out.mkdir(parents=True,exist_ok=True)
    def run(*args):subprocess.run([str(x) for x in args],check=True)
    exe='.exe' if (tools/'aapt2.exe').exists() else ''
    run(tools/('aapt2'+exe),'compile','--dir',app/'res','-o',out/'resources.zip')
    generated=out/'generated';classes=out/'classes';dex=out/'dex'
    for folder in [generated,classes,dex]:folder.mkdir(exist_ok=True)
    assets=out/'assets';assets.mkdir(exist_ok=True)
    for name in ['model.example.json','policies.json']:shutil.copy2(ROOT/'configs'/name,assets/name)
    notices=assets/'licenses';notices.mkdir(exist_ok=True)
    for file,name in [('LICENSE','AggluInfer-Apache-2.0.txt'),('NOTICE','AggluInfer-NOTICE.txt'),
        ('third_party/nlohmann/LICENSE.MIT','nlohmann-MIT.txt'),('third_party/cpp-httplib-LICENSE.MIT','cpp-httplib-MIT.txt')]:
        shutil.copy2(ROOT/file,notices/name)
    if a.translation_runtime:
        destination=(a.native_libs or out/'native-libs')/'arm64-v8a';destination.mkdir(parents=True,exist_ok=True)
        for name in ['libMNN.so','libMNN_htpops.so']:shutil.copy2(a.translation_runtime/name,destination/name)
        shutil.copy2(a.translation_runtime/'aggluinfer_translate',destination/'libaggluinfer_worker.so')
        shutil.copy2(a.translation_runtime/'dsp/libMNN_htpops_skelV79.so',destination/'libMNN_htpops_skelV79.so')
        shutil.copy2(out/'aggluinfer_bridge',destination/'libaggluinfer_bridge.so')
    run(tools/('aapt2'+exe),'link','-I',platform,'--manifest',app/'AndroidManifest.xml',
        '--java',generated,'--auto-add-overlay','-A',assets,'-A',app/'assets','-o',out/'unsigned.apk',out/'resources.zip')
    sources=list((app/'java').rglob('*.java'))+list(generated.rglob('*.java'))
    boot=os.pathsep.join([str(tools/'core-lambda-stubs.jar'),str(platform)])
    run(java_tool('javac'),'-encoding','UTF-8','-source','8','-target','8','-Xlint:-options',
        '-bootclasspath',boot,'-d',classes,*sources)
    run(java_tool('jar'),'--create','--file',out/'classes.jar','-C',classes,'.')
    run(java_tool('java'),'-cp',tools/'lib/d8.jar','com.android.tools.r8.D8',
        '--min-api','29','--lib',platform,'--output',dex,out/'classes.jar')
    with zipfile.ZipFile(out/'unsigned.apk','a',compression=zipfile.ZIP_DEFLATED) as apk:
        for f in dex.glob('*.dex'):apk.write(f,f.name)
        libs=a.native_libs or out/'native-libs'
        for f in libs.glob('*/*.so'):apk.write(f,'lib/'+f.parent.name+'/'+f.name)
    run(tools/('zipalign'+exe),'-f','4',out/'unsigned.apk',out/'aligned.apk')
    key=out/'development.keystore'
    if not key.exists():
        run(java_tool('keytool'),'-genkeypair','-keystore',key,'-storepass','android',
            '-keypass','android','-alias','aggluinfer-development','-keyalg','RSA','-keysize','2048',
            '-validity','10000','-dname','CN=AggluInfer Development,O=AggluInfer,C=ZZ')
    result=out/'AggluInfer.apk'
    run(java_tool('java'),'-jar',tools/'lib/apksigner.jar','sign','--ks',key,
        '--ks-key-alias','aggluinfer-development','--ks-pass','pass:android','--key-pass','pass:android',
        '--out',result,out/'aligned.apk')
    run(java_tool('java'),'-jar',tools/'lib/apksigner.jar','verify',result)
    print('Built '+str(result))

if __name__=='__main__':main()
