/* SPDX-License-Identifier: Apache-2.0 */
package io.aggluinfer.app;

import android.app.Service;
import android.content.Intent;
import android.os.IBinder;
import org.json.JSONObject;
import java.io.*;
import java.nio.charset.StandardCharsets;
import java.net.*;
import java.util.Map;

/** Own the native bridge process independently of Activity recreation. */
public class TranslationService extends Service {
    static volatile String status="本地翻译尚未启动";
    private Process process;
    @Override public void onCreate(){
        super.onCreate();
        new Thread(()->{
            try(Socket existing=new Socket()){
                existing.connect(new InetSocketAddress("127.0.0.1",8768),400);status="已连接现有本机服务";stopSelf();return;
            }catch(IOException ignored){}
            File libs=new File(getApplicationInfo().nativeLibraryDir),model=new File(getExternalFilesDir(null),"translation");
            if(!new File(libs,"libaggluinfer_worker.so").isFile()){status="此安装包未包含翻译运行库";stopSelf();return;}
            if(!new File(model,"llm.mnn.weight").isFile()){status="尚未准备本地翻译模型";stopSelf();return;}
            try {
                JSONObject config=new JSONObject(asset("model.example.json"));
                File cache=new File(getCacheDir(),"translation");cache.mkdirs();
                config.put("base_dir",model.getAbsolutePath()+"/").put("tmp_path",cache.getAbsolutePath());
                File cfg=new File(getFilesDir(),"translation-config.json"),policies=new File(getFilesDir(),"policies.json");
                write(cfg,config.toString());write(policies,asset("policies.json"));
                ProcessBuilder builder=new ProcessBuilder(new File(libs,"libaggluinfer_bridge.so").getAbsolutePath(),
                    new File(libs,"libaggluinfer_worker.so").getAbsolutePath(),cfg.getAbsolutePath(),policies.getAbsolutePath(),"8768");
                Map<String,String> env=builder.environment();env.put("LD_LIBRARY_PATH",libs.getAbsolutePath()+":/system/lib64:/vendor/lib64");env.put("ADSP_LIBRARY_PATH",libs.getAbsolutePath());
                for(String key:new String[]{"MNN_EXPERIMENT_COMPACT_K4V4","MNN_EXPERIMENT_K4V4_G64","MNN_EXPERIMENT_K4V4_G64_PEAK",
                    "MNN_EXPERIMENT_FP16_CONV_HISTORY","MNN_EXPERIMENT_FP16_RECURRENT","AGGLU_BINARY_PREFILL","AGGLU_HALF_SCORE","AGGLU_PREFIX_CHECKPOINT"})env.put(key,"1");
                env.put("AGGLU_CACHE_PAGE","256");env.put("AGGLU_VERIFY_ROWS","8");
                env.put("AGGLU_REQUIRE_DSP","1");
                builder.redirectErrorStream(true).redirectOutput(new File(getFilesDir(),"translation-engine.log"));
                status="正在启动 MNN 翻译";process=builder.start();int code=process.waitFor();
                status="翻译进程已退出（"+code+"）";
                if(code!=0){
                    File log=new File(getFilesDir(),"translation-engine.log");
                    try(FileInputStream in=new FileInputStream(log);FileOutputStream out=new FileOutputStream(new File(getExternalFilesDir(null),"last-engine-error.txt"))){
                        byte[] bytes=new byte[4096];int n;while((n=in.read(bytes))!=-1)out.write(bytes,0,n);
                    }
                }
            }catch(Exception e){status="翻译启动失败："+e.getMessage();}
            stopSelf();
        },"AggluInfer engine").start();
    }
    private String asset(String name)throws IOException{
        try(InputStream in=getAssets().open(name)){
            ByteArrayOutputStream out=new ByteArrayOutputStream();byte[] bytes=new byte[4096];int n;
            while((n=in.read(bytes))!=-1)out.write(bytes,0,n);return out.toString("UTF-8");
        }
    }
    private static void write(File file,String value)throws IOException{
        try(FileOutputStream out=new FileOutputStream(file)){out.write(value.getBytes(StandardCharsets.UTF_8));}
    }
    @Override public int onStartCommand(Intent intent,int flags,int id){return START_NOT_STICKY;}
    @Override public IBinder onBind(Intent intent){return null;}
    @Override public void onDestroy(){if(process!=null)process.destroy();super.onDestroy();}
}
