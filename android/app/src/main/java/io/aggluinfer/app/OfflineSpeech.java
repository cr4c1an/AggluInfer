/* SPDX-License-Identifier: Apache-2.0 */
package io.aggluinfer.app;

import android.media.*;
import android.os.SystemClock;
import java.io.*;
import java.util.*;
import java.util.concurrent.*;

/** Audio capture, bounded-window incremental ASR and silence suppression. */
final class OfflineSpeech {
    interface Listener {
        void ready(String error);
        void text(int segment,String text,boolean complete,long arrivalMs,long workMs);
        void level(float value);
        void stopped(String error);
    }
    private static native long create(String directory);
    private static native boolean detect(long handle,short[] pcm,int size);
    private static native String recognize(long handle,short[] pcm);
    private static native void reset(long handle);
    private static native void destroy(long handle);
    private final ExecutorService decoder=Executors.newSingleThreadExecutor();
    private final ArrayDeque<Clip> queue=new ArrayDeque<>();
    private final Listener listener;
    private volatile boolean running;
    private long handle;
    private AudioRecord microphone;
    private Thread capture;
    private boolean draining;
    private int segment;
    private long started;
    private static class Clip {
        int segment;short[] pcm;boolean complete,end;long arrival;String error;
        Clip(int s,short[] p,boolean last,long t){segment=s;pcm=p;complete=last;arrival=t;}
    }
    OfflineSpeech(File directory,Listener callback){
        listener=callback;
        decoder.execute(()->{
            try {
                if(!new File(directory,"model.int8.onnx").isFile())throw new IOException("尚未准备语音模型");
                System.loadLibrary("aggluinfer_speech");handle=create(directory.getAbsolutePath());
                if(handle==0)throw new IOException("语音模型加载失败");
                listener.ready(null);
            }catch(IOException|LinkageError e){listener.ready(e.getMessage());}
        });
    }
    void start(){
        int bytes=Math.max(8192,AudioRecord.getMinBufferSize(16000,AudioFormat.CHANNEL_IN_MONO,AudioFormat.ENCODING_PCM_16BIT));
        microphone=new AudioRecord(MediaRecorder.AudioSource.VOICE_RECOGNITION,16000,
            AudioFormat.CHANNEL_IN_MONO,AudioFormat.ENCODING_PCM_16BIT,bytes);
        if(microphone.getState()!=AudioRecord.STATE_INITIALIZED){microphone.release();microphone=null;listener.stopped("无法打开麦克风");return;}
        running=true;started=SystemClock.elapsedRealtime();reset(handle);microphone.startRecording();
        capture=new Thread(()->{
            String error=null;
            try {
                Segmenter stream=new Segmenter();short[] frame=new short[512];int used=0;
                while(running){
                    int n=microphone.read(frame,used,512-used,AudioRecord.READ_BLOCKING);
                    if(n<0){if(running)error="录音中断："+n;break;}
                    used+=n;if(used==512){stream.accept(frame);used=0;}
                }
                stream.finish();
            }catch(RuntimeException e){error=e.getMessage();}
            finally{microphone.release();microphone=null;running=false;finishQueue(error);}
        },"AggluInfer microphone");capture.start();
    }
    /** Imported audio uses exactly the same VAD/window/update path as the microphone. */
    void startWave(InputStream input){
        running=true;started=SystemClock.elapsedRealtime();reset(handle);
        capture=new Thread(()->{
            String error=null;
            try(DataInputStream in=new DataInputStream(new BufferedInputStream(input))){
                if(in.readInt()!=0x52494646)throw new IOException("请选择 WAV 音频");
                readIntLE(in);if(in.readInt()!=0x57415645)throw new IOException("请选择 WAV 音频");
                int remaining=0;boolean format=false;
                while(true){
                    int id=in.readInt(),size=readIntLE(in);
                    if(id==0x666d7420){
                        int encoding=readShortLE(in),channels=readShortLE(in),rate=readIntLE(in);
                        readIntLE(in);readShortLE(in);int bits=readShortLE(in);
                        if(encoding!=1||channels!=1||rate!=16000||bits!=16)throw new IOException("需 16 kHz、单声道、16-bit PCM WAV");
                        skip(in,size-16+(size&1));format=true;
                    }else if(id==0x64617461){remaining=size/2;break;}
                    else skip(in,size+(size&1));
                }
                if(!format)throw new IOException("缺少 WAV 格式信息");
                Segmenter stream=new Segmenter();short[] frame=new short[512];long samples=0;
                while(running&&remaining>0){
                    int n=Math.min(512,remaining);Arrays.fill(frame,(short)0);
                    for(int i=0;i<n;i++)frame[i]=(short)readShortLE(in);
                    stream.accept(frame);remaining-=n;samples+=n;
                    long wait=started+samples*1000/16000-SystemClock.elapsedRealtime();
                    if(wait>0)Thread.sleep(wait);
                }
                // Flush VAD with silence, without submitting silence itself to ASR.
                if(running)for(int i=0;i<20;i++)stream.accept(new short[512]);
                stream.finish();
            }catch(Exception e){error=e.getMessage();}
            finally{running=false;finishQueue(error);}
        },"AggluInfer audio import");capture.start();
    }
    private static int readShortLE(DataInputStream in)throws IOException{return in.readUnsignedByte()|(in.readUnsignedByte()<<8);}
    private static int readIntLE(DataInputStream in)throws IOException{return readShortLE(in)|(readShortLE(in)<<16);}
    private static void skip(DataInputStream in,int bytes)throws IOException{while(bytes>0){int n=in.skipBytes(bytes);if(n==0){in.readByte();n=1;}bytes-=n;}}
    void stop(){running=false;AudioRecord mic=microphone;if(mic!=null)mic.stop();}
    private class Segmenter {
        final short[] audio=new short[16000*12+512];
        final ArrayDeque<short[]> preroll=new ArrayDeque<>();
        int used,next=16000,id;boolean active;
        void accept(short[] frame){
            boolean voice=detect(handle,frame,frame.length);
            double energy=0;for(short s:frame)energy+=(double)s*s;
            listener.level((float)Math.min(1,Math.sqrt(energy/frame.length)/4500));
            if(!active&&voice){
                active=true;id=++segment;
                for(short[] p:preroll){System.arraycopy(p,0,audio,used,p.length);used+=p.length;}
                preroll.clear();
            }
            if(active){
                System.arraycopy(frame,0,audio,used,frame.length);used+=frame.length;
                if(!voice||used>=16000*12){emit(true);active=false;used=0;next=16000;}
                else if(used>=next){emit(false);next=used+16000;}
            }else {preroll.addLast(frame.clone());if(preroll.size()>10)preroll.removeFirst();}
        }
        void emit(boolean last){enqueue(new Clip(id,Arrays.copyOf(audio,used),last,SystemClock.elapsedRealtime()-started));}
        void finish(){if(active&&used>0)emit(true);}
    }
    private void finishQueue(String error){Clip end=new Clip(0,null,true,0);end.end=true;end.error=error;enqueue(end);}
    private void enqueue(Clip clip){
        synchronized(queue){
            // Only the newest waiting snapshot of the same segment is useful.
            while(!queue.isEmpty()&&!queue.peekLast().complete&&queue.peekLast().segment==clip.segment)queue.removeLast();
            queue.addLast(clip);
            if(draining)return;draining=true;
        }
        decoder.execute(()->{
            while(true){
                Clip item;
                synchronized(queue){item=queue.pollFirst();if(item==null){draining=false;return;}}
                if(item.end){listener.stopped(item.error);continue;}
                long begin=SystemClock.elapsedRealtime();
                String text=recognize(handle,item.pcm).trim();
                listener.text(item.segment,text,item.complete,item.arrival,SystemClock.elapsedRealtime()-begin);
            }
        });
    }
    void close(){
        stop();
        // The capture thread must stop using VAD before its native state is freed.
        new Thread(()->{
            try{if(capture!=null)capture.join();}catch(InterruptedException e){Thread.currentThread().interrupt();}
            decoder.execute(()->{if(handle!=0){destroy(handle);handle=0;}});decoder.shutdown();
        },"AggluInfer speech cleanup").start();
    }
}
