/* SPDX-License-Identifier: Apache-2.0 */
package io.aggluinfer.app;

import android.Manifest;
import android.app.*;
import android.content.*;
import android.content.pm.PackageManager;
import android.content.res.Configuration;
import android.graphics.*;
import android.graphics.drawable.GradientDrawable;
import android.os.*;
import android.speech.tts.TextToSpeech;
import android.view.*;
import android.view.inputmethod.InputMethodManager;
import android.widget.*;
import org.json.JSONObject;
import org.json.JSONArray;
import java.io.*;
import java.net.*;
import java.nio.charset.StandardCharsets;
import java.util.*;
import java.util.concurrent.*;

public class MainActivity extends Activity {
    private static final int BG=0xffF5F6F2, INK=0xff193D37, MUTED=0xff71827B;
    private static final int LINE=0xffE3E8DF, LIME=0xffD8EE9A, SOFT=0xffEDF2E7;
    private final Handler ui=new Handler(Looper.getMainLooper());
    private final ExecutorService io=Executors.newFixedThreadPool(2);
    private TextView sourceView,targetView,sourceCount,targetStatus,connection,connectionNote,primaryText;
    private TextView sourceLanguage,targetLanguage;
    private Icon primaryIcon;
    private Wave wave;
    private OfflineSpeech speech;
    private boolean speechReady,speechDraining,replaying,replayInputDone,sourceIsSpeech;
    private String speechError="正在加载语音模型",utteranceBase="",gateStatus="等待说话";
    private int lastSegment=-1,generated,held,submitted,coalesced;
    private long workMs;
    private int pendingArrival;
    private TextView decisionNote,stats,modeButton;
    private final ArrayList<JSONObject> trajectory=new ArrayList<>(),events=new ArrayList<>();
    private TextToSpeech tts;
    private boolean ttsReady,recording,engineReady,busy,smart=true,stopped;
    private String from="ja",to="zh",source="",target="",committedSource="",pending=null;
    private boolean pendingFinal=true;
    private String session="ui-"+System.currentTimeMillis();
    private String sharedText;
    private android.net.Uri sharedAudio;
    private String lastError="";
    private long origin=SystemClock.elapsedRealtime();
    private int port=8768;
    private final ArrayList<String> history=new ArrayList<>();

    @Override public void onCreate(Bundle saved){
        super.onCreate(saved);
        port=getPreferences(0).getInt("port",8768);
        from=getPreferences(0).getString("source_lang","ja");to=getPreferences(0).getString("target_lang","zh");
        if(saved!=null){source=saved.getString("source","");target=saved.getString("target","");
            from=saved.getString("from","ja");to=saved.getString("to","zh");session=saved.getString("session",session);origin=saved.getLong("origin",origin);}
        committedSource=source;
        getWindow().addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON);
        getWindow().getDecorView().setSystemUiVisibility(View.SYSTEM_UI_FLAG_LIGHT_STATUS_BAR|View.SYSTEM_UI_FLAG_LIGHT_NAVIGATION_BAR);
        build();
        if(saved==null&&Intent.ACTION_SEND.equals(getIntent().getAction()))sharedText=getIntent().getStringExtra(Intent.EXTRA_TEXT);
        if(saved==null&&Intent.ACTION_VIEW.equals(getIntent().getAction())&&"audio/wav".equals(getIntent().getType()))sharedAudio=getIntent().getData();
        tts=new TextToSpeech(this,status->{ttsReady=status==TextToSpeech.SUCCESS;});
        File speechDirectory=new File(getExternalFilesDir(null),"asr");speechDirectory.mkdirs();
        new File(getExternalFilesDir(null),"translation").mkdirs();
        if(port==8768&&new File(getApplicationInfo().nativeLibraryDir,"libaggluinfer_worker.so").isFile())startService(new Intent(this,TranslationService.class));
        speech=new OfflineSpeech(speechDirectory,new OfflineSpeech.Listener(){
            public void ready(String error){ui.post(()->{speechReady=error==null;speechError=error;updateRecording();openPendingAudio();});}
            public void level(float value){ui.post(()->{wave.level=value;wave.invalidate();});}
            public void text(int segment,String text,boolean complete,long audioMs,long asrMs){
                ui.post(()->applyRecognition(segment,text,complete,audioMs,asrMs));
            }
            public void stopped(String error){ui.post(()->{
                recording=false;speechDraining=false;wave.level=0;updateRecording();
                gateStatus=source.isEmpty()?"未检测到语音":"输入结束 · 正在译完";updateText();
                if(error!=null){lastError="语音输入中断";toast(error);}
                if(!stopped&&!source.isEmpty()){recordUpdate(true,0,0);translate(true);}
                else if(!stopped)saveTrace();
            });}
        });
        ui.post(healthLoop);
    }

    private void build(){
        LinearLayout root=new LinearLayout(this);root.setOrientation(LinearLayout.HORIZONTAL);root.setBackgroundColor(BG);
        root.setOnApplyWindowInsetsListener((v,insets)->{
            if(Build.VERSION.SDK_INT>=30){android.graphics.Insets b=insets.getInsets(WindowInsets.Type.systemBars());v.setPadding(b.left,b.top,b.right,b.bottom);}
            return insets;
        });
        setContentView(root);
        boolean wide=getResources().getConfiguration().orientation==Configuration.ORIENTATION_LANDSCAPE;
        LinearLayout rail=new LinearLayout(this);rail.setOrientation(LinearLayout.VERTICAL);rail.setGravity(Gravity.CENTER_HORIZONTAL);
        rail.setPadding(0,dp(24),0,dp(22));root.addView(rail,new LinearLayout.LayoutParams(dp(wide?84:64),-1));
        Icon logo=new Icon("logo",INK);rail.addView(logo,new LinearLayout.LayoutParams(dp(44),dp(44)));
        View gap=new View(this);rail.addView(gap,new LinearLayout.LayoutParams(1,dp(58)));
        addNav(rail,"chat","对话",true,()->{});
        addNav(rail,"history","记录",false,this::showHistory);
        rail.addView(new View(this),new LinearLayout.LayoutParams(1,0,1));
        addNav(rail,"settings","设置",false,this::settings);
        View divider=new View(this);divider.setBackgroundColor(LINE);root.addView(divider,new LinearLayout.LayoutParams(dp(1),-1));

        LinearLayout main=new LinearLayout(this);main.setOrientation(LinearLayout.VERTICAL);
        main.setPadding(dp(wide?34:20),dp(24),dp(wide?34:20),dp(18));root.addView(main,new LinearLayout.LayoutParams(0,-1,1));
        LinearLayout header=row();
        LinearLayout title=new LinearLayout(this);title.setOrientation(LinearLayout.VERTICAL);
        TextView brand=text("AggluInfer",wide?32:27,INK,true);brand.setLetterSpacing(-0.025f);title.addView(brand);
        header.addView(title,new LinearLayout.LayoutParams(0,-2,1));
        LinearLayout badge=row();badge.setPadding(dp(13),dp(9),dp(13),dp(9));badge.setBackground(shape(0xffE8EDDF,20,false));
        Icon lock=new Icon("lock",INK);badge.addView(lock,new LinearLayout.LayoutParams(dp(14),dp(14)));
        TextView local=text("本地翻译",12,INK,true);marginAdd(badge,local,new LinearLayout.LayoutParams(-2,-2),6,0,0,0);
        header.addView(badge);main.addView(header,new LinearLayout.LayoutParams(-1,-2));

        LinearLayout languages=row();languages.setPadding(dp(22),0,dp(22),0);languages.setBackground(shape(Color.WHITE,20,true));
        LinearLayout sourceBlock=languageBlock(true);languages.addView(sourceBlock,new LinearLayout.LayoutParams(0,-2,1));
        Icon swap=new Icon("swap",INK);swap.setPadding(dp(9),dp(9),dp(9),dp(9));swap.setBackground(shape(BG,30,false));
        swap.setContentDescription("切换翻译方向");swap.setOnClickListener(v->swapLanguages());languages.addView(swap,new LinearLayout.LayoutParams(dp(38),dp(38)));
        LinearLayout targetBlock=languageBlock(false);targetBlock.setGravity(Gravity.RIGHT);languages.addView(targetBlock,new LinearLayout.LayoutParams(0,-2,1));
        marginAdd(main,languages,new LinearLayout.LayoutParams(-1,dp(72)),0,24,0,0);

        LinearLayout decisions=row();
        modeButton=text("",12,INK,true);modeButton.setPadding(dp(12),dp(8),dp(12),dp(8));modeButton.setBackground(shape(LIME,12,false));
        modeButton.setOnClickListener(v->chooseMode());decisions.addView(modeButton);
        decisionNote=text("等待说话",12,MUTED,false);marginAdd(decisions,decisionNote,new LinearLayout.LayoutParams(0,-2,1),12,0,0,0);
        stats=text("",11,MUTED,false);decisions.addView(stats);
        marginAdd(main,decisions,new LinearLayout.LayoutParams(-1,dp(42)),0,8,0,0);

        LinearLayout cards=new LinearLayout(this);cards.setOrientation(wide?LinearLayout.HORIZONTAL:LinearLayout.VERTICAL);
        LinearLayout a=card(false),b=card(true);
        LinearLayout.LayoutParams ap=new LinearLayout.LayoutParams(wide?0:-1,wide?-1:0,1);
        LinearLayout.LayoutParams bp=new LinearLayout.LayoutParams(wide?0:-1,wide?-1:0,1);
        if(wide)bp.leftMargin=dp(18);else bp.topMargin=dp(14);
        cards.addView(a,ap);cards.addView(b,bp);
        marginAdd(main,cards,new LinearLayout.LayoutParams(-1,0,1),0,20,0,0);

        LinearLayout controls=row();controls.setGravity(Gravity.CENTER_VERTICAL);
        LinearLayout health=new LinearLayout(this);health.setOrientation(LinearLayout.VERTICAL);
        connection=text("正在连接本机引擎",13,INK,true);health.addView(connection);
        connectionNote=text("输入内容仅发往本机服务",11,MUTED,false);marginAdd(health,connectionNote,new LinearLayout.LayoutParams(-2,-2),0,5,0,0);
        controls.addView(health,new LinearLayout.LayoutParams(0,-2,1));
        LinearLayout primary=row();primary.setGravity(Gravity.CENTER);primary.setBackground(shape(INK,40,false));
        primary.setElevation(dp(3));primaryIcon=new Icon("mic",Color.WHITE);primary.addView(primaryIcon,new LinearLayout.LayoutParams(dp(23),dp(23)));
        primaryText=text("开始对话",16,Color.WHITE,true);marginAdd(primary,primaryText,new LinearLayout.LayoutParams(-2,-2),10,0,0,0);
        primary.setContentDescription("开始对话");primary.setOnClickListener(v->record());controls.addView(primary,new LinearLayout.LayoutParams(dp(wide?210:170),dp(62)));
        LinearLayout extra=row();extra.setGravity(Gravity.RIGHT|Gravity.CENTER_VERTICAL);
        extra.addView(action("keyboard","文字输入",this::edit),new LinearLayout.LayoutParams(dp(52),dp(52)));
        LinearLayout.LayoutParams ep=new LinearLayout.LayoutParams(dp(52),dp(52));ep.leftMargin=dp(8);
        extra.addView(action("clear","清空对话",this::clear),ep);
        controls.addView(extra,new LinearLayout.LayoutParams(0,-2,wide?1:0.6f));
        marginAdd(main,controls,new LinearLayout.LayoutParams(-1,dp(94)),0,10,0,0);
        updateText();updateRecording();
    }

    private LinearLayout languageBlock(boolean first){
        LinearLayout b=new LinearLayout(this);b.setOrientation(LinearLayout.VERTICAL);
        TextView label=text(first?"原文语言":"译文语言",11,MUTED,false);if(!first)label.setGravity(Gravity.RIGHT);b.addView(label);
        TextView value=text(first?language(from):language(to),18,INK,true);
        marginAdd(b,value,new LinearLayout.LayoutParams(-2,-2),0,4,0,0);
        if(first)sourceLanguage=value;else targetLanguage=value;
        b.setOnClickListener(v->chooseLanguages());return b;
    }

    private LinearLayout card(boolean translated){
        LinearLayout c=new LinearLayout(this);c.setOrientation(LinearLayout.VERTICAL);c.setPadding(dp(24),dp(22),dp(24),dp(18));
        c.setBackground(shape(translated?SOFT:Color.WHITE,24,!translated));
        LinearLayout top=row();Icon icon=new Icon(translated?"spark":"chat",INK);top.addView(icon,new LinearLayout.LayoutParams(dp(18),dp(18)));
        TextView label=text(translated?"译文":"原文",13,INK,true);marginAdd(top,label,new LinearLayout.LayoutParams(0,-2,1),8,0,0,0);
        if(translated){targetStatus=text("等待输入",11,MUTED,false);top.addView(targetStatus);}
        else {wave=new Wave();top.addView(wave,new LinearLayout.LayoutParams(dp(60),dp(20)));}
        c.addView(top,new LinearLayout.LayoutParams(-1,-2));
        ScrollView scroll=new ScrollView(this);scroll.setFillViewport(true);scroll.setOverScrollMode(View.OVER_SCROLL_NEVER);scroll.setVerticalScrollBarEnabled(false);
        TextView body=text("",23,INK,false);body.setLineSpacing(dp(9),1);body.setTextIsSelectable(true);body.setPadding(0,dp(26),0,dp(18));
        scroll.addView(body,new ScrollView.LayoutParams(-1,-1));
        marginAdd(c,scroll,new LinearLayout.LayoutParams(-1,0,1),0,8,0,0);
        if(translated)targetView=body;else {sourceView=body;body.setOnClickListener(v->edit());}
        View line=new View(this);line.setBackgroundColor(translated?0xffDCE5D4:LINE);c.addView(line,new LinearLayout.LayoutParams(-1,dp(1)));
        LinearLayout footer=row();
        if(translated){footer.addView(new View(this),new LinearLayout.LayoutParams(0,1,1));
            TextView speak=smallAction("朗读",this::speak);footer.addView(speak);
            TextView copy=smallAction("复制",()->copy(target));marginAdd(footer,copy,new LinearLayout.LayoutParams(-2,-2),18,0,0,0);
        }else {sourceCount=text("",11,MUTED,false);footer.addView(sourceCount,new LinearLayout.LayoutParams(0,-2,1));
            footer.addView(smallAction("编辑",this::edit));}
        marginAdd(c,footer,new LinearLayout.LayoutParams(-1,dp(38)),0,7,0,0);return c;
    }

    private void addNav(LinearLayout rail,String name,String label,boolean active,Runnable action){
        LinearLayout box=new LinearLayout(this);box.setOrientation(LinearLayout.VERTICAL);box.setGravity(Gravity.CENTER);
        Icon icon=new Icon(name,active?INK:MUTED);icon.setPadding(dp(12),dp(12),dp(12),dp(12));
        if(active)icon.setBackground(shape(LIME,17,false));box.addView(icon,new LinearLayout.LayoutParams(dp(48),dp(48)));
        TextView t=text(label,10,active?INK:MUTED,active);t.setGravity(Gravity.CENTER);marginAdd(box,t,new LinearLayout.LayoutParams(-1,-2),0,6,0,0);
        box.setContentDescription(label);box.setOnClickListener(v->action.run());marginAdd(rail,box,new LinearLayout.LayoutParams(-1,dp(88)),0,0,0,0);
    }
    private View action(String icon,String label,Runnable callback){Icon v=new Icon(icon,INK);v.setPadding(dp(15),dp(15),dp(15),dp(15));
        v.setBackground(shape(Color.WHITE,18,true));v.setContentDescription(label);v.setOnClickListener(x->callback.run());return v;}
    private TextView smallAction(String value,Runnable callback){TextView t=text(value,12,INK,true);t.setPadding(dp(4),dp(8),dp(4),dp(8));t.setOnClickListener(v->callback.run());return t;}
    private TextView text(String value,int size,int color,boolean bold){TextView t=new TextView(this);t.setText(value);t.setTextSize(size);t.setTextColor(color);
        t.setFontFeatureSettings("kern");t.setTypeface(Typeface.create(bold?"sans-serif-medium":"sans-serif",Typeface.NORMAL));t.setIncludeFontPadding(false);return t;}
    private LinearLayout row(){LinearLayout v=new LinearLayout(this);v.setOrientation(LinearLayout.HORIZONTAL);v.setGravity(Gravity.CENTER_VERTICAL);return v;}
    private GradientDrawable shape(int color,int radius,boolean border){GradientDrawable d=new GradientDrawable();d.setColor(color);d.setCornerRadius(dp(radius));if(border)d.setStroke(dp(1),LINE);return d;}
    private void marginAdd(LinearLayout parent,View child,LinearLayout.LayoutParams p,int l,int t,int r,int b){p.setMargins(dp(l),dp(t),dp(r),dp(b));parent.addView(child,p);}
    private int dp(float value){return Math.round(value*getResources().getDisplayMetrics().density);}
    private String language(String code){return code.equals("ja")?"日语":code.equals("ko")?"韩语":"中文";}

    private void updateText(){
        sourceView.setText(source);sourceView.setTextSize(source.isEmpty()?30:22);
        sourceView.setTextColor(source.isEmpty()?0xffA0ABA4:INK);
        targetView.setText(target);targetView.setTextSize(target.isEmpty()?28:23);
        targetView.setTextColor(target.isEmpty()?0xff91A28D:INK);
        sourceCount.setText(source.isEmpty()?"":source.length()+" 字");
        targetStatus.setText(busy?"正在翻译":!lastError.isEmpty()?lastError:target.isEmpty()?"等待输入":"已更新");
        sourceLanguage.setText(language(from));targetLanguage.setText(language(to));
        modeButton.setText(smart?"语言学门控":"逐次更新");decisionNote.setText(gateStatus);
        stats.setText("输入事件 "+trajectory.size()+" · 翻译 "+generated+" · 等待 "+held+" · 忙时合并 "+coalesced);
    }

    private final Runnable healthLoop=new Runnable(){public void run(){
        if(stopped)return;
        io.execute(()->{
            boolean ok=false,alive=false;
            try{JSONObject x=request("GET","/health",null);ok=x.optBoolean("ready");alive=x.optBoolean("alive");}catch(Exception ignored){}
            final boolean ready=ok,loading=alive;
            ui.post(()->{engineReady=ready;connection.setText(ready?"● 本机引擎已就绪":loading?"● 引擎正在加载":"○ 本机引擎未连接");
                connection.setTextColor(ready?0xff366E4C:MUTED);connectionNote.setText(ready?"MNN · 端侧翻译":loading?"首次加载需要一点时间":TranslationService.status);
                if(!recording)updateRecording();
                if(ready&&sharedText!=null){String text=sharedText;sharedText=null;receiveSharedText(text);}
                openPendingAudio();
                if(!stopped)ui.postDelayed(this,4000);});
        });
    }};

    private JSONObject request(String method,String path,JSONObject data)throws Exception{
        HttpURLConnection c=(HttpURLConnection)new URL("http://127.0.0.1:"+port+path).openConnection();
        c.setRequestMethod(method);c.setConnectTimeout(2500);c.setReadTimeout(95000);
        if(data!=null){c.setDoOutput(true);c.setRequestProperty("Content-Type","application/json");
            try(OutputStream out=c.getOutputStream()){out.write(data.toString().getBytes(StandardCharsets.UTF_8));}}
        int status=c.getResponseCode();InputStream input=status<400?c.getInputStream():c.getErrorStream();
        ByteArrayOutputStream bytes=new ByteArrayOutputStream();byte[] buffer=new byte[4096];int n;
        try(InputStream in=input){while((n=in.read(buffer))!=-1)bytes.write(buffer,0,n);}finally{c.disconnect();}
        JSONObject result=new JSONObject(bytes.toString("UTF-8"));
        if(status>=400)throw new IOException(result.optString("error","服务暂不可用"));return result;
    }

    private void translate(boolean last){
        if(source.trim().isEmpty())return;
        if(!engineReady){lastError="等待连接";updateText();toast("本机翻译引擎尚未连接");return;}
        if(pending!=null)coalesced++;
        pending=source;pendingFinal=last;pendingArrival=(int)(SystemClock.elapsedRealtime()-origin);if(busy)return;
        sendPending();
    }
    private void sendPending(){
        if(pending==null)return;
        final String value=pending,currentSession=session,a=from,b=to;final boolean last=pendingFinal,asr=sourceIsSpeech;pending=null;busy=true;lastError="";updateText();
        final int arrival=pendingArrival;submitted++;
        io.execute(()->{
            JSONObject answer=null;String error=null;
            try{JSONObject q=new JSONObject();q.put("source",value);q.put("session",currentSession);q.put("from",a);q.put("to",b);
                q.put("smart",smart);q.put("final",last);q.put("arrival_ms",arrival);q.put("asr",asr);answer=request("POST","/translate",q);
            }catch(Exception e){error=e.getMessage();}
            final JSONObject result=answer;final String failure=error;
            ui.post(()->{busy=false;if(session.equals(currentSession)){
                if(result!=null){target=result.optString("text");
                    if(result.optBoolean("generated")){generated++;workMs+=result.optLong("work_ms");}else held++;
                    gateStatus=reason(result.optString("reason"));
                    try{JSONObject event=new JSONObject(result.toString());event.put("source",value);event.put("arrival_ms",arrival);event.put("final",last);events.add(event);}catch(Exception ignored){}
                    if(last&&!target.isEmpty())history.add(value+"\n\n"+target);
                    if(last){if(replayInputDone&&pending==null)replaying=false;saveTrace();}}
                else {lastError="未能更新";toast("翻译未完成，请检查本机服务");}}
                updateText();if(pending!=null)sendPending();});
        });
    }

    private void edit(){
        EditText input=new EditText(this);input.setText(source);input.setTextSize(18);input.setTextColor(INK);input.setMinLines(3);input.setMaxLines(7);
        input.setHint("输入想翻译的话…");input.setGravity(Gravity.TOP);input.setPadding(dp(20),dp(18),dp(20),dp(18));
        LinearLayout wrap=new LinearLayout(this);wrap.setPadding(dp(12),dp(8),dp(12),0);wrap.addView(input,new LinearLayout.LayoutParams(-1,-2));
        AlertDialog dialog=new AlertDialog.Builder(this).setTitle("输入原文 · "+language(from)).setView(wrap)
            .setNegativeButton("取消",null).setPositiveButton("翻译",(d,w)->{sourceIsSpeech=false;source=input.getText().toString().trim();committedSource=source;updateText();translate(true);}).create();
        dialog.setOnShowListener(d->{input.requestFocus();dialog.getWindow().setSoftInputMode(WindowManager.LayoutParams.SOFT_INPUT_STATE_ALWAYS_VISIBLE);});dialog.show();
    }
    @Override protected void onNewIntent(Intent intent){super.onNewIntent(intent);setIntent(intent);
        if(Intent.ACTION_SEND.equals(intent.getAction())){
            String value=intent.getStringExtra(Intent.EXTRA_TEXT);
            if(value!=null){if(engineReady)receiveSharedText(value);else sharedText=value;}
        }
        if(Intent.ACTION_VIEW.equals(intent.getAction())&&"audio/wav".equals(intent.getType())){
            sharedAudio=intent.getData();openPendingAudio();
        }
    }
    private void receiveSharedText(String value){
        if(recording)stopRecording();session="ui-"+System.currentTimeMillis();origin=SystemClock.elapsedRealtime();
        sourceIsSpeech=false;source=value.trim();committedSource=source;target="";updateText();translate(true);
    }
    private void clear(){
        if(recording||speechDraining){toast("请先结束语音并等待处理完成");return;}replaying=false;
        session="ui-"+System.currentTimeMillis();origin=SystemClock.elapsedRealtime();
        source="";target="";committedSource="";pending=null;lastError="";updateText();toast("已开始一段新对话");
        trajectory.clear();events.clear();generated=held=submitted=coalesced=0;workMs=0;gateStatus="等待说话";updateText();
        new File(getExternalFilesDir(null),"last-session.json").delete();
    }
    private void chooseLanguages(){
        if(recording||speechDraining||busy||replaying){toast("请先结束当前处理");return;}
        String[] a={"ja","zh","ko","zh"},b={"zh","ja","zh","ko"};
        new AlertDialog.Builder(this).setTitle("翻译方向").setItems(new String[]{"日语 → 中文","中文 → 日语","韩语 → 中文","中文 → 韩语"},
            (d,which)->setLanguages(a[which],b[which])).setNegativeButton("取消",null).show();
    }
    private void setLanguages(String a,String b){
        if(recording||speechDraining||busy||replaying){toast("请先结束当前处理");return;}
        from=a;to=b;clear();getPreferences(0).edit().putString("source_lang",from).putString("target_lang",to).apply();
    }
    private void swapLanguages(){setLanguages(to,from);}
    private void copy(String value){if(value.isEmpty()){toast("还没有可复制的译文");return;}
        ((ClipboardManager)getSystemService(CLIPBOARD_SERVICE)).setPrimaryClip(ClipData.newPlainText("AggluInfer",value));toast("已复制译文");}
    private void showHistory(){String message=history.isEmpty()?"对话开始后，本次会话的译文会留在这里。\n记录仅保留在当前应用内存中。":String.join("\n\n────────\n\n",history);
        message+="\n\n本轮：提交 "+submitted+" 次，翻译 "+generated+" 次，门控等待 "+held+" 次，忙时合并 "+coalesced+" 次\n翻译服务累计 "+String.format(Locale.ROOT,"%.2f",workMs/1000.0)+" 秒";
        new AlertDialog.Builder(this).setTitle("本次会话").setMessage(message).setPositiveButton("完成",null)
            .setNeutralButton("导出记录",(d,w)->exportTrace()).setNegativeButton("对照重放",(d,w)->chooseReplay()).show();}
    private void settings(){
        LinearLayout form=new LinearLayout(this);form.setOrientation(LinearLayout.VERTICAL);form.setPadding(dp(24),dp(12),dp(24),dp(8));
        TextView details=text("本地翻译服务\n"+(engineReady?"已连接 · Index-Translate-2B":"未连接")+"\n\n语音输入："+(speechReady?"SenseVoice · 应用内离线识别":speechError)+"\n识别在 CPU 上运行，翻译使用 MNN。",14,INK,false);details.setLineSpacing(dp(6),1);form.addView(details);
        form.addView(smallAction("导入音频（16 kHz 单声道 WAV）",()->{
            Intent intent=new Intent(Intent.ACTION_OPEN_DOCUMENT).setType("audio/*").addCategory(Intent.CATEGORY_OPENABLE);startActivityForResult(intent,8);
        }));
        EditText field=new EditText(this);field.setInputType(2);field.setText(String.valueOf(port));field.setHint("本机服务端口");marginAdd(form,field,new LinearLayout.LayoutParams(-1,-2),0,18,0,0);
        Switch toggle=new Switch(this);toggle.setText("智能更新译文");toggle.setChecked(smart);marginAdd(form,toggle,new LinearLayout.LayoutParams(-1,dp(48)),0,8,0,0);
        new AlertDialog.Builder(this).setTitle("设置").setView(form).setNegativeButton("取消",null).setPositiveButton("保存",(d,w)->{
            try{int next=Integer.parseInt(field.getText().toString());if(next<1||next>65535)throw new NumberFormatException();port=next;if(smart!=toggle.isChecked())setMode(toggle.isChecked());getPreferences(0).edit().putInt("port",port).apply();}
            catch(NumberFormatException e){toast("请输入有效的端口");}}).show();
    }

    private void updateRecording(){
        primaryIcon.kind=recording?"stop":"mic";primaryIcon.invalidate();
        primaryText.setText(recording?"结束并译完":speechDraining?"正在译完…":speechReady?"开始说话":"语音未就绪");wave.active=recording;wave.invalidate();
    }
    private void record(){
        if(recording){stopRecording();return;}
        if(speechDraining||replaying){toast("请等待本次处理完成");return;}
        if(!speechReady){toast(speechError==null?"语音模型正在加载":speechError);return;}
        if(!engineReady){toast("翻译引擎尚未连接");return;}
        if(checkSelfPermission(Manifest.permission.RECORD_AUDIO)!=PackageManager.PERMISSION_GRANTED){requestPermissions(new String[]{Manifest.permission.RECORD_AUDIO},7);return;}
        beginSpeech();speech.start();
    }
    private void beginSpeech(){
        recording=true;sourceIsSpeech=true;committedSource=source;utteranceBase=source;lastSegment=-1;lastError="";
        gateStatus="正在聆听 · 原文逐步更新";updateRecording();updateText();
    }
    private void applyRecognition(int segment,String text,boolean complete,long audioMs,long asrMs){
        if(stopped)return;
        if(segment!=lastSegment){utteranceBase=committedSource;lastSegment=segment;}
        String value=utteranceBase+(utteranceBase.isEmpty()||text.isEmpty()?"":"\n")+text;
        boolean changed=!value.equals(source);source=value;if(complete)committedSource=source;
        if(changed){recordUpdate(false,audioMs,asrMs);updateText();translate(false);}
    }
    private void stopRecording(){recording=false;speechDraining=true;speech.stop();updateRecording();}
    private void openPendingAudio(){
        if(sharedAudio==null||!speechReady||!engineReady)return;
        if(recording||speechDraining||busy){toast("请先结束当前处理");sharedAudio=null;return;}
        try{InputStream input=getContentResolver().openInputStream(sharedAudio);sharedAudio=null;beginSpeech();speech.startWave(input);}
        catch(IOException e){sharedAudio=null;toast("无法读取音频");}
    }
    private String reason(String value){
        switch(value){
            case "ko_backchannel":return "韩语附和语 · 等后续内容一起翻译";
            case "ko_open_clause":return "韩语连接词尾 · 等待后半句";
            case "ko_pending_predicate":return "韩语格助词 · 等待谓语";
            case "ko_sentence_end":return "韩语句末词尾 · 更新译文";
            case "ko_revision_cue":return "韩语否定或转折 · 更新译文";
            case "ko_number":return "新增数字 · 更新译文";
            case "ko_source_revision":return "识别改写前文 · 更新译文";
            case "ling_backchannel":return "附和语 · 等后续内容一起翻译";
            case "ling_open_clause":return "结构未闭合 · 等待后半句";
            case "ling_revision_cue":return "否定或转折 · 更新译文";
            case "ling_number":return "新增数字 · 更新译文";
            case "source_revision":case "ling_source_revision":return "识别改写前文 · 更新译文";
            case "maximum_wait":return "达到等待上限 · 更新译文";
            case "final":return "输入结束 · 完成翻译";
            case "first":return "首次输入 · 更新译文";
            case "language_bypass":return "此方向未启用语言规则 · 直接更新";
            default:return "内容更新 · 翻译译文";
        }
    }
    private void chooseMode(){
        if(recording||speechDraining||busy||replaying){toast("请先结束本次处理再切换模式");return;}
        new AlertDialog.Builder(this).setTitle("译文更新方式").setSingleChoiceItems(new String[]{"逐次更新","语言学门控"},smart?1:0,
            (d,which)->{setMode(which==1);d.dismiss();}).setNegativeButton("取消",null).show();
    }
    private void setMode(boolean enabled){
        if(recording||speechDraining||busy||replaying){toast("处理期间不能切换模式");return;}
        smart=enabled;session="ui-"+System.currentTimeMillis();gateStatus="已切换 · 下一次输入重新建立状态";updateText();
    }
    private void recordUpdate(boolean last,long audioMs,long asrMs){
        try{trajectory.add(new JSONObject().put("source",source).put("arrival_ms",SystemClock.elapsedRealtime()-origin)
            .put("final",last).put("audio_snapshot_ms",audioMs).put("asr_ms",asrMs));}catch(Exception ignored){}
    }
    private JSONObject trace(){
        JSONObject result=new JSONObject();
        try{result.put("schema",1).put("source_lang",from).put("target_lang",to).put("smart",smart)
            .put("updates",new JSONArray(trajectory)).put("translation_events",new JSONArray(events))
            .put("submitted",submitted).put("generated",generated).put("held",held).put("busy_coalesced",coalesced).put("translation_work_ms",workMs);
        }catch(Exception ignored){}return result;
    }
    private void saveTrace(){
        final String data=trace().toString();
        io.execute(()->{try(FileOutputStream out=new FileOutputStream(new File(getExternalFilesDir(null),"last-session.json"))){out.write(data.getBytes(StandardCharsets.UTF_8));}catch(IOException ignored){}});
    }
    private void exportTrace(){
        Intent intent=new Intent(Intent.ACTION_CREATE_DOCUMENT).setType("application/json").addCategory(Intent.CATEGORY_OPENABLE)
            .putExtra(Intent.EXTRA_TITLE,"AggluInfer-session.json");startActivityForResult(intent,9);
    }
    private void chooseReplay(){
        if(recording||speechDraining||busy||replaying){toast("请先结束当前处理");return;}
        if(trajectory.isEmpty()){
            try(FileInputStream in=new FileInputStream(new File(getExternalFilesDir(null),"last-session.json"))){
                ByteArrayOutputStream bytes=new ByteArrayOutputStream();byte[] buffer=new byte[4096];int n;
                while((n=in.read(buffer))!=-1)bytes.write(buffer,0,n);
                JSONObject saved=new JSONObject(bytes.toString("UTF-8"));
                JSONArray rows=saved.getJSONArray("updates");for(int i=0;i<rows.length();i++)trajectory.add(rows.getJSONObject(i));
                from=saved.getString("source_lang");to=saved.getString("target_lang");
            }catch(Exception ignored){}
        }
        if(trajectory.isEmpty()){toast("还没有语音识别更新可重放");return;}
        new AlertDialog.Builder(this).setTitle("重放同一份原文更新").setMessage("按原来的时间间隔提交识别文字，译文重新生成。不会再次运行语音识别。")
            .setPositiveButton("语言学门控",(d,w)->replay(true)).setNegativeButton("逐次更新",(d,w)->replay(false)).setNeutralButton("取消",null).show();
    }
    private void replay(boolean enabled){
        final ArrayList<JSONObject> input=new ArrayList<>(trajectory);
        smart=enabled;replaying=true;replayInputDone=false;sourceIsSpeech=true;source="";target="";committedSource="";pending=null;
        session="replay-"+System.currentTimeMillis();origin=SystemClock.elapsedRealtime();
        generated=held=submitted=coalesced=0;workMs=0;events.clear();gateStatus="正在重放原文更新";updateText();
        final long first=input.get(0).optLong("arrival_ms");
        for(int i=0;i<input.size();i++){
            final JSONObject row=input.get(i);final boolean last=i==input.size()-1;
            ui.postDelayed(()->{if(!replaying||stopped)return;source=row.optString("source");committedSource=source;if(last)replayInputDone=true;updateText();translate(last||row.optBoolean("final"));},
                row.optLong("arrival_ms")-first);
        }
    }
    @Override protected void onActivityResult(int request,int result,Intent data){
        super.onActivityResult(request,result,data);if(result!=RESULT_OK||data==null)return;
        if(request==8){sharedAudio=data.getData();openPendingAudio();}
        if(request==9){
            try(OutputStream out=getContentResolver().openOutputStream(data.getData())){out.write(trace().toString(2).getBytes(StandardCharsets.UTF_8));toast("已导出，包含本次原文和译文");}
            catch(Exception e){toast("导出失败");}
        }
    }
    @Override public void onRequestPermissionsResult(int request,String[] permissions,int[] results){super.onRequestPermissionsResult(request,permissions,results);
        if(request==7&&results.length>0&&results[0]==PackageManager.PERMISSION_GRANTED)record();}
    private void speak(){
        if(target.isEmpty())return;if(!ttsReady){toast("朗读引擎尚未就绪");return;}
        Locale locale=to.equals("ja")?Locale.JAPANESE:to.equals("ko")?Locale.KOREAN:Locale.SIMPLIFIED_CHINESE;
        if(tts.isLanguageAvailable(locale)<TextToSpeech.LANG_AVAILABLE){toast("设备尚未安装该语种的朗读语音");return;}
        android.speech.tts.Voice voice=null;
        if(tts.getVoices()!=null)for(android.speech.tts.Voice v:tts.getVoices())if(!v.isNetworkConnectionRequired()&&v.getLocale().getLanguage().equals(locale.getLanguage())){voice=v;break;}
        if(voice==null){toast("设备尚未安装该语种的离线朗读语音");return;}
        tts.setVoice(voice);tts.speak(target,TextToSpeech.QUEUE_FLUSH,null,"translation");
    }
    private void toast(String message){Toast.makeText(this,message,Toast.LENGTH_SHORT).show();}
    @Override protected void onSaveInstanceState(Bundle out){super.onSaveInstanceState(out);out.putString("source",source);out.putString("target",target);out.putString("from",from);out.putString("to",to);out.putString("session",session);out.putLong("origin",origin);}
    @Override protected void onStop(){if(recording)stopRecording();super.onStop();}
    @Override protected void onResume(){super.onResume();
        if(port==8768&&new File(getApplicationInfo().nativeLibraryDir,"libaggluinfer_worker.so").isFile())startService(new Intent(this,TranslationService.class));}
    @Override protected void onDestroy(){stopped=true;ui.removeCallbacksAndMessages(null);if(speech!=null)speech.close();if(tts!=null)tts.shutdown();io.shutdownNow();super.onDestroy();}

    private class Wave extends View {
        boolean active;float level;Paint p=new Paint(3);Wave(){super(MainActivity.this);}
        protected void onDraw(Canvas c){p.setColor(active?0xff628F5C:0xffCAD5C3);p.setStrokeWidth(dp(2));p.setStrokeCap(Paint.Cap.ROUND);
            for(int i=0;i<15;i++){float x=(i+0.5f)*getWidth()/15f;float h=dp(2)+(float)Math.abs(Math.sin(i*1.31))*dp(active?3+level*13:5);c.drawLine(x,getHeight()/2f-h/2,x,getHeight()/2f+h/2,p);}}
    }
    private class Icon extends View {
        String kind;int color;Paint p=new Paint(3);Icon(String k,int c){super(MainActivity.this);kind=k;color=c;}
        protected void onDraw(Canvas original){super.onDraw(original);Canvas c=original;float w=getWidth()-getPaddingLeft()-getPaddingRight(),h=getHeight()-getPaddingTop()-getPaddingBottom();
            c.save();c.translate(getPaddingLeft(),getPaddingTop());c.scale(w/24f,h/24f);p.setColor(color);p.setStrokeWidth(1.65f);p.setStyle(Paint.Style.STROKE);p.setStrokeJoin(Paint.Join.ROUND);p.setStrokeCap(Paint.Cap.ROUND);
            Path path=new Path();
            switch(kind){
                case "logo":p.setStyle(Paint.Style.FILL);c.drawRoundRect(0,0,24,24,7,7,p);p.setColor(LIME);path.moveTo(5,18);path.lineTo(10,5);path.lineTo(13,5);path.lineTo(18,18);path.lineTo(14.7f,18);path.lineTo(11.5f,9);path.lineTo(8.3f,18);path.close();c.drawPath(path,p);break;
                case "chat":path.moveTo(6,18);path.lineTo(3,21);path.lineTo(3,6);path.quadTo(3,3,6,3);path.lineTo(18,3);path.quadTo(21,3,21,6);path.lineTo(21,15);path.quadTo(21,18,18,18);path.close();c.drawPath(path,p);c.drawLine(8,9,16,9,p);c.drawLine(8,13,13,13,p);break;
                case "history":c.drawCircle(12,12,8,p);c.drawLine(12,7,12,12,p);c.drawLine(12,12,16,14,p);break;
                case "settings":c.drawCircle(12,12,4,p);c.drawCircle(12,12,8,p);for(int i=0;i<8;i++){double a=i*Math.PI/4;c.drawLine(12+(float)Math.cos(a)*8,12+(float)Math.sin(a)*8,12+(float)Math.cos(a)*10,12+(float)Math.sin(a)*10,p);}break;
                case "swap":c.drawLine(4,8,20,8,p);c.drawLine(16,4,20,8,p);c.drawLine(16,12,20,8,p);c.drawLine(20,16,4,16,p);c.drawLine(8,12,4,16,p);c.drawLine(8,20,4,16,p);break;
                case "mic":c.drawRoundRect(8,2,16,15,4,4,p);c.drawArc(5,6,19,19,0,180,false,p);c.drawLine(12,19,12,22,p);c.drawLine(8,22,16,22,p);break;
                case "stop":p.setStyle(Paint.Style.FILL);c.drawRoundRect(5,5,19,19,3,3,p);break;
                case "keyboard":c.drawRoundRect(2,5,22,19,3,3,p);for(int row=0;row<2;row++)for(int i=0;i<5;i++)c.drawPoint(6+i*3,9+row*3,p);c.drawLine(8,16,16,16,p);break;
                case "clear":c.drawArc(4,4,20,20,-45,285,false,p);c.drawLine(18,2,18,7,p);c.drawLine(18,7,13,7,p);break;
                case "lock":c.drawRoundRect(5,10,19,22,3,3,p);c.drawArc(8,2,16,15,180,180,false,p);c.drawPoint(12,16,p);break;
                case "spark":path.moveTo(12,2);path.lineTo(15,9);path.lineTo(22,12);path.lineTo(15,15);path.lineTo(12,22);path.lineTo(9,15);path.lineTo(2,12);path.lineTo(9,9);path.close();c.drawPath(path,p);break;
            }c.restore();
        }
    }
}
