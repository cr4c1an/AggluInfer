# AggluInfer Android

原生 Java/Android View 界面。应用自己录音，在 CPU 上运行 SenseVoiceSmall INT8 和 Silero 人声检测，再把增量原文交给父版 MNN/Hexagon 翻译执行器。支持双栏字幕、方向切换、文字/系统分享输入、复制、设备离线朗读、门控状态、调用统计和原文轨迹重放。

## 与父版的关系

最初界面提交 `d97c6d0` 的直接父版为 `c07ea5b`（Snapshot tablet-validated AggluInfer runtime）。最初界面不改原语言规则或推理内核；后续韩语接入新增 `include/KoreanBoundaryGate.hpp`，修改门控分派，并重新编译 worker。`native/translation_worker.cpp`、`runtime/` 和 MNN 源快照仍未改动。

```text
AudioRecord → Silero VAD → 当前片段每约一秒重识别（SenseVoice，CPU 两线程）
                               ↓
                      增长/修订的累计原文 → 界面
                               ↓ 仅本机 HTTP
                     aggluinfer_bridge
                               ↓ JSONL / natural 模式
               父版 aggluinfer_translate：重译门控 → MNN → Hexagon
                               ↓
                              译文
```

SenseVoice 是离线模型；增量行为由周期性识别当前短音频片段实现，不是原生流式模型。当前片段最长 12 秒；已结束片段只累积文字。人声检测不等待整句话结束才提供文字，只挡静音并在停顿后收尾。音频导入与麦克风共用分段和识别代码。

## 构建

准备 JDK、Android SDK Platform 35 / Build Tools 35.0.0、Android NDK。下载放在忽略的 local/ 中：

```bash
python tools/prepare_android_speech.py
python tools/build_android_speech.py --ndk "$ANDROID_NDK_HOME" --sherpa local/speech/runtime
python tools/build_android_bridge.py --ndk "$ANDROID_NDK_HOME"
python tools/build_android_app.py --android-sdk "$ANDROID_SDK_ROOT" \
  --translation-runtime "$VALIDATED_RUNTIME"
```

`VALIDATED_RUNTIME` 包含已经验证的 `aggluinfer_translate`、`libMNN.so`、`libMNN_htpops.so`、`dsp/libMNN_htpops_skelV79.so`。桥接和 worker 作为可执行 ELF，以 lib*.so 名称放入 APK 的原生库目录，安装后由应用自己的 Service 启动。没有重新编译或更换这些推理库。

可不传 `--translation-runtime`，仅构建界面/语音包并连接既有本机翻译服务。输出为 `build/android-app/AggluInfer.apk`，开发签名与二进制不提交。Gradle 也读取构建目录中的原生库与配置资产。

准备脚本保留 sherpa-onnx、ONNX Runtime 的许可和第三方声明。网络无法读取 ONNX Runtime 原仓库时，可加 `--onnx-notices`，指向官方 ONNX Runtime 软件包中含 LICENSE 和 ThirdPartyNotices.txt 的目录。

## 首次准备模型

```bash
adb -s "$DEVICE_SERIAL" install -r build/android-app/AggluInfer.apk
python tools/deploy_android_speech.py --serial "$DEVICE_SERIAL" --models local/speech/models
```

应用第一次打开时会自行创建专属存储的 asr/ 和 translation/ 目录。不要用 shell 先创建这些目录，否则目录归属可能导致应用无法读取模型。翻译模型放入 translation/：`llm.mnn`、`llm.mnn.weight`、`llm_config.json`、`tokenizer.mtok`。可在设备内部从已有模型复制，不需要从电脑重传；复制后确保文件可读，不开放其他用户的写权限。

全部模型准备好后，重新打开应用会自行启动翻译，不再需要电脑常驻或 ADB 启动服务。模型本身仍不在 APK 里；这不是安装一个小 APK 就自动获得全部模型的发行包。

翻译桥接仅绑定 127.0.0.1:8768。应用声明访问设备公开的 libcdsprpc.so，原生进程按“应用库 → system/lib64 → vendor/lib64”查找库；调换系统与厂商目录的顺序会导致 Binder 依赖冲突。启动前检查 DSP 传输库，避免此次缺库问题静默退回 CPU。健康接口的后端名称描述配置；实际 V79 初始化另通过运行日志确认。

## 使用和对照

点击语言栏可选择日→中、中→日、韩→中、中→韩，中间箭头反转方向，应用记住上次选择。点击“开始说话”，原文约每秒更新；点击“结束并译完”会处理剩余音频，强制最终翻译。日语和韩语源文分别启用各自规则，中文源文绕过规则。韩语复用现有 SenseVoice 识别模型与翻译权重，无额外模型下载。韩语接入与简单测量见 [韩语说明](../docs/korean.md)。

语言模式显示实际决策原因。日语识别文本在门控比较时去掉空格和句末标点；韩语只去标点、合并多余空白，保留词组间空格。翻译 prompt 始终保留原文，词语修订仍触发更新。长音符和引号保留。

翻译忙时只保留最新待处理原文。该行为在两种模式中相同，界面单列“忙时合并”，不归为语言学收益。“输入事件”包含识别文字变化和最终结束通知。

长原文的输出预算随 UTF-8 字节数增长，范围 256–2048 token；记录中保留预算与停止原因。达到上限并不代表译文完整，模型重复生成也可能耗尽预算。120 秒韩语长样本的单轮结果和异常见 [韩语说明](../docs/korean.md#120-秒长样本)。

“记录 → 对照重放”将同一份识别文字按原到达间隔分别交给逐次更新或语言学门控。只重放已知原文，不重放译文 token，模型正常生成译文。导入音频支持 16 kHz、单声道、16-bit PCM WAV。

## 已做的实机验证

2026-12-03，V79 平板。实际日志确认加载了 DSP skeleton，hvxArch=79，运行进程属于应用账号。

用 sherpa-onnx 官方模型目录中的约 7.2 秒日语测试音频进行一次增量识别，共产生七次文字变化及一次结束通知。识别快照耗时 56–141 ms。再将这份相同原文轨迹在两种模式下各运行一轮：

| 模式 | 提交给 worker | 实际翻译 | 门控等待 | 忙时合并 | 累计翻译工作 |
|---|---:|---:|---:|---:|---:|
| 逐次更新 | 7 | 7 | 0 | 1 | 5.996 s |
| 语言学门控 | 7 | 6 | 1 | 1 | 4.888 s |

门控在“弁当制で”这个未闭合结构处等待；两种模式最终译文相同。本例累计翻译工作减少约 18.5%，约 1.23×，只作为短音频功能对照，不代表普遍加速比，也不包括人说话/等待输入的时间。完整轨迹和原始音频不随仓库提交。

另外通过同一路径输入五秒静音，零识别文字更新、零翻译调用。用户随后通过实际麦克风操作，确认原文和译文正常出现。尚未进行噪声、长对话或多语种的完整验收。

![实际增量识别与语言学门控界面](../docs/assets/android-ui.png)

## 隐私和许可

不上传音频、原文或译文。麦克风原始音频不落盘；最近一次会话的原文、译文、决策和耗时保存在应用专属目录 last-session.json，供本机重放。清空对话会删除，用户可主动导出。后台时停止录音。

SenseVoiceSmall、Silero 和第三方库遵循各自许可，模型不随源码分发。SenseVoice 转换仓库的 LICENSE 指向 FunASR 许可说明，不将模型重新标为 Apache-2.0。具体来源见应用资产 speech-notices.txt 和顶层 NOTICE。设备 RPC/DSP 库不随公开源码分发。
