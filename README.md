# AggluInfer

**面向增量翻译的端侧执行优化与语言感知更新调度。**

本仓库发布一个基于 MNN 和 Hexagon V79 的研究原型：输入文本不断增长时，复用输入前缀，根据源语言结构决定是否重译，并利用已有译文进行多行草稿验证。附带设备端选词、紧凑分组参数、输出候选词表的处理代码，以及兼容的精简 MNN 源码快照。

语言规则支持日语和韩语源文，分别使用独立规则；历史性能表对应日→中，韩→中新增实现与简单实机检查单独记录。其他语种默认绕过规则。项目没有证明一套规则跨黏着语泛化，也不把 MNN 本身或前缀缓存概念作为原创贡献。

## 安卓界面

已提供原生安卓应用：应用内录音、SenseVoice 离线增量识别、原文/译文双栏、语言学门控状态与调用统计、同一识别轨迹的双模式对照、文字/分享输入、复制和离线朗读。模型准备好后，包含运行库的安装包可自行启动 MNN/Hexagon 翻译服务。音频和文字均在平板上处理，不依赖系统语音识别或电脑推理。模型不打入 APK。

[构建与使用 Android 应用](android/README.md)

![真实平板运行界面](docs/assets/android-ui.png)

## 先在电脑上试用

门控示例无需模型、Android 设备或 Qualcomm SDK：

```bash
cmake -S . -B build -DCMAKE_EXE_LINKER_FLAGS=-Wl,--build-id=none
cmake --build build --parallel 2
ctest --test-dir build --output-on-failure
./build/aggluinfer_gate configs/policies.json < examples/source_updates.jsonl
python -m unittest discover -s tests -p test_tools.py
python tools/check_release.py
```

`aggluinfer_gate` 只模拟更新决策，不执行翻译。四条人工示例依次触发：首次翻译、等待附和词、等待未闭合结构、最终更新。

## 包含哪些实现

| 部分 | 作用 | 入口 |
|---|---|---|
| 语言感知更新 | 少做部分中间重译，最终内容继续累积处理 | `include/JapaneseBoundaryGate.hpp`、`include/KoreanBoundaryGate.hpp` |
| 输入前缀复用 | 保存/恢复 KV 和线性注意力循环状态 | `native/translation_worker.cpp`、`runtime/` |
| 旧译文验证 | 从已知译文查找草稿，目标模型最多八行验证，拒绝后恢复状态 | `native/translation_worker.cpp` |
| DSP 选词与候选表 | 返回 token 编号，减少完整分数回传和输出层计算 | `tools/prepare_output_head.py` |
| 紧凑参数 | 保留 W4 码流，重新编码分组 scale/offset，配套读取实现 | `tools/prepare_compact.py`、`runtime/overlay/` |
| 源码依赖 | 精简 MNN CPU/Hexagon 快照及原许可证 | `third_party/mnn/` |

**没有开启或发布自训 MTP 头。** 当前草稿来自已知历史译文。紧凑参数会对分组系数引入舍入，不能称为无损压缩；小词表会改变输出候选范围。

## 在 Android 上运行翻译

需要自行准备兼容模型、Android NDK，以及通过许可获得的 Hexagon SDK。模型权重、tokenizer 资产、SDK、RPC/DSP 二进制和原始实验语料均不随仓库分发。

```bash
python tools/build_android.py --ndk "$ANDROID_NDK_HOME"
bash tools/build_dsp.sh "$HEXAGON_SDK_ENV" v79
```

完整步骤见 [构建与运行](docs/build.md)。模型与输出层处理见 [模型资产](docs/models.md)。源码包含特定 2B 导出布局的常量，不是任意模型的通用 NPU 后端。

## 历史性能结果

下表是在同一 V79 平板、同一 2B W4 模型、第三分钟增长源文轨迹上的五档单轮记录。使用前两分钟原文和已知译文作背景。除语言门控预期少做更新外，对应更新的输入及规定输出序列固定；这是**性能回放，不是自由生成的质量评测**。

| 累计配置 | 总引擎工作/s | 本步倍率 | 累计倍率 |
|---|---:|---:|---:|
| W4 逐 token AR | 353.34 | 1.000× | 1.000× |
| ＋紧凑读取与组参数调度 | 301.51 | 1.172× | 1.172× |
| ＋输入前缀复用 | 256.98 | 1.173× | 1.375× |
| ＋语言感知少重译 | 201.21 | 1.277× | 1.756× |
| ＋DSP 选词、小词表、旧译文验证 | 72.03 | 2.793× | 4.905× |

语言规则自动将 24 次更新减少到 19 次，该步节省约 21.7%。最后一步是三项组合，不能单独归因给选词或小词表。全部档位共用正确性修复后的运行库，基线不是零修改的 MNN master。

测量包含查找、验证、回滚和状态恢复，不含模型加载和等待输入到达。最后小词表未覆盖实际保留更新参考中的 200 次 token 编号；正常生成曾出现背景混入和遗漏，组合版质量尚未通过验收。这里没有宣称通用端到端、同质量或相对 GPU 的 4.905×。详见 [协议与限制](docs/benchmark.md) 和 [数值快照](results/reference-results.json)。

发布版本做了接口整理和脱敏，不是历史实验二进制。现已重新构建 Android host 库与执行器，并在 V79 上完成短句、增量功能和报告最终档负载检查；后者工作量逐项对齐，单轮总工作为 72.33 秒。RPC/DSP 库复用已有版本，未重新构建 DSP；没有重测整张性能表或通过完整质量验收。验证范围见 [验证记录](docs/validation.md)。

## 阅读顺序

1. [执行机制](docs/architecture.md)：一次源文更新如何流经门控、prefill、decode 和回滚。
2. [运行库集成](runtime/README.md)：两个上游修复、导出接口、精简源码的范围。
3. [构建](docs/build.md) 与 [输入协议](docs/api.md)。
4. [测量条件](docs/benchmark.md)、[发布改动](docs/release-changes.md)、[隐私处理](docs/privacy.md)。

## 许可证与来源

项目代码采用 [Apache-2.0](LICENSE)。MNN 派生实现保留原有声明；nlohmann/json 和 MNN 内第三方组件遵循各自许可证，见 [NOTICE](NOTICE)。模型、SDK、语料许可需使用者另行取得。本仓库不是 MNN 或 Qualcomm 官方发行版本。
