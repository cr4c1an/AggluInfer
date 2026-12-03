# 模型资产与布局

仓库没有模型、tokenizer 或语音识别权重。请自行按模型的原始许可证取得模型，并导出 MNN packed-C4 W4 图、权重、`llm_config.json`、`tokenizer.mtok`。本项目不把模型许可改成 Apache-2.0。

原型针对 Index-Translate-2B 的特定 24 层结构：18 层线性注意力、6 层完整注意力，hidden=2048，词表=248320。基础 MNN 导出工具不在精简快照的构建范围内，需从相应模型/MNN 工具链取得。

## 紧凑 group 参数

```bash
python tools/prepare_compact.py --graph models/llm-c4.json \
  --weights models/llm.mnn.weight --llm-config models/llm_config.json \
  --mnn-convert "$MNN_CONVERT" --output outputs/compact
```

脚本复制 W4 权重码流，把 FP16 分组 offset/scale 编码为两字节系数对及每投影基值，重新排列 external offsets，并写入自定义 compact storage 标记。它有额外系数舍入，不是无损存储变换。它会输出最大系数误差。

当前 tied embedding reader 和 `CompactAlphaRows.hpp` 保留已验证导出布局的常量。脚本只接受 187 个投影、固定权重大小和已知 tied embedding 偏移的导出。其他模型或不同导出布局需要调整并验证，不能删掉检查后直接宣称通用支持。

处理后仍需把 tokenizer 和模型相关配置放在同一模型目录。脚本不生成 tokenizer。

## 候选词表与设备端选词

训练频率编号清单必须来自独立训练数据，而非待测答案。仓库不附带原训练语料和编号清单。

```bash
python tools/select_vocabulary.py --tokenizer models/tokenizer \
  --frequency-ids local/training-frequency-ids.json --output outputs/target-vocab.json
python tools/prepare_output_head.py --graph outputs/compact/llm.json \
  --weights outputs/compact/llm.mnn.weight --vocabulary outputs/target-vocab.json \
  --remote-dir /data/local/tmp/lingua-head --mnn-convert "$MNN_CONVERT" \
  --output outputs/head
```

输出 `target-shortlist.mnn`、`target-top1.mnn`、`target-head.weight`、局部到全局的 `target-vocab.json`。输出图继续引用完整主干权重，单独的 head 通过指定远端路径读取。输出头抽行不重新量化 W4 码流。

`prepare_output_head.py` 是特定 MNN schema 的工具，依赖固定 FlatBuffer 字段编号；不声称兼容任意新版本转换器。候选词表大小由输入训练频率表和 tokenizer 字符覆盖决定，不保证总是 19872。该数字仅属于历史实验。

以上脚本是从原处理程序整理而来；本次没有重新转换大模型或检查完整翻译质量。
