# JSONL 输入与输出

每个进程只处理一个顺序会话。更换会话须发送 `reset_draft=true`；交错多个会话没有实现独立的模型状态池。

门控所需字段：

| 字段 | 含义 |
|---|---|
| `id` | 更新编号 |
| `stream_id` | 会话编号 |
| `mode` | `always` 或 `linguistic` |
| `source_lang` | `ja` 选择日语规则，`ko` 选择韩语规则；其他值绕过语言规则 |
| `arrival_ms` | 单调递增的源事件时间，重置时可重新开始 |
| `source` | 当前完整增长源文，不能只发送新增几个字 |
| `reset_draft` | 新会话第一条设为 true |
| `is_final` | 最后一次更新设为 true，强制译完 |

翻译执行器额外字段：

| 字段 | 含义 |
|---|---|
| `prompt` | 已按该模型 chat template 格式化的完整输入文本 |
| `system` | 为审计保留的指令及已知背景 |
| `history_translation` | 可选，已完成的背景译文；不能是待译部分的预知答案 |
| `steps` | 最大生成 token 数，默认 64 |
| `use_prefix_cache` | 是否复用源前缀 |
| `cache_prefix_tokens` | 相同完整 prompt 的前缀长度，执行器按页取整 |
| `expected_input_ids` | 可选，审计输入分词是否与准备阶段一致 |
| `fixed_decode_ids` | 仅 `replay` 模式，规定性能回放序列 |

`tools/prepare_requests.py` 通过本地 tokenizer 准备 `prompt`、输入编号和共同前缀。需要自行安装 `requirements-models.txt`。它不会在线下载权重，不调用远程翻译服务。

```bash
python tools/prepare_requests.py --tokenizer models/tokenizer \
  --input examples/source_updates.jsonl --output outputs/requests.jsonl \
  --prefix-cache
```

`native/translation_worker.cpp` 的 CLI 为：

```text
aggluinfer_translate CONFIG POLICIES natural|replay
```

首次输出 `@@READY@@`；每条请求输出 `@@EVENT@@` 加 JSON。事件包含是否翻译、决策原因、总引擎耗时，以及实际执行时的输入/输出量、P/D、缓存命中、验证、接受和回滚记录。

`natural` 按贪心预测生成，遇 EOS 或预算结束；`replay` 按预定序列推进，只用于性能控制，不能据其译文判断质量。
