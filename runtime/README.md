# MNN/Hexagon 集成源码

`overlay/` 是集成修改与所需接口头文件，路径相对于 MNN 根目录。`overlay-manifest.json` 列出文件。`third_party/mnn/` 已经合入这些文件，并保留其余兼容 CPU/Hexagon 基础源码，解决历史开发版本没有唯一上游 commit 的问题。

此快照属于 MNN 3.6.2 版本族，带有本项目实现和原工作源码中的修改；不是一个未经修改的官方 release。无关设备后端、应用、模型、构建产物与 SDK 已排除。具体基础文件数见 `source-snapshot.json`。

## 修改的组成

- `HexagonLinearAttention`：块内循环状态保存/恢复、独立源前缀快照和存活后端分配。
- `HexagonAttention`、DSP attention：容量与对齐修复，短验证分数路径和因果执行支持。
- `ConvolutionCommon`、Hexagon 卷积/融合投影及 DSP matmul：compact group 参数读取/分派。
- `diskembedding` 等：与紧凑布局对应的 tied embedding 读取。
- KV metadata、DSP command 定义和接口头：保持 host/DSP 两侧结构一致。
- host runtime：保留用于定位开销的 profiling 支持；部分基础文件只是兼容依赖，不代表本项目原创。

接口为 `AggluInferSourceState` 和 `AggluInferRestorePrefix`。这些名称是发布整理时从实验性导出符号统一而来，因此执行器必须链接本仓库配套构建的库，不能直接使用旧归档二进制。

## 两项上游修复

- [MNN #5100](https://github.com/alibaba/MNN/pull/5100)：分组注意力打分和输出共用工作区容量不足，按较大空间预留，避免覆盖。
- [MNN #5119](https://github.com/alibaba/MNN/pull/5119)：HMX 工作区基址需满足 2 KiB 对齐，防止 V79 地址错位/NaN。

链接用于说明公开改动来源；这里不宣称两个 PR 当前均已合并，也没有为它们虚构独立性能倍率。历史主表的全部档位共享相应修复。

## 发布环境变量

| 变量 | 用途 |
|---|---|
| `AGGLU_PREFIX_CHECKPOINT=1` | 块内循环状态恢复 |
| `AGGLU_BINARY_PREFILL=1` | 按二进制块长度处理 prefill |
| `AGGLU_CACHE_PAGE=256` | 输入快照页长度开关 |
| `AGGLU_HALF_SCORE=1` | 标记短块分数存储路径 |
| `AGGLU_VERIFY_ROWS=1..8` | 单行 AR 或最多八行旧译文验证 |
| `AGGLU_TARGET_VOCAB` | 局部到全局候选编号表文件 |
| `AGGLU_COMPACT_WEIGHT` | 兼容紧凑模型权重路径 |
| `AGGLU_WORKSPACE_LIMIT` | 保留的 attention 工作区策略开关 |

runner 设置默认项。MNN 原有 `MNN_EXPERIMENT_*` 精度开关保留，具体设置见 runner；位宽不是所有算子都相同的全量化承诺。

## 外部依赖

Hexagon SDK 及 HAP/HVX/HMX 编译头和运行库由使用者安装。源码中的 `#include <HAP_...>` 是依赖声明，不代表这些 SDK 文件被分发。某些可选内核需要额外工具链支持；本次未重新验收完整 DSP 链接。
