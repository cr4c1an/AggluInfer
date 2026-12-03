# 构建与运行

## CPU 门控

C++17、CMake 3.16+、Python 3 即可，命令见根 README。无模型、无 SDK。Windows 多配置生成器的程序可能位于 `build/Release/`，CTest 会使用正确路径。

## Android host 库与执行器

仓库附带 `third_party/mnn`，是标记为 3.6.2 的兼容源快照及集成修改，不要求猜测一个与本地修改对应的上游 commit。精简版仅支持这里的 CPU/Hexagon 目标，未打包完整 MNN 工具链和所有后端。

准备 Android NDK r28 系列、CMake、Ninja，然后：

```bash
python tools/build_android.py --ndk "$ANDROID_NDK_HOME" --jobs 2
```

`--configure-only` 只生成 host 库的构建配置。脚本关闭无关后端、下载功能与 demo，开启 Hexagon、LLM、transformer fuse，共享库内包含 LLM；为保留的运行时声明开启 profiling 开关。

输出为 `build/android/mnn/libMNN.so` 和 `build/android/worker/aggluinfer_translate`。已使用 NDK r28b/Clang 19 从新构建目录交叉编译并链接这两个目标，并配合既有 RPC/DSP 运行库完成 V79 功能与报告最终档检查。DSP 源码未重建，完整翻译质量未验收，详见 validation.md。

## DSP 与 RPC

Hexagon SDK、工具链及运行环境由使用者按其许可自行取得，仓库不提供 SDK、头文件包、闭源静态库或已编译运行库。使用 SDK 安装生成的环境脚本：

```bash
bash tools/build_dsp.sh "$HEXAGON_SDK_ENV" v79
```

该步骤使用 SDK 提供的 `build_cmake`，host 侧 RPC stub 与 DSP skeleton 的输出目录取决于 SDK。通常可以从 `android_Release*`、`hexagon_Release*` 目录取得对应 `.so`。

需要 `libMNN_htpops.so` 和 V79 skeleton，必须与本仓库 host 侧协议保持一致。当前集成不是任意 V73/V75/V79 库的混用接口。SDK 在不同版本下的打包与签名要求由其工具链管理。

## 单轮运行

模型需要先按 docs/models.md 准备，并自行放到设备。设备连接和配对也由调用方完成。先查看命令：

```bash
python tools/run_android.py --serial "$DEVICE_SERIAL" \
  --binary build/android/worker/aggluinfer_translate \
  --model-dir /data/local/tmp/lingua-model \
  --requests outputs/requests.jsonl --output outputs/events.log --dry-run
```

删除 `--dry-run` 才会上传执行器、配置并运行一轮。运行库可提前放到 `--remote-dir`，也可显式传入 `--host-lib`、`--rpc-lib`、`--dsp-lib`；不隐式下载或传模型。默认单行 AR，使用 `--verify-rows 8` 启用历史草稿验证。自然生成是默认模式。

紧凑模型另传远端 `--compact-weight`；小词表另传本地 `--candidate-vocab`，并在 model config 将 `llm_model` 设为处理后的 `target-top1.mnn`。对应输出头权重须放到图中的 `externalPath`。

runner 不修改性能模式、亮屏、电池设置，不重试，不删除设备目录。运行超时会结束电脑端等待；如设备端进程仍存在，需用户按进程归属手动处理。stdout 可能包含自有语料，保存在忽略的 outputs 下。

## 外部 MNN 树

高级使用者可以先运行 `python tools/apply_overlay.py --mnn-source YOUR_MNN_COPY` 检查，再加 `--apply` 写入。请使用独立副本；它会覆盖 manifest 中的文件。其他上游版本的 CMake、schema 和 ABI 兼容性需要另行适配。默认构建不需要走这个步骤。
