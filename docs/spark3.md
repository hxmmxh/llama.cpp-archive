# Spark X3

`spark3` GGUF 支持 Spark X3 的因子化 Q 投影、逐头注意力门控、GELU FFN、SWA 和 CED。CED 消费层直接读取生产层缓存。当前 9B 和 4B checkpoint 的 40 层配置各分配 35 层 KV 缓存。4B 的视觉编码器通过独立 mmproj 加载，并使用模型各自的全注意力和滑窗 mRoPE 参数。

## 转换和生成

在 llama.cpp 仓库根目录执行。将 `HF` 指向原始 Spark3 Hugging Face checkpoint，并按 [构建说明](build.md) 构建 `llama-cli`、`llama-completion` 和 `llama-quantize`。

```sh
HF=/path/to/second_hf
python convert_hf_to_gguf.py "$HF" --outtype bf16 --use-temp-file --outfile spark3-bf16.gguf
build/bin/llama-completion -m spark3-bf16.gguf -c 4096 -no-cnv -n 64 -p '中国的首都是'

# 图文 checkpoint 需要另转视觉权重
python convert_hf_to_gguf.py "$HF" --mmproj --outtype f16 --outfile mmproj-spark3-f16.gguf
build/bin/llama-cli -m spark3-bf16.gguf --mmproj mmproj-spark3-f16.gguf \
    -c 4096 --image /path/to/image.png -p '请描述这张图。'

# 使用常规 GGUF 量化工具压缩文本权重
build/bin/llama-quantize spark3-bf16.gguf spark3-Q4_K_M.gguf Q4_K_M
```

`llama-server` 同样使用 `-m` 和 `--mmproj`，可通过 OpenAI 兼容聊天接口传入静态图片。图像处理使用 checkpoint 的像素范围和 RGB 归一化配置。随模型导出的聊天模板可以通过 `--chat-template-file` 替换。

## 4B 纯文本 CED 尾部 prefill

在空缓存上提交单序列的文本批次，且仅请求最后一个 token 的 logits 时，4B 可跳过尾部之外的部分计算。三种模式由 `LLAMA_SPARK3_CED_PREFILL` 选择。

| 模式 | 计算方式 |
| --- | --- |
| `full` | 所有层处理完整输入。 |
| `layerwise`（默认） | 每个后续 SWA 层保留各自的因果依赖，按 llama.cpp 的 ubatch 顺序执行。当前 15 个后续 SWA 层需要 `1 + 15 × (512 - 1) = 7666` 个 token 的依赖范围。 |
| `tail` | 按 Spark-MLX-LLM 的固定窗口规则重建后续 SWA，长块只保留末尾 512 个 token，最后一个短块可借用前一块尾部。适用于对比近似裁切的速度和输出。 |

索引为 19 的 CED 生产层在两种优化模式下都写入完整的 KV。分块沿用 `-ub`。将 `-b` 设为至少能容纳完整 prompt 的大小。固定窗口模式要求 `-ub` 至少为滑窗长度。原有环境变量值 `0` 和 `1` 分别对应 `full` 和 `layerwise`。

```sh
LLAMA_SPARK3_CED_PREFILL=layerwise build/bin/llama-completion \
    -m spark3-bf16.gguf -c 24576 -b 16384 -ub 2048 \
    -no-cnv -f /path/to/long-prompt.txt -n 32 --temp 0
```

服务端可使用 `-np 1 --ctx-checkpoints 0` 将长 prompt 作为一个逻辑批次处理，测试时设置请求的 `cache_prompt` 为 `false`。图文输入、已有前缀 KV、开启 `--swa-full` 或请求中间位置输出时走完整 prefill。

### Intel Arc 140T Vulkan 验证

在 Windows Core Ultra 7 255H 的 Intel Arc 140T 上测试。Vulkan 驱动版本为 `32.0.101.6313`。程序绑定 `Vulkan0`，卸载 41/41 层，使用相同的 `second_hf Q4_K_M` 权重、F16 KV、Flash Attention 和 `-ub 2048`。设置 `GGML_VK_DISABLE_COOPMAT=1` 和 `GGML_VK_DISABLE_COOPMAT2=1`，使用该机器验证过的 Vulkan 路径。

三种模式使用同一组双语 prompt token。计时从 `llama_decode` 开始，到 GPU 同步结束，包含优化路径内部的 KV 清理。每个长 prompt 预热后运行两次并取中位数。输出检查比较 prompt 后的首个贪心 token 及后续 16 个 token。

| Prompt tokens | `full` | `layerwise` | `tail` |
| ---: | ---: | ---: | ---: |
| 8192 | 37.11 s | 28.22 s（下降 24.0%） | 18.45 s（下降 50.3%） |
| 12289 | 71.63 s | 49.10 s（下降 31.5%） | 33.82 s（下降 52.8%） |

两个长 prompt 的三种模式均生成相同的前 17 个贪心 token。相对 `full`，`layerwise` 的最大 logits 相对 L2 误差为 0.6755%，`tail` 为 1.3571%。所有模式在恢复 KV 快照后均生成与恢复前相同的下一个贪心 token。

另用 4353-token prompt 验证固定窗口借用前一块的路径。最后一个 bulk 块有 256 个 token，`tail` 使用前一块的末尾 KV。单次 prefill 由 13.94 s 降为 8.16 s，17 个贪心 token 一致，KV 快照恢复检查通过。原始日志和 logits 位于 Ultra 7 的 `D:\x3c2711\safe`。

### Arc 140T token32 KV8

X3 4B 的全注意力层支持 Q8_0 K 和 token32 V8，滑窗层使用 F16 KV。全注意力的 16 个 query head 共用 1 个 KV head。CED 消费层复用生产层的 packed V 和当前批次的 F16 staging。启动日志中的 `token32 V8 enabled` 表示已启用 packed cache。

在 Windows PowerShell 中可用以下参数运行长 prompt。`--no-kv-v-token32` 让相同的 Q8_0 K/V 参数使用常规量化缓存。

```powershell
$env:GGML_VK_DISABLE_COOPMAT = '1'
$env:LLAMA_SPARK3_CED_PREFILL = 'tail'
.\build-vk\bin\llama-completion.exe -m .\spark3-Q4_K_M.gguf --device Vulkan0 -ngl 99 -fa on -ctk q8_0 -ctv q8_0 --cache-type-k-swa f16 --cache-type-v-swa f16 --kv-v-token32 -c 16384 -b 16384 -ub 1024 -no-cnv -f .\long-prompt.txt -n 32 --temp 0
```

packed V prefill 支持 9–1024 个 query rows，并使用 mask tile 分类。超过该范围的宽批次先解包 V，再执行常规 Flash Attention。可设置 `LLAMA_VPLANE_PREFILL=0` 比较相同 token32 缓存的解包路径。

Arc 140T 实测使用与上节相同的驱动、模型和 Vulkan 配置，将 `-ub` 固定为 1024。每组预热后运行两次。下表的吞吐用完整 prompt 长度除以中位 prefill 耗时。

| CED 模式 | 8192 tokens，F16 → token32 KV8 | 12289 tokens，F16 → token32 KV8 |
| --- | ---: | ---: |
| `full` | 220.5 → 278.0 tok/s（+26.1%） | 168.8 → 247.8 tok/s（+46.8%） |
| `layerwise` | 291.9 → 380.4 tok/s（+30.3%） | 249.6 → 378.6 tok/s（+51.7%） |
| `tail` | 440.2 → 550.9 tok/s（+25.2%） | 364.0 → 513.1 tok/s（+40.9%） |

使用 `tail` 时，常规 Q8_0 KV 的吞吐为 542.8 和 492.5 tok/s。token32 KV8 使用常规解包路径时为 488.2 和 417.2 tok/s。直接读取 packed V 相对同缓存的解包路径分别提升 12.9% 和 23.0%。全注意力的 KV 缓冲区由 62.50 MiB 降至 33.83 MiB，滑窗缓冲区为 45.00 MiB，总 KV 缓冲区由 107.50 MiB 降至 78.83 MiB。

两个长 prompt 的所有配置都生成了相同的前 17 个贪心 token，恢复 KV 快照后重放首个生成 token 的检查也通过。`tail` 的两种 token32 prefill 路径在这些步骤上的 logits 相同。token32 KV8 与同模式 F16 比较时，首步 logits 相对 L2 误差最大为 0.4352%，17 步中的最大相对 L2 误差为 9.6804%。

[验证范围](defensive-notes.md)
