# Spark X3 验证范围

- X3 图文路径接收静态 RGB 图片。当前 GGUF 转换入口使用 Hugging Face checkpoint，运行时支持常规 GGUF 量化。
- X3 当前禁用 `--split-mode tensor`，因为低秩 Q 分解和共享 KV 的切分需要专门的图构建支持。

## CED 尾部 prefill

- 固定窗口 `tail` 会裁掉部分 SWA 上下文，可能改变 logits 和生成输出。默认的 `layerwise` 保留逐层因果依赖。
- 尾部 prefill 完成后，SWA 仅保留各层都完整写入的末尾窗口。复用更早的前缀时，调用方仍需根据 SWA 的最早缓存位置判断是否重算。
- Arc 140T 驱动 `32.0.101.6313` 启用 cooperative matrix 时，完整 prefill 在相同输入前缀上也出现数值波动。Vulkan 对照使用关闭 cooperative matrix 的配置。
