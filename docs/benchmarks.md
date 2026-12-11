# 测速方法与结果说明

## 方法

- 客户端：`scripts/bench-one.ps1`，走 llama.cpp 的 OpenAI 兼容接口 `/v1/chat/completions`。
- 每个请求的 prompt 以随机 nonce 开头，确保与上一次请求没有可复用的前缀，测的是**完整 prefill**，而不是前缀缓存命中后的增量。
- 服务端返回的 `timings` 字段给出 `prompt_n`、`prompt_per_second`、`predicted_n`、`predicted_per_second`。
- thinking 关闭（`enable_thinking=false`），MTP 投机解码开启（`draft-mtp`，n=2）。
- 结果保存为 `bench-results/<tag>.json`，例如：

```json
{
  "tag": "1m-32k",
  "requested": 32768,
  "prompt_n": 26281,
  "prompt_ms": 31564.6,
  "prompt_tps": 832.6,
  "predicted_n": 32,
  "predicted_ms": 418.4,
  "predicted_tps": 74.1,
  "wall_seconds": 32.1
}
```

`requested` 是客户端按「4 字符 ≈ 1 token」估算的请求长度；实际 token 数以 `prompt_n` 为准。英文填充文本实际约 5 字符/token，因此 `prompt_n` 通常小于 `requested`。

## 复现命令

```powershell
# 1M 预设
.\scripts\start-context.ps1 -Preset 1m

# 各长度
.\scripts\bench-one.ps1 -PromptTokens 512     -MaxTokens 64 -Tag 1m-512   -ReasoningOff
.\scripts\bench-one.ps1 -PromptTokens 32768   -MaxTokens 32 -Tag 1m-32k   -ReasoningOff
.\scripts\bench-one.ps1 -PromptTokens 131072  -MaxTokens 32 -Tag 1m-128k  -ReasoningOff
.\scripts\bench-one.ps1 -PromptTokens 262144  -MaxTokens 16 -Tag 1m-256k  -ReasoningOff
.\scripts\bench-one.ps1 -PromptTokens 1290000 -MaxTokens 16 -Tag 1m-1m    -ReasoningOff

# 汇总
.\scripts\summarize-bench.ps1
```

## Strata（OpenAI 兼容，流式）

`scripts/strata-bench.py` 用标准库发流式请求，按 `usage` 取实际 token 数，首内容块时间记为 TTFT：

```powershell
$env:STRATA_API_KEY = "<.env 里的 key>"
python scripts/strata-bench.py --prompt-chars 2000   --max-tokens 64 --tag short-mtp
python scripts/strata-bench.py --prompt-chars 500000 --max-tokens 32 --tag 128k-mtp
python scripts/strata-bench.py --prompt-chars 1000000 --max-tokens 32 --tag 256k-mtp
```

结果保存在 `bench-results/strata-<tag>.json`，字段：`prompt_tokens`、`completion_tokens`、`ttft_s`、`wall_s`、`prefill_tps`、`decode_tps`。

- 请求默认带 `chat_template_kwargs.enable_thinking=false`；不开会消耗推理 token，正文可能为空。
- `--prompt-chars` 是字符数，英文填充约 4.5 字符/token；实际 token 以返回的 `prompt_tokens` 为准。
- 默认端点 `http://127.0.0.1:8090`（Strata），用 `--base` 可改。

## 注意

- 1M 请求会占用完整 KV，之后的服务会继续工作，但首次 1M prefill 需要 20 分钟以上，建议单独跑。
- 切换预设会重建容器并重新加载权重，本机约 13 分钟。
- 测速时关闭其他占用 GPU 的程序；桌面本身约占 1.5–2GB 显存。
