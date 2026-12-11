# Qwen4-35B-A3B 在 RTX 4090 24GB 上的显存与速度测算

本文解释 README 中默认配置的来历，以及为什么「1M + 200 tok/s」在单张 4090 上不能同时成立。所有数字都可以按下面的公式复算。

## 1. 模型结构要点

来自官方模型卡：

| 项目 | 数值 |
|---|---|
| 总参数 / 激活参数 | 35B / 3B（MoE，256 专家，每 token 8 routed + 1 shared） |
| 附加参数 | 20B n-gram embedding（engram，10,000,000 n-gram × 128 × 160,003,584 表） |
| MTP | 2B，1 层，用于投机解码 |
| 层布局 | 40 层 = 10 × (3 × Gated DeltaNet → MoE) → 1 × (Qwen Sparse Attention → MoE) |
| 稀疏注意力 | 16 Q heads / 2 KV heads / head_dim 256；indexer 为 MQA 4 Q heads + 1 shared K head，dim 128；预算 2048 tokens |
| 原生上下文 | 1,048,576 |

**关键点**：只有 10 层是「带 KV cache 的稀疏注意力」，另外 30 层是线性注意力（Gated DeltaNet），状态大小与序列长度无关。这使 1M 上下文的 KV 从「上百 GB」降到「个位数 GB」。

## 2. KV cache 大小

每 token、每层、每个 KV head 存 K 和 V，各 `head_dim` 个值：

```text
每 token 字节数 = 10 层 × 2 (K+V) × 2 KV heads × 256 dim × bytes_per_value
```

| KV 类型 | 每值字节 | 每 token | 1M tokens |
|---|---:|---:|---:|
| f16 | 2.0 | 20.48 KB | 20.5 GB |
| q8_0 | 1.0625 | 10.88 KB | 10.9 GB |
| **q4_0** | **0.5625** | **5.76 KB** | **5.8 GB** |

Indexer key cache（10 层 × 1 head × 128 dim）在 q4 下约 0.7GB，q8 下约 1.3GB。

线性注意力状态：

```text
30 层 × 32 V heads × 128 × 128 × 2 B ≈ 31.5 MB（每序列，与长度无关）
```

所以 1M 模式下 KV 总占用约 **6.5GB**（q4）或 **12.2GB**（q8）。默认选 q4_0，把省下的 5–6GB 留给 MoE 专家缓存。

## 3. 权重放置

`UD-IQ4_XS` 文件构成（Unsloth 量化表）：

| 部分 | 大小 |
|---|---:|
| MoE 专家 | 17.7 GB |
| 非专家权重（attention、embedding、shared expert、MTP 等） | 2.8 GB |
| engram 表（单独分片） | 11.5 GB |
| 下载合计 | 32.0 GB |

本方案的放置方式：

- 非专家权重 → GPU（`-ngl 999`）：2.8GB
- MoE 专家 → 内存（`-cmoe`），热专家进 GPU 缓存（`--moe-cache-mib`）：17.7GB RAM + 9GB VRAM
- engram → CPU / SSD（`--lazy-mode on`）：不占 VRAM

显存合计：2.8 + 5.8 + 0.7 + 2.0（计算/CUDA） + 9.0 = **20.3GB**，留约 2GB 余量。

## 4. Decode 速度上限

单 token decode 的主要数据量：

1. **MoE 专家**：8 routed × 40 层 = 320 个专家。IQ4_XS 下约 1.6–1.8MB/专家（512 中间维 × 2048 hidden × 3 投影，约 3.1M 参数）。  
   全命中 GPU 缓存时约 **0.5–0.6GB/token**。
2. **Indexer 扫描**：每 token 要扫全部历史 key 打分。  
   `10 层 × 128 dim × 1M × 0.56B ≈ 0.72GB/token`（q4 indexer）。这是 1M 上下文独有的固定成本。
3. **KV 读取**：稀疏注意力只读选中的 2048 tokens，约 12MB/token，可忽略。
4. **线性注意力状态**：约 31MB/token。

RTX 4090 显存带宽 1008 GB/s，理论 decode 上限：

| 场景 | 每 token 搬运 | 理论上限 | 现实效率 40–60% |
|---|---:|---:|---:|
| 短上下文，专家全命中 | ~0.55GB | ~1800 tok/s | 700–1000（实际被 kernel/路由开销压到 150–250） |
| 1M 上下文，加 indexer | ~1.3GB | ~770 tok/s | 300–450（再叠加 MoE 未命中，落到 70–150） |

这说明：

- **短上下文**的瓶颈不是带宽，而是 MoE 路由、kernel launch、专家缓存命中率；4090 做到 110–180 tok/s 是合理的。
- **1M 上下文** indexer 每 token 固定扫 0.7GB，是硬成本；再加上专家缓存因 KV 挤占而变小，decode 会明显下降。
- 社区参考：RTX 5090 32GB 在 UD-Q4_K_XL 下 168–175 tok/s，MTP 后 205–224；B200 在 IQ4_XS 下 172 tok/s（llama-bench tg128）。4090 的带宽是 5090 的 56%，据此折算与实测一致。

## 5. Prefill（首 token）

1M prompt 的 prefill 计算量约 `2 × 激活参数 × tokens`，但稀疏注意力与 MoE 会带来额外开销。B200 上 Unsloth 测得 6,000–7,500 tok/s；4090 按算力/带宽折算约 800–2,000 tok/s。因此：

| Prompt | 4090 预估 prefill |
|---:|---:|
| 32K | 20–40 s |
| 128K | 1.5–3 min |
| 1M | 10–25 min |

这是 1M 上下文最容易被低估的成本。实际使用建议：

- 长文档分析尽量一次请求完成，利用 prefix cache 复用；
- 不要在 1M 模式下跑多轮短对话（每轮都可能触发长前缀重算）；
- 对延迟敏感的交互用 32K 高速模式。

## 6. 参数调优顺序

出现 OOM 或速度不达预期时，按以下顺序调整：

1. `MOE_CACHE_MIB`：9216 → 8192 → 7168（每次 1GB）
2. `CTX_SIZE`：1048576 → 524288 → 262144
3. `KV_TYPE`：保持 q4_0；不要为了质量在 1M 下换 q8_0
4. `SPEC_DRAFT_N`：2 → 1（草稿越少越稳，吞吐略降）
5. `-b/-ub`：2048/512 → 1024/256（降低 prefill 峰值显存）

想提高短上下文速度：

1. `CTX_SIZE=32768`、`KV_TYPE=q8_0`
2. `MOE_CACHE_MIB=14336`（14336 + 2.8 + 0.4 + 2 ≈ 19.5GB）
3. 保持 MTP n=2
4. 使用 `scripts/start-speed.ps1`

## 7. 与其它方案的对比依据

- **vLLM**：官方 recipe 写明 FP8 权重常驻显存 39.7GB、engram 20.5GB 放主机内存；面向 H200/B200/B300 等。24GB 卡无法容纳权重，`--cpu-offload-gb` 会让 decode 降到个位数 tok/s。
- **Strata**：本机用官方容器（0.2.29）实测了 256K：复用同一份 UD-IQ4_XS，专家 10,240 个全部驻留显存、engram 11.5GB 常驻主机内存、KV int8 留显存，decode 156–309 tok/s、prefill 7.1–8.3K tok/s，全面高于 llama.cpp。它的 1M 方案是把 KV 池放主机内存（约 13.7KB/token，1M≈14GB）并只驻留一小段，但该 KV 流式在 WSL 下被禁用，因此本机 1M 尚未验证。详见 [strata.md](strata.md)。
- **Ollama**：底层同为 llama.cpp，但当前版本不暴露 `--moe-cache-mib`、`--lazy-mode`、`--spec-type draft-mtp` 等关键开关，无法针对 24GB/1M 做精细调优。

## 8. 参考数据来源

- Qwen4-35B-A3B 模型卡与架构参数（ModelScope / Hugging Face）
- Unsloth《Qwen4 35B-A3B: How to Run Locally》（2026-12-08 更新）：量化表、24GB MoE 缓存数据、MTP 基准、RTX 5090 数据
- llama.cpp PR #33626 与 b13119 源码：`--moe-cache-mib`、`--lazy-mode`、`--ple`、DSA/indexer cache 实现
- vLLM Recipes：Qwen4-35B-A3B 硬件前提与 KV cache 说明
- Strata 模型卡：pack 大小、每 token KV 字节数、质量对比

## 9. 本机实测：llama.cpp（RTX 4090 24GB）

条件：1M 预设（`ctx=1048576`、KV q4_0、MoE 缓存 9216MiB）、UD-IQ4_XS、MTP n=2、thinking off、Docker Desktop/WSL2。

| 实际 prompt_n | Prefill | Decode |
|---:|---:|---:|
| 465 | 383.7 tok/s | 54.9 tok/s |
| 26,281 | 832.6 tok/s | 74.1 tok/s |
| 104,915 | 831.8 tok/s | 66.6 tok/s |
| 209,781 | 776.4 tok/s | 39.3 tok/s |
| 1,032,053 | 496.2 tok/s | 8.3 tok/s |

观察：

- Prefill 随长度下降：26K–128K 约 830 tok/s，256K 约 776，1M 约 496。1M prompt 总 prefill 约 34.7 分钟。
- Decode 随长度急剧下降：32K 约 74 tok/s，128K 约 67，256K 约 39，1M 仅 8.3。主因是 Qwen Sparse Attention 的 indexer 每个 token 都要扫描全部历史 key，1M 时成本占主导；KV 挤压 MoE 缓存是次要因素。
- 1M 上下文是一次性分配；即使 prompt 只有 512 token，KV 也按 1M 预留，因此短上下文同样承担 9GB 缓存上限。

## 10. 预设对比实测

| 预设 | ctx | KV | cache | 512 decode | 原生 prefill | 原生 decode |
|---|---:|---|---:|---:|---:|---:|
| 128k | 131,072 | q8_0 | 13,312 | 70.5 | 1,274.5 | 80.0 |
| 256k | 262,144 | q4_0 | 12,288 | 78.9 | 1,212.0 | 53.9 |
| 1m | 1,048,576 | q4_0 | 9,216 | 54.9 | 496.2 | 8.3 |

关键点：**上下文上限本身就是性能开关**。同样喂 21 万 token，256K 预设 prefill 1,212 tok/s、decode 53.9；1M 预设 prefill 776 tok/s、decode 39.3。因为 1M 分配让稀疏注意力/ indexer 按 1M 位置准备和扫描，固定成本更高。能用 128K/256K 就不要开 1M。

显存余量：128K 约 2.5GB，256K 约 3.9GB，1M 约 0.6GB。提高 `MOE_CACHE_MIB` 可进一步减少专家换入，但每次调整都要重启（约 10–15 分钟）。

## 11. Strata 路线实测（256K）

条件：Strata 0.2.29（engine 0.1.77，cuda13 容器）、同一份 UD-IQ4_XS、`CONTEXT=262144`、`KV=int8`、engram 常驻内存（`ple-io=ram`）、MTP 开启（草稿窗口 3、spec 12）、thinking off、Docker Desktop/WSL2（48GB 内存）。

### 11.1 数据

| Prompt | Prefill | Decode | TTFT | 相对无 MTP |
|---:|---:|---:|---:|---:|
| 482 | 2,483.7 tok/s | 309.4 tok/s | 0.19 s | +52% |
| 109,351 | 8,324.7 tok/s | 195.7 tok/s | 13.1 s | +18% |
| 218,653 | 7,148.3 tok/s | 217.3 tok/s | 30.6 s | +39% |

不开 MTP 时同长度分别是 204.0 / 165.5 / 156.5 tok/s。草稿接受率 67%（91 个草稿接受 61 个）。

### 11.2 为什么快

| 资源 | llama.cpp 1M/256K 预设 | Strata 256K |
|---|---|---|
| 显存专家 | 9.2–13.3GB 缓存（52–75%） | 16,640 MiB，10,240/10,240（100%） |
| engram | mmap 从 NTFS 按需读 | 11.5GB 常驻主机内存 |
| KV | q4_0/q8_0 显存 | int8 显存，约 2.6GB |
| 显存合计 | 20–24GB | 23.8 / 24.0GB |
| 主机内存 | 约 18GB（专家）+ 页缓存 | 专家 arena 约 16.25GiB + engram 11.5GB |

llama.cpp 的瓶颈是每个 token 的 engram 查表和专家未命中；Strata 把两者都消除了，decode 于是从带宽/PCIe 受限变成 GPU 计算受限。

### 11.3 1M 的限制

Strata 在原生 Linux 上可以用 `--kv-resident` 把 KV 池放主机内存（约 13.7KB/token，1M≈14GB），显存只留一小段，从而让专家继续满配。文档明确 **WSL 下该功能被禁用**（WSL 的 NVIDIA 驱动只能 pin 约 1GB）。因此在当前 WSL2 环境里，1M 的 int8 KV 约 10.3GB 只能留在显存，专家会被挤到约 9GB，速度会明显低于现在的 256K 表现（具体待实测）。想在本机验证 1M 的 Strata 表现，需要原生 Linux 或双系统。

