# Qwen4-35B-A3B 本地部署方案（llama.cpp 1M + Strata 256K，Docker）

> 目标机器：RTX 4090 24GB + Ryzen 9 7950X3D + 64GB DDR5 + Windows 11
> 模型：**Qwen4-35B-A3B**（2026-12 开源，Apache 2.0，原生 1,048,576 上下文）
> 引擎：`llama.cpp` b13119（1M 路线）/ Strata 0.2.29（256K 高速路线）+ Unsloth Dynamic GGUF
> 所有模型权重放在本项目 `models/`，镜像 tar 放在本项目 `images/`。

---

## 0. 先说结论

本项目现在有两条可切换的路线，共用同一份 31GB 权重：

| 目标 | llama.cpp 路线 | Strata 路线（实测） |
|---|---|---|
| 上下文 | **1M（已验证）** | 256K（已验证），1M 待测 |
| 短上下文 decode | 55–79 tok/s | **309 tok/s**（开 MTP） |
| 128K decode | 67–80 tok/s | **196 tok/s** |
| 256K decode | 39–54 tok/s | **217 tok/s** |
| 1M decode | 8.3 tok/s | 未测（WSL 限制，预计低于 256K） |
| prefill（128K–256K） | 0.8–1.3K tok/s | **7.1–8.3K tok/s** |

- **200 tok/s 不再是达不到的目标**：Strata 路线在短上下文和 256K 都超过 200；llama.cpp 路线做不到。
- **1M + 200 tok/s 仍未达成**：llama.cpp 能开 1M 但只有 8 tok/s；Strata 在 WSL 下 KV 不能流式，1M 会把专家挤出显存。
- 选型：要速度、上下文在 256K 以内 → [Strata 路线](docs/strata.md)；要原生 1M → llama.cpp 路线（本文第 3–6 节）。

**推荐用法**：日常和 256K 以内用 Strata（`docker-compose.strata.yml`），需要 1M 时切回 llama.cpp（`scripts/start-context.ps1 -Preset 1m`）。两套配置共用同一份权重，切换只需换容器。

---

## 1. 为什么是这套方案

社区目前有三条主流路线，针对 24GB 单卡的实际取舍如下：

| 方案 | 权重占用 | 1M KV 占用 | 24GB 单卡 | 结论 |
|---|---|---|---|---|
| **vLLM（FP8 + NVFP4 KV）** | 39.7GB（FP8） | ~5.7GB | 放不下权重 | 官方 recipe 面向 H200/B200/GB200，单卡 4090 不适用 |
| **Strata（本机实测 0.2.29）** | 复用 UD-IQ4_XS 32GB | 256K int8≈2.6GB（显存） | **可行**（主机内存 ≥48GB） | 256K 下 decode 156–309、prefill 7.1–8.3K tok/s；1M 受 WSL 限制，见 [docs/strata.md](docs/strata.md) |
| **llama.cpp + GGUF（本方案）** | 20.5GB（专家可放内存） | q4_0 约 5.8GB | **可行** | 唯一同时支持 engram 落盘、MoE 显存缓存、MTP 投机解码、量化 KV 的组合 |

本方案完全基于社区已验证的用法：

- **Unsloth Dynamic v3.1 GGUF**：`UD-IQ4_XS`，24GB 设备的官方推荐档位（[Unsloth Qwen4 指南](https://unsloth.ai/docs/models/qwen4)）。
- **llama.cpp 主线的 Qwen4 支持**：PR [ggml-org/llama.cpp#33626](https://github.com/ggml-org/llama.cpp/pull/33626)，2026-12-03 合并；官方镜像 b13119（2026-12-09）已包含。
- **官方 MTP 投机解码**：`--spec-type draft-mtp --spec-draft-n-max 2`，Unsloth 实测 1.3–1.5x 加速。
- **Engram（20B n-gram 表）落盘**：`--load-mode mmap --lazy-mode on -ot per_layer_token_embd=CPU`，按需从 SSD 读取，省 10GB+ 内存/显存。
- **MoE 专家分流**：`-cmoe --moe-cache-mib 9216`，专家权重放内存，热专家缓存在 GPU。Unsloth 在 24GB 设备上实测该组合约有 2x 提升。
- **Strata 0.2.29 容器（第二条路线）**：官方 Docker 镜像支持 Docker Desktop（WSL2）的 NVIDIA 直通；本机实测 256K 下 decode 156–309 tok/s、prefill 7.1–8.3K tok/s，详见 [docs/strata.md](docs/strata.md)。

---

## 2. 目录结构

```text
model-local/
├─ docker-compose.yml          # llama.cpp 主配置（默认 1M 上下文）
├─ docker-compose.volume.yml   # 可选：从 Docker 命名卷读取权重（启动更快）
├─ docker-compose.strata.yml   # Strata 路线（256K，实测更快）
├─ .env                        # 可调参数：上下文、KV、MoE 缓存、Strata key
├─ README.md
├─ docs/
│  ├─ performance.md           # 显存/带宽测算与调优手册
│  ├─ benchmarks.md            # 两种引擎的测速方法与复现命令
│  └─ strata.md                # Strata 路线：启动、实测、限制
├─ models/                     # 权重（约 32GB，脚本下载）
│  └─ Qwen4-35B-A3B-GGUF/
│     ├─ UD-IQ4_XS/
│     │  ├─ ...-00001-of-00002.gguf   # 主模型 20.5GB
│     │  ├─ ...-00002-of-00002.gguf   # engram 表 11.5GB
│     │  └─ mmproj-F16.gguf           # 视觉投影副本（Strata 要求与分片同目录）
│     └─ mmproj-F16.gguf              # 视觉投影原始位置（llama.cpp 用，约 0.9GB）
├─ strata/data/                # Strata 模型副本、pack、状态（约 21GB）
├─ bench-results/              # 各上下文长度的测速结果（JSON）
├─ images/                     # 镜像导出 tar（llama.cpp 4.2GB + Strata 3.8GB）
└─ scripts/
   ├─ 01-download-model.ps1    # ModelScope 断点续传下载
   ├─ 02-pull-image.ps1        # 拉取 ghcr 镜像并 docker save
   ├─ 02b-import-models.ps1    # 把权重导入 Docker 命名卷（加速启动）
   ├─ 03-start.ps1             # 启动 1M 模式并等待健康检查
   ├─ 04-benchmark.ps1         # 通过 API 测首 token / decode 速度
   ├─ bench-one.ps1            # llama.cpp 指定 prompt 长度测速
   ├─ strata-bench.py          # Strata 流式测速（TTFT / prefill / decode）
   ├─ 05-stop.ps1
   ├─ start-context.ps1        # 上下文预设：32k / 128k / 256k / 1m
   └─ start-speed.ps1          # 32k 高速模式（快捷方式）
```

---

## 3. 快速开始

### 前置条件

- Docker Desktop（已开启 WSL2 后端与 GPU 支持）
- NVIDIA 驱动 ≥ 对应 CUDA 版本（本机 621.01 / CUDA 13.5 已满足）
- Python 3.10+（仅下载脚本使用，标准库，无需 pip 安装任何包）
- 至少 45GB 空闲磁盘（权重 32GB + 镜像 tar 4.2GB + 余量）

> **建议先调大 WSL2 内存。** Docker Desktop 的虚拟机默认约为物理内存的一半（本机约 31GB），跑 1M + engram 按需读取时页缓存偏紧。在 `C:\Users\<你>\.wslconfig` 写入：
>
> ```ini
> [wsl2]
> memory=48GB
> processors=16
> swap=8GB
> ```
>
> 然后执行 `wsl --shutdown` 并重启 Docker Desktop。若不想改，先按默认配置运行，出现频繁换页再调整。

### 第 1 步：下载权重（约 32GB）

```powershell
powershell -ExecutionPolicy Bypass -File scripts/01-download-model.ps1
```

从 ModelScope 下载（国内直连，实测 10–40MB/s，支持断点续传）。中断后重新执行同一命令即可续传。下载完成后 `models/Qwen4-35B-A3B-GGUF/_manifest.json` 记录每个文件的 SHA-256；本机已校验三个文件与清单一致。

### 第 2 步：准备镜像

```powershell
powershell -ExecutionPolicy Bypass -File scripts/02-pull-image.ps1
```

脚本会自动拉起 Docker Desktop、`docker pull ghcr.io/ggml-org/llama.cpp:server-cuda`，并 `docker save` 到 `images/llama-cpp-server-cuda-b13119.tar`。之后断网或换机器时，用下面的命令恢复镜像：

```powershell
docker load -i images/llama-cpp-server-cuda-b13119.tar
```

### 第 3 步：启动（1M 上下文）

启动过程就是 `docker compose up -d`：`docker-compose.yml` 定义容器的 `llama-server` 命令，`.env` 提供模型路径、端口、上下文长度、KV 量化、MoE 缓存等参数；预设脚本只是把对应环境变量注入后调用 Compose。

```powershell
# 查看状态 / 日志
docker compose ps
docker compose logs -f --tail 50
```

```powershell
powershell -ExecutionPolicy Bypass -File scripts/03-start.ps1
```

或者用上下文预设脚本（推荐，会按长度自动调整 KV 与专家缓存）：

```powershell
# 可选 32k / 128k / 256k / 1m
powershell -ExecutionPolicy Bypass -File scripts/start-context.ps1 -Preset 128k
powershell -ExecutionPolicy Bypass -File scripts/start-context.ps1 -Preset 256k
powershell -ExecutionPolicy Bypass -File scripts/start-context.ps1 -Preset 1m
```

| 预设 | 上下文 | KV 类型 | GPU 专家缓存 | 说明 |
|---|---:|---|---:|---|
| `32k` | 32,768 | q8_0 | 14,336 MiB | 速度优先，日常对话/编码 |
| `128k` | 131,072 | q8_0 | 13,312 MiB | 长文档，KV 质量更好 |
| `256k` | 262,144 | q4_0 | 12,288 MiB | 超长文档，显存与质量折中 |
| `1m` | 1,048,576 | q4_0 | 9,216 MiB | 原生 1M，显存最紧、速度最低 |

> **加速启动（推荐）。** Windows 绑定挂载每次重启都要重新读 31GB，实测 10–15 分钟。把权重导入 Docker 命名卷后可降到 1–2 分钟（权重原件仍保留在 `models/`）：
>
> ```powershell
> powershell -ExecutionPolicy Bypass -File scripts/02b-import-models.ps1
> powershell -ExecutionPolicy Bypass -File scripts/start-context.ps1 -Preset 128k -UseVolume
> ```

首次启动需要把 32GB 文件映射进容器、初始化 1M KV cache。Windows 绑定挂载下实测约 **10–15 分钟**（主要是把专家权重读进内存），之后重启会快一些。看到 `Qwen4-35B-A3B is up` 即就绪：

- OpenAI 兼容 API：`http://127.0.0.1:8080/v1`
- 内置 Web UI：`http://127.0.0.1:8080/`
- 模型名：`qwen4-35b-a3b`

### 第 3b 步：可选 Strata 路线（256K，实测更快）

如果 1M 不是硬需求，Strata 路线在 256K 以内快得多：短上下文 decode 309 tok/s、256K 217 tok/s，prefill 7–8K tok/s（对比 llama.cpp 的 55–79 / 39–54 / 1.2K）。

```powershell
# 先按 docs/strata.md 把 .wslconfig 内存设为 48GB 并重启 Docker Desktop
docker load -i images/strata-0.2.29-cuda13.tar
docker compose -f docker-compose.strata.yml up -d
docker logs -f strata-qwen4
```

- API：`http://127.0.0.1:8090/v1`，模型名 `qwen4-35b-a3b-ud-iq4_xs`，key 在 `.env` 的 `STRATA_API_KEY`
- 首次启动约 19 分钟，之后约 9 分钟；完整配置、实测与限制见 [docs/strata.md](docs/strata.md)
- 两个引擎都吃满显存，切换前先停掉另一个

### 第 4 步：测速

```powershell
# 短上下文
powershell -ExecutionPolicy Bypass -File scripts/04-benchmark.ps1

# 指定 prompt 长度测速（结果写入 bench-results/，带唯一 nonce 避免前缀缓存）
powershell -ExecutionPolicy Bypass -File scripts/bench-one.ps1 -PromptTokens 131072 -MaxTokens 32 -Tag 1m-128k -ReasoningOff
powershell -ExecutionPolicy Bypass -File scripts/bench-one.ps1 -PromptTokens 262144 -MaxTokens 16 -Tag 1m-256k -ReasoningOff
powershell -ExecutionPolicy Bypass -File scripts/bench-one.ps1 -PromptTokens 1040000 -MaxTokens 16 -Tag 1m-1m -ReasoningOff
```

### 第 5 步：调用

```powershell
curl.exe -s http://127.0.0.1:8080/v1/chat/completions `
  -H "Content-Type: application/json" `
  -d '{\"model\":\"qwen4-35b-a3b\",\"messages\":[{\"role\":\"user\",\"content\":\"用三句话解释 MoE\"}],\"stream\":false}'
```

Python（OpenAI SDK）：

```python
from openai import OpenAI
client = OpenAI(base_url="http://127.0.0.1:8080/v1", api_key="EMPTY")

resp = client.chat.completions.create(
    model="qwen4-35b-a3b",
    messages=[{"role": "user", "content": "分析这份 100 万 token 的代码库……"}],
    extra_body={"chat_template_kwargs": {"reasoning_effort": "high"}},
)
print(resp.choices[0].message.content)
```

---

## 4. 关键参数说明（`.env`）

| 变量 | 默认 | 作用 | 调整建议 |
|---|---|---|---|
| `CTX_SIZE` | `1048576` | 上下文窗口 | 1M 模式保持；高速模式设 `32768` |
| `KV_TYPE` | `q4_0` | K/V cache 量化 | 显存紧张用 `q4_0`；32K 高速模式用 `q8_0` |
| `MOE_CACHE_MIB` | `9216` | GPU 上的专家缓存大小 | OOM 降 1024；显存有余加 1024。1M 模式上限约 10–11GB |
| `LAZY_MODE` | `on` | engram 按需从磁盘读 | 设为 `off` 并配合 `LOAD_MODE=none` 可全内存常驻，需要 WSL 内存 ≥48GB |
| `LOAD_MODE` | `mmap` | 模型加载方式 | 与 `LAZY_MODE=on` 搭配用 `mmap`；全内存模式用 `none` |
| `SPEC_DRAFT_N` | `2` | MTP 投机草稿数 | 2 为官方推荐；3 在部分任务更快但接受率下降 |
| `MODEL_FILE` | `UD-IQ4_XS/...00001` | 主模型文件 | 换量化档位时同步修改 |
| `STRATA_IMAGE` / `STRATA_PORT` / `STRATA_API_KEY` | 见 `.env` | Strata 路线的镜像、端口和访问 key | 仅 `docker-compose.strata.yml` 使用，详见 [docs/strata.md](docs/strata.md) |

改完 `.env` 后：

```powershell
docker compose up -d --force-recreate
```

### 显存预算（1M 模式，IQ4_XS）

| 项目 | 约占用 |
|---|---|
| 非专家权重（attention/embedding/MTP 等） | 2.8GB |
| KV cache（q4_0，10 层稀疏注意力 × 2 KV heads × 256 dim） | 5.8GB |
| 稀疏注意力 indexer cache（q4） | 0.7GB |
| 计算缓冲区 / CUDA context | 1.5–2.0GB |
| **MoE GPU 缓存** | **9.0GB** |
| 合计 | **约 20–21GB / 22.4GB 可用** |

专家全量 IQ4_XS 约 17.7GB，9GB 缓存约覆盖一半；Qwen4 的路由有明显热点，实际命中率高于容量占比。

---

## 5. 1M 上下文怎么用才不踩坑

1. **首 token 延迟 ≠ decode 速度**。1M prompt 的 prefill 是算力瓶颈，4090 上全量 1M 需要约 10–25 分钟（取决于批大小与内容）。测速时先看 `prompt_per_second`，再看 `predicted_per_second`。
2. **一次请求给足上下文**。llama.cpp 的 prefix cache 只在相同前缀复用；分段发送无法复用 KV。
3. **并发设为 1**（`-np 1`）。每个并发槽都会占用独立 KV，1M 模式下多槽会直接 OOM。
4. **长上下文先降 KV 类型**。`q4_0` 是 1M 能跑起来的关键；如果质量敏感，可换 `q8_0`，但需把 `MOE_CACHE_MIB` 降到约 4–5GB，decode 会变慢。
5. **视觉输入按需开启**。加载 `mmproj-F16.gguf` 会额外占约 1GB 显存；1M 文本模式下不建议同时开。

---

## 6. 性能实测与预期

> 测试条件：本机 RTX 4090 24GB（22.4GB 可用）、Ryzen 9 7950X3D、64GB DDR5、Docker Desktop/WSL2、llama.cpp b13119、UD-IQ4_XS、MTP n=2、thinking off。

### 6.1 不同 prompt 长度实测（1M 预设）

测试条件：`ctx=1048576`、`KV=q4_0`、`MoE cache=9216MiB`、UD-IQ4_XS、MTP n=2、thinking off。每个请求带唯一 nonce，避免前缀缓存，测的是完整 prefill。

| 请求长度 | 实际 prompt_n | Prefill | Decode | 墙钟时间 |
|---:|---:|---:|---:|---:|
| 512 | 465 | 383.7 tok/s | 54.9 tok/s | 2.5 s |
| 32K | 26,281 | 832.6 tok/s | 74.1 tok/s | 32.1 s |
| 128K | 104,915 | 831.8 tok/s | 66.6 tok/s | 126.9 s |
| 256K | 209,781 | 776.4 tok/s | 39.3 tok/s | 271.4 s |
| ~1M | 1,032,053 | 496.2 tok/s | **8.3 tok/s** | 2,083.5 s（34.7 分钟） |

规律：

- **Prefill 随长度下降**：26K–128K 约 830 tok/s，256K 约 776，1M 降到 496 tok/s。总 prefill 时间约 35 分钟。
- **Decode 随上下文急剧下降**：32K 约 74 tok/s，128K 约 67，256K 约 39，1M 只剩 **8.3 tok/s**。原因是稀疏注意力每生成一个 token 都要扫描全部历史 key，1M 时这部分成本压倒一切。
- **1M 的正确用法是“喂进去、少生成”**：长文档/全库分析、摘要、检索增强，输出几十到几百 token；不适合 1M 上下文下的长对话或长文生成。
- 首 token 延迟：256K 约 4.5 分钟，1M 约 35 分钟。

> 每次切换预设都会重建容器并重新加载约 20GB 权重，本机实测约 10–15 分钟；再次加载时 Windows 文件缓存可能让速度略快。日常建议固定一个预设，需要长上下文时再切换。

### 6.2 预设对比（实测）

| 预设 | ctx | KV | GPU 专家缓存 | 512-token decode | 原生长度 prefill | 原生长度 decode |
|---|---:|---|---:|---:|---:|---:|
| `128k` | 131,072 | q8_0 | 13,312 MiB | 70.5 tok/s | 1,274.5 tok/s | 80.0 tok/s（104,919 tokens） |
| `256k` | 262,144 | q4_0 | 12,288 MiB | 78.9 tok/s | 1,212.0 tok/s | 53.9 tok/s（209,783 tokens） |
| `1m` | 1,048,576 | q4_0 | 9,216 MiB | 54.9 tok/s | 496.2 tok/s | 8.3 tok/s（1,032,053 tokens） |

结论：

- **128K 是综合最优**：原生长度仍有 80 tok/s，prefill 1,274 tok/s，1M 级任务的等待时间也可控。
- **256K 是折中**：256K 原生 decode 约 54 tok/s，比 128K 慢约三分之一，但上下文翻倍。
- **1M 只适合“大输入、小输出”**：decode 8.3 tok/s，生成 500 token 需要约 1 分钟；适合整库分析、摘要、一次性问答，不适合多轮交互。
- 显存余量：128K 预设约 2.5GB，256K 约 3.9GB，1M 仅约 0.6GB。若想再提速，可把对应 `MOE_CACHE_MIB` 调高 1024–2048 后重启。

**怎么选：**

| 场景 | 建议预设 | 实测参考 |
|---|---|---|
| 日常对话、编码、Agent | `32k`（未单独压测，预计与 128K 相近） | decode 约 70–80 tok/s |
| 长文档、单仓库代码审查 | `128k` | 短上下文 70 tok/s，128K 原生 80 tok/s |
| 多文档、大型代码库 | `256k` | 短上下文 79 tok/s，256K 原生 54 tok/s |
| 全库/超长归档、1M 上限 | `1m` | 首 token 约 35 分钟，decode 约 8 tok/s |

### 6.3 Strata 路线实测（256K）

测试条件：Strata 0.2.29 / engine 0.1.77，复用同一份 UD-IQ4_XS，`CONTEXT=262144`、`KV=int8`、engram 常驻内存、MTP 开启（草稿窗口 3），thinking off。

| Prompt | Prefill | Decode | TTFT |
|---:|---:|---:|---:|
| 485 | 2,483.7 tok/s | **309.4 tok/s** | 0.19 s |
| 109,351 | 8,324.7 tok/s | **195.7 tok/s** | 13.1 s |
| 218,653 | 7,148.3 tok/s | **217.3 tok/s** | 30.6 s |

- 同长度对比 llama.cpp：decode 快 2.4–5.6 倍，prefill 快约 6 倍。
- 显存 23.8 / 24.0GB，10,240 个专家全部驻留；草稿接受率 67%。
- 1M 未测：WSL 下 KV 不能流式，1M 的 int8 KV（约 10.3GB）会挤占专家缓存。
- 启动、运维与限制见 [docs/strata.md](docs/strata.md)。

社区参考值（用于校准）：

| 设备 | 配置 | Decode |
|---|---|---|
| RTX 5090 32GB | UD-Q4_K_XL，无 MTP | 168–175 tok/s |
| RTX 5090 32GB | UD-Q4_K_XL，MTP n=1 | 205–224 tok/s |
| 24GB 设备（模型不完全驻留显存） | 开启 MoE 缓存 | 131–138 tok/s（对比不开 69–72） |
| B200 | UD-IQ4_XS，llama-bench tg128 | 172 tok/s |
| MacBook Pro M5 Max 128GB | MLX 4bit | 69–75 tok/s |

结论（llama.cpp 路线）：本机实测短上下文 **55–79 tok/s**，256K 约 **39–54 tok/s**，1M 约 **8 tok/s**。4090 的带宽约为 5090 的 56%，且 24GB 显存迫使专家分流到内存；社区 131–138 tok/s 的数据对应的是 5090 或更大显存、专家更多驻留 GPU 的场景，不能直接套到这张 4090 上。这条路线全程低于 200 tok/s；Strata 路线在短上下文和 256K 已达 196–309 tok/s（见 6.3）。

---

## 7. 常见问题

**启动 OOM / CUDA out of memory**
先降 `MOE_CACHE_MIB`（9216 → 8192 → 7168），再考虑把 `KV_TYPE` 保持 `q4_0`、`CTX_SIZE` 降到 524288。不要同时开视觉。

**速度只有 40–70 tok/s**
检查是否命中了 `-cmoe` 但 `--moe-cache-mib` 太小；`docker logs qwen4-35b-a3b | grep -i cache` 看命中情况。短上下文模式请用 `start-speed.ps1`。

**容器里看不到 GPU**
`docker run --rm --gpus all <image> --list-devices` 应输出 `CUDA0: NVIDIA GeForce RTX 4090`。若没有，检查 Docker Desktop → Settings → Resources → GPU。

**Windows 上 engram 读取慢**
`models/` 在 NTFS 上通过 WSL2 绑定挂载，随机读性能一般。若主要跑 1M，建议把 `.env` 的 `LAZY_MODE` 设为 `off`（engram 常驻 64GB 内存），或把项目放到 WSL2 的 ext4 路径。

**想换更高质量量化**
下载 `UD-Q4_K_XL`（主模型 24.7GB），把 `MODEL_FILE` 改到对应路径。1M 模式下需把 `MOE_CACHE_MIB` 降到约 6–7GB，速度会下降。

**镜像拉取失败**
`ghcr.io` 在本机可直连；若网络变化，可设置 `LLAMA_IMAGE` 为镜像站地址，或先在能联网的机器上 `docker save` 后拷贝 `images/*.tar` 过来 `docker load`。

**Strata 回复为空，或只有推理内容**
默认 thinking 开启，短 `max_tokens` 会被推理 token 吃光。请求里加 `"chat_template_kwargs": {"enable_thinking": false}`，或把 `max_tokens` 调大。

**Strata 识别不了模型 / 族名报错**
Qwen4 的族名必须是 `qwen4-35b-a3b`，`qwen` 是 Qwen3.8；`MODEL_PATH` 指向的目录要直接包含两个 GGUF 分片。

**Docker Desktop 启动即崩溃（sailor-ingest.sock）**
`%LOCALAPPDATA%\Docker\run` 里的残留 socket 删不掉会导致后端崩溃。处理步骤见 [docs/strata.md](docs/strata.md) 第 7 节。

**Strata 报 "started without the vision encoder"**
把 `mmproj-F16.gguf` 放进 `models/Qwen4-35B-A3B-GGUF/UD-IQ4_XS/`，compose 里设 `VISION=cpu`，重启；或设 `VISION=on` 让 Strata 自行下载 reader。见 [docs/strata.md](docs/strata.md) 3.5 节。

---

## 8. 200 tok/s 现在到哪一步了

| 场景 | 现状 |
|---|---|
| 短上下文 200 tok/s | **已达成**（Strata 309 tok/s） |
| 128K–256K 200 tok/s | **已达成**（196–217 tok/s） |
| 1M 上下文可运行 | **已达成**（llama.cpp，8.3 tok/s） |
| 1M + 200 tok/s | **未达成** |

1M + 200 的障碍不是模型，而是 24GB 显存装不下「1M KV + 全部专家」：Strata 在原生 Linux 上可以把 KV 池放主机内存解决，但 WSL 下该功能被禁用。要同时满足，仍是这几条路：

| 路线 | 代价 | 说明 |
|---|---|---|
| 原生 Linux（非 WSL）跑 Strata | 双系统或独立机器 | 可开 KV 流式，1M 预计接近 256K 的表现，待验证 |
| RTX 5090 32GB / RTX PRO 6000 96GB | 换卡 | 显存直接容纳 1M KV + 专家 |
| 双 4090 张量并行 | 两张卡与更大电源 | 提升 prefill，decode 提升有限 |
| Qwen Cloud `qwen4-35b-a3b` | 按 token 计费 | 官方吞吐，无本地硬件上限 |

在单张 4090 + WSL2 上，现在的组合已经是「256K 内 200+ tok/s + 1M 可运行」的合理极限。

---

## 9. 参考

- 模型卡：[Qwen/Qwen4-35B-A3B](https://modelscope.cn/models/Qwen/Qwen4-35B-A3B)
- 社区 GGUF：[unsloth/Qwen4-35B-A3B-GGUF](https://modelscope.cn/models/unsloth/Qwen4-35B-A3B-GGUF)
- Unsloth 运行指南：<https://unsloth.ai/docs/models/qwen4>
- llama.cpp Qwen4 支持：[PR #33626](https://github.com/ggml-org/llama.cpp/pull/33626)
- vLLM Qwen4 recipe：<https://recipes.vllm.ai/Qwen/Qwen4-35B-A3B>
- Strata 量化与桌面引擎：<https://github.com/Niko1221/Strata>
- 模型架构说明（线性注意力 + 稀疏注意力、engram、MTP）：见模型卡 `README.md`
