# Strata 路线：Qwen4-35B-A3B 在 RTX 4090 上跑 256K

> 实测日期：2026-12-10
> 环境：RTX 4090 24GB（22.4GB 可用）、Ryzen 9 7950X3D、64GB DDR5、Windows 11 + Docker Desktop 4.87（WSL2）
> 引擎：Strata 0.2.29 容器（`cuda13`），engine 0.1.77
> 模型：复用本项目的 `UD-IQ4_XS`（32GB），不重复下载
> 配置：`CONTEXT=262144`、`KV=int8`、engram 常驻内存、MTP 投机解码、视觉编码（CPU）

## 1. 结论

- **256K 上下文跑通**，且速度显著高于 llama.cpp 路线：
  - 短上下文 decode **309 tok/s**，128K 约 **196 tok/s**，256K 约 **217 tok/s**（开 MTP）
  - prefill 约 **7,100–8,300 tok/s**，256K prompt 首 token 约 30 秒
- **200 tok/s 在这台机器上第一次变成现实**（短上下文和 256K 都超过 200），这是 llama.cpp 路线（55–80 tok/s）做不到的。
- 显存 23.8 / 24.0 GiB：10,240 个专家**全部驻留**，engram（11.5GB）整表在主机内存。
- **1M 尚未验证**：WSL 下 Strata 的 KV 流式（`--kv-resident`）被禁用，1M 的 int8 KV 约 10.3GB 只能占显存，会把专家挤下去，预计明显变慢。详见第 7 节。

## 2. 为什么能快这么多

同一张卡、同一份权重，差距不在模型，在内存与执行策略：

| 项目 | llama.cpp 路线 | Strata 路线 |
|---|---|---|
| 专家（17.7GB） | 显存缓存 9.2–13.3GB，其余按需从内存/PCIe 搬 | **16.6GB 显存，10,240 个全部驻留** |
| engram（11.5GB） | mmap 懒加载，从 NTFS 按需读 | **整表常驻主机内存（`ple-io=ram`）** |
| KV（256K） | q4_0/q8_0，显存 | int8，显存（WSL 下不能流式） |
| 投机解码 | MTP n=2 | MTP，草稿窗口 3，spec 12 |
| 瓶颈 | engram 磁盘读 + 专家未命中 | GPU 计算与专家带宽 |

## 3. 启动

### 3.1 前置：WSL 内存

Strata 按整机内存规划，容器不设内存上限。本机 64GB，需要把 WSL 提到 48GB（`C:\Users\<你>\.wslconfig`）：

```ini
[wsl2]
memory=48GB
swap=8GB
```

改完执行 `wsl --shutdown`，重启 Docker Desktop。

### 3.2 镜像与配置

镜像已导出到本项目：`images/strata-0.2.29-cuda13.tar`（3.8GB）。

```powershell
docker load -i images/strata-0.2.29-cuda13.tar
```

[.env](../.env) 中的 Strata 变量：

| 变量 | 值 | 说明 |
|---|---|---|
| `STRATA_IMAGE` | `ghcr.io/niko1221/strata:0.2.29-cuda13` | 固定版本 |
| `STRATA_PORT` | `8090` | 宿主端口，避开 llama.cpp 的 8080 |
| `STRATA_API_KEY` | 随机 48 位十六进制 | 所有请求需 `Authorization: Bearer` |

### 3.3 启动

```powershell
docker compose -f docker-compose.strata.yml up -d
docker logs -f strata-qwen4
```

首次启动会校验 20.5GB 主文件、构建 prepared pack 并复制到 `strata/data`，本机约 **19 分钟**；之后重启约 **9 分钟**（模型和 pack 已在数据目录）。

看到 `Strata is serving.` 即就绪：

- OpenAI 兼容：`http://127.0.0.1:8090/v1`
- Anthropic 兼容：`http://127.0.0.1:8090`（Claude Code 用 `ANTHROPIC_BASE_URL`，结尾不带 `/v1`）
- 模型名：`qwen4-35b-a3b-ud-iq4_xs`
- 健康检查：`GET /health`（不需要 key）

### 3.4 编排文件做了什么

[docker-compose.strata.yml](../docker-compose.strata.yml) 的关键设置：

| 设置 | 值 | 原因 |
|---|---|---|
| `FAMILY` | `qwen4-35b-a3b` | **必须用这个族名**；`qwen` 是 Qwen3.8，会报"没有 UD-IQ4_XS" |
| `MODEL` | `UD-IQ4_XS` | 与现有 GGUF 匹配 |
| `MODEL_PATH` | `/models` | 挂载 `models/.../UD-IQ4_XS`（只读），不重新下载 |
| `CONTEXT` | `262144` | 256K |
| `PARALLEL` | `1` | 单并发，KV 不翻倍 |
| `KV` | `int8` | 256K 约 2.6GB 显存，质量优于 q4_0 |
| `VISION` | `cpu` | 图像编码走 CPU，不占显存；需要 `mmproj-F16.gguf` 与模型分片同目录 |
| `DRAFTING` | `mtp` | 原生 MTP；首次会下载约 6GB drafter |
| `STRATA_SET` | `ple-io=ram` | engram 整表进内存 |
| `ulimits.memlock` | `-1` | 允许引擎 pin 内存 |
| `stop_grace_period` | `2m` | 让 23GB 模型正常卸载，避免 exit 137 |

### 3.5 视觉（可选）

Strata 只有在 `mmproj-F16.gguf` 与模型分片**同目录**时才会把模型识别为可看图。只挂载两个分片时，启动会静默降级为纯文本，请求图片时报：

> this server was started without the vision encoder ... so it cannot read images

两种启用方式：

- 把 `mmproj-F16.gguf` 放进 `models/Qwen4-35B-A3B-GGUF/UD-IQ4_XS/`（本项目已复制，858MB），`VISION=cpu`；
- 或目录不变，设 `VISION=on`，让 Strata 下载约 0.9GB 的官方 picture reader。

验证：`/metrics` 的 `engine.images` 为 `true`；发图应返回描述而不是报错。视觉编码走 CPU，不占显存。

## 4. 实测数据

测试方法：`scripts/strata-bench.py` 流式请求，唯一 nonce 避免前缀缓存，thinking off；每个点取实际 `usage.prompt_tokens`。

### 4.1 不开 MTP

| Prompt | 实际 token | Prefill | Decode | TTFT |
|---|---:|---:|---:|---:|
| 短 | 485 | 2,530.9 tok/s | 204.0 tok/s | 0.19 s |
| 128K | 109,350 | 7,421.0 tok/s | 165.5 tok/s | 14.7 s |
| 256K | 218,652 | 7,400.3 tok/s | 156.5 tok/s | 29.5 s |

### 4.2 开 MTP

| Prompt | 实际 token | Prefill | Decode | TTFT | 相对无 MTP |
|---|---:|---:|---:|---:|---:|
| 短 | 482 | 2,483.7 tok/s | **309.4 tok/s** | 0.19 s | +52% |
| 128K | 109,351 | 8,324.7 tok/s | **195.7 tok/s** | 13.1 s | +18% |
| 256K | 218,653 | 7,148.3 tok/s | **217.3 tok/s** | 30.6 s | +39% |

草稿接受率 **67%**（91 个草稿接受 61 个），引擎设置 `spec=12`、`mtp_max=3`。

### 4.3 与 llama.cpp 路线对比（同长度）

| 场景 | llama.cpp decode | Strata + MTP decode | 倍数 | llama.cpp prefill | Strata prefill | 倍数 |
|---|---:|---:|---:|---:|---:|---:|
| 短 | 54.9 | 309.4 | 5.6× | 383.7 | 2,483.7 | 6.5× |
| 128K | 80.0 | 195.7 | 2.4× | 1,274.5 | 8,324.7 | 6.5× |
| 256K | 53.9 | 217.3 | 4.0× | 1,212.0 | 7,148.3 | 5.9× |

参照知乎文章（同款 4090、同份 UD-IQ4_XS）：原版 MTP 短上下文 274.7 tok/s、chain-tuned MTP 325–333。本机原版 MTP 测到 309.4，已高于文章的原版 MTP。

## 5. 资源占用

| 项目 | 实测 |
|---|---|
| 显存 | 23.8 / 24.0 GiB（空闲约 0.8GB） |
| GPU 专家 | 10,240 / 10,240（100%），缓存 16,640 MiB |
| KV | int8，上下文 262,144，`kv_resident` 32,768 cells |
| 主机内存 | 专家 arena 约 16.25GiB + engram 11.5GB + KV 主机副本 + 运行时，WSL 48GB 够用 |
| 磁盘 | `strata/data` 约 21GB（模型副本 20GB + pack 0.78GB） |
| 加载时间 | 首次约 19 分钟，之后约 9 分钟 |

## 6. 日常运维

```powershell
# 状态与健康
docker ps --filter name=strata-qwen4
curl.exe -s http://127.0.0.1:8090/health

# 实时监控（overview / requests / engine / hardware）
docker exec -it strata-qwen4 strata monitor

# 指标（含草稿接受率、KV、专家、显存）
curl.exe -s -H "Authorization: Bearer $env:STRATA_API_KEY" http://127.0.0.1:8090/metrics

# 停止 / 再次启动
docker compose -f docker-compose.strata.yml down
docker compose -f docker-compose.strata.yml up -d
```

调用示例（注意关闭 thinking，否则短 `max_tokens` 会被推理 token 吃光、正文为空）：

```powershell
curl.exe -s http://127.0.0.1:8090/v1/chat/completions `
  -H "Content-Type: application/json" `
  -H "Authorization: Bearer <你的 key>" `
  -d '{\"model\":\"qwen4-35b-a3b-ud-iq4_xs\",\"messages\":[{\"role\":\"user\",\"content\":\"用两句话解释 MoE\"}],\"max_tokens\":200,\"chat_template_kwargs\":{\"enable_thinking\":false}}'
```

## 7. 已知限制

1. **WSL 下 KV 不能流式**。Strata 文档明确：WSL 的 NVIDIA 驱动只能 pin 约 1GB，`--kv-resident` 流式被禁用，KV 留在显存。这是 1M 的主要障碍：1M int8 KV 约 10.3GB，会把专家从 16.6GB 挤到约 9GB，decode 预计明显下降。想上 1M 可以试 `KV=q4_0`（约 5.2GB）或 `CONTEXT=524288` 折中，需要实测。
2. **DFlash2 不支持 Qwen4**。日志明确 "DFlash2 is for Qwen3.8-Flash-Next only"，Qwen4 只能用原生 MTP 或 n-gram 草稿。
3. **MTP drafter 约 6GB，从 Hugging Face 下载**。国内网络可能失败；可先用 `DRAFTING=off` 跑通，或经 hf-mirror 预置到数据目录。本次下载顺利。
4. **首次启动慢**。Windows 绑定挂载下要哈希并复制 20.5GB，约 19 分钟；数据留在 `strata/data` 后重启约 9 分钟。
5. **Docker Desktop 已知崩溃**。`sailor-ingest.sock` 残留会导致后端启动即崩（"The file cannot be accessed by the system"）。处理：结束 Docker 进程，重命名 `%LOCALAPPDATA%\Docker\run` 与 `%LOCALAPPDATA%\docker-secrets-engine`，再启动。
6. **视觉要求 mmproj 与分片同目录**。放错位置不会报启动错误，只会在请求图片时提示 "started without the vision encoder"；见 3.5 节。

## 8. 还可以做什么

| 方向 | 预期 | 代价 |
|---|---|---|
| chain-tuned MTP（社区微调，497MB） | +20% 左右 decode，零显存 | 从 HF 拉取并替换 `mtp/rt` |
| 1M 上下文 + KV q4_0/int8 | 看专家缓存与 KV 的平衡 | 重启约 9 分钟，需实测 |
| `TUNE=quick/thorough` | 未知，可能小幅提升 | 首次启动更久 |
| 更大上下文下的 KV 精度对比 | 质量/速度折中 | 每档重启约 9 分钟 |

## 9. 参考

- Strata 仓库与文档：<https://github.com/Niko1221/Strata>
- 容器镜像：`ghcr.io/niko1221/strata:0.2.29-cuda13`
- 知乎实测（同卡同模型，314GB 内存 + 双 EPYC）：见 `.research/zhihu_article.txt`
- 本项目 llama.cpp 路线与完整对比：[README](../README.md)、[性能测算](performance.md)、[测速方法](benchmarks.md)
