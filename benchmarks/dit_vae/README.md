# Qwen-Image 在 Ascend 910B 上的 DiT/VAE 实验

从仓库根目录运行，服务端和客户端同机。工具只记录实际 HTTP 响应、设备读数和解码调用。默认使用 1024×1024、30 步、每请求一张、种子 42、TP=1、每个 DiT 组一个活动请求、eager 和普通 StepScheduler。没有启用 LSF、RiskGuard 或抢占策略。

## 环境和预检

1. 使用 Linux 单机 8 张 910B。恢复与本分支 vLLM-Omni 0.20.0 配套的 vLLM、vllm-ascend、PyTorch、TorchNPU、CANN 和驱动，加载本机 CANN 环境。容器要能访问分配的设备、驱动库、npu-smi 和足够的 /dev/shm。参见[仓库安装说明](../../docs/getting_started/installation/npu.md)和[CPU 中转验证说明](../../examples/offline_inference/text_to_image/vae_disaggregation_p0.md)。分离部署通过 CPU 传输潜变量，无需 TorchNPU 跨卡 IPC 支持。升级后重启全部服务和 Worker，使用新目录记录本次实验。
2. 在已配置的昇腾环境内安装当前检出。使用同一份 Qwen-Image 模型目录，包含 transformer、text_encoder、tokenizer、scheduler、vae 及配置。固定模型版本，记录实际 checkpoint 和硬件环境。INT8 默认走未量化权重加载后的在线量化路径。预量化检查点需另行确认格式。
3. 确认设备独占，停止自己之前启动的服务。不要清理其他任务。使用英文输出的 npu-smi，确认每张 910B 的物理编号对应可见设备列表。避免将设备重编号的容器读数直接当作宿主机读数。

```bash
export VLLM_OMNI_TARGET_DEVICE=npu
python -m pip install -e . --no-build-isolation
python -m pip install PyYAML httpx
export MODEL=/path/to/Qwen-Image
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export VLLM_WORKER_MULTIPROC_METHOD=spawn
D=benchmarks/dit_vae
OUT="$D/results/ascend-01"
git rev-parse HEAD
npu-smi info
python -c 'import torch, torch_npu, vllm, vllm_omni; print(vllm_omni.__file__, torch.__version__, torch_npu.__version__, torch.npu.device_count())'
bash "$D/run_experiments.sh" --dry-run --output-dir "$OUT"
```

CPU 预检仅需 Python、PyYAML、httpx 和 pytest。涉及张量的测试还需要 PyTorch。Windows 可直接用 Python 入口。dry-run 打印命令、各模式的 stage、设备映射、实验清单和请求总数，不启动服务、不创建输出目录。

```bash
python benchmarks/dit_vae/run_experiments.py --dry-run
python -m pytest --confcutdir=tests/benchmarks -q tests/benchmarks/test_dit_vae.py tests/benchmarks/test_dit_vae_experiments.py
```

## 首次上机

先在已分配的卡上检查两卡间的 CPU 中转、固定潜变量解码一致性和小规模真实请求。以下命令使用独立输出目录，短测数据不要混入论文实验。

```bash
S=examples/offline_inference/text_to_image/vae_disaggregation_smoke.py
python "$S" --mode ipc --dit-device 0 --vae-device 1
python "$S" --mode decode --model "$MODEL" --vae-device 1 --height 512 --width 512
python "$S" --mode overlap --model "$MODEL" --quantization int8 --dit-groups 2 --vae-device 2 \
  --requests 4 --steps 3 --vae-batch-size 4 --vae-max-wait-ms 5
bash "$D/run_experiments.sh" --experiment e2e --modes baseline-2 2d1v \
  --concurrency 2 --warmup 2 --requests 4 --repeats 1 --steps 3 --output-dir "$D/results/smoke"
bash "$D/run_experiments.sh" --experiment micro --batch-sizes 1 2 --micro-warmup 1 \
  --iterations 2 --output-dir "$D/results/micro-check"
```

检查上面小规模测试中每组的 Worker PID、设备、INT8 张量计数、VAE dtype、输出数量和请求 ID。若短测过短导致无完整 HBM 快照，可缩短采样间隔或仅在连通测试加 `--no-memory`。确认卡上可以装下单个完整模型，再扩展到 8 卡。

## 连续切换部署与退出检查

在仓库根目录设置好上文的 MODEL、D 和可见设备后，先让三卡连续切换三种部署。使用新的输出目录。每种部署只启动一次服务。短测保留 HBM 监测，便于检查退出后的资源回收。

```bash
SHORT="$D/results/switch-$(date +%Y%m%d-%H%M%S)"
bash "$D/run_experiments.sh" --experiment e2e --devices 0,1,2 \
  --modes baseline-2 2d1v baseline-3 --tp 1 --quantization int8 \
  --concurrency 4 --warmup 3 --requests 6 --repeats 1 --steps 3 \
  --height 1024 --width 1024 --sample-interval 0.5 --output-dir "$SHORT"
cat "$SHORT"/metadata/*/*/lifecycle.json
grep -En 'OOB POKE|recovery-task|cumem allocator|out of memory' "$SHORT"/metadata/*/*/server.log
```

三轮均须成功，三个 lifecycle.json 均应为 `released`，`remaining` 应为空。若出现 `escalations`，先检查对应 server.log 中的退出路径。核对 workers.json 中的可见设备与 PID，另用 npu-smi 确认容器与宿主机设备编号。验收后再用新目录跑八卡。

每个部署的 metadata 子目录保存 before-start.log、after-stop.log、异常时的 on-error.log 以及 lifecycle.json。退出时先向服务主进程请求结束，再检查本次创建的 Linux 会话，必要时向仍属于该会话的进程组发送 SIGTERM 和 SIGKILL。已知 Worker 如果离开本会话，只报告并阻止下一部署。不会按设备表或进程名清理其他任务。

在线实验默认用启动前各参与卡的 HBM 读数作基线。退出后最多等待约 30 秒，若任一卡仍高出 1024 MiB 以上则停止切换。这是诊断容差，不能据此判定泄漏。使用 `--no-memory` 时仍检查进程。相同代码及实验条件下，`--resume` 会先复查同一输出目录中未确认释放的会话，只读检查历史 PID。

启动失败时查看 worker-*.jsonl 中的 startup 事件。比较 local_device、visible、current_device、加载前后的设备可用字节和当前进程 PyTorch 分配及预留峰值。结合 npu-smi 的进程表区分既有占用、重复绑卡和加载期峰值。进程分配峰值与设备级已用 HBM 的时间点和统计范围不同，不能直接相减当作泄漏量。

## 一键运行与压缩规模

```bash
bash "$D/run_experiments.sh" --experiment all --output-dir "$OUT"
```

| 模式 | 拓扑（默认 TP=1） | 并发 | 用途 |
|---|---|---|---|
| baseline-7 | 0～6 各一个完整副本，7 空闲 | 4、8、16、32 | 同 DiT 数量 |
| baseline-8 | 0～7 各一个完整副本 | 4、8、16、32 | 同总卡数 |
| 7d1v | 0～6 各一个 DiT，7 共享 VAE，B≤4，等待预算 5 ms | 4、8、16、32 | 端到端和动态组批 |
| 7d1v-nobatch | 同一分离拓扑，B=1，0 ms | 16、32 | 消融 |

- 共 14 组，每组 2 轮，每轮 8 次预热、56 次正式请求，共 1,792 个在线请求，含预热。显存监测与在线实验共用，消融复用 7d1v 已有轮次。同一模式只加载一次模型，重复轮次分别预热、计时和排空，共享常驻服务。独立冷启动需分别启动新实验目录。
- 单卡微基准另计。B 为 1、2、3、4、6、8。每种方式预热 3 次、正式计时 10 次，另有不计时的正确性校验。
- 机时有限可加 `--requests 40 --repeats 1`，保留四档并发时共 672 个在线请求。每轮请求数不得小于最大并发。短测有启动和排空效应，尤其并发 32。单轮没有轮间标准差，少样本 p99 只作描述性统计。
- 如需恢复大样本规模，加 `--requests 112 --warmup 8 --repeats 3 --micro-warmup 10 --iterations 50`。变更工况用新目录。
- 通用参数包括 `--devices 0,1,2,3,4,5,6,7`、`--tp`、`--max-num-seqs`、`--quantization int8|none`、`--dtype bfloat16|float16`、`--width`、`--height`、`--steps`、`--seed`、`--vae-batch-size`、`--vae-max-wait-ms`、`--sample-interval`（秒）、`--port`、`--timeout` 和 `--ready-timeout`。NoBatch 始终固定 B=1、0 ms。`--images-per-request` 默认为 1，可按接口设置为 1～10。VAE 上限按请求数计，实际批次大小按图片数计。论文四组均保持每请求一张。
- 设备按可见掩码顺序分配。耦合 N 组需要 N×TP 张卡，分离需要 N×TP+1，VAE 的逻辑设备为 N×TP。显存不足时显式更换拓扑，例如 `--experiment e2e --tp 2 --modes baseline-3 baseline-4 3d1v`。不能按原来 7 组的实验解释。

## 分项运行、恢复与汇总

以下示例可替代一键命令。先做吞吐实验，后续两项复用同目录中的成功轮次。单独运行某项时可用新的输出目录并省去 `--resume`。

```bash
bash "$D/run_experiments.sh" --experiment e2e --output-dir "$OUT"
bash "$D/run_experiments.sh" --experiment memory --resume --output-dir "$OUT"
bash "$D/run_experiments.sh" --experiment ablation --resume --output-dir "$OUT"
bash "$D/run_experiments.sh" --experiment micro --device 0 --resume --output-dir "$OUT"
python "$D/summarize_results.py" "$OUT"
```

只跑一个在线工况、仅补无组批对照或独立执行微基准的命令如下。微基准的 `--device` 为可见列表中的逻辑编号。

```bash
bash "$D/run_experiments.sh" --experiment e2e --modes baseline-7 --concurrency 16 --repeats 1 --output-dir "$D/results/c16"
bash "$D/run_experiments.sh" --experiment ablation --modes 7d1v-nobatch --resume --output-dir "$OUT"
python "$D/benchmark_vae_batch.py" --device 0 --batch-sizes 1 2 3 4 6 8 --output-dir "$D/results/micro-only"
```

服务退出或某轮失败时停止后续调度。修复环境后，在原命令加 `--resume`。工具按配置和版本检查完成状态，跳过成功轮次，旧失败轮次保留，重试写入带 `_attempt02` 等后缀的目录。修改模型、代码、精度或主要实验条件后换新目录。相同路径下直接替换权重不能靠配置检查识别。一次只允许一个执行器写入同一结果根目录。

## 手动启动和独立客户端

以下四条服务命令每次选一条。设置 `DIT_VAE_METRICS_DIR` 为单次服务专属目录可开启实验记录和响应 ID，手动启动时默认关闭。统一执行器自动启用，手动模式不执行自动校验与关联汇总。

```bash
bash "$D/start_server.sh" --dry-run 7d1v
bash "$D/start_server.sh" baseline-7
bash "$D/start_server.sh" baseline-8
bash "$D/start_server.sh" 7d1v
bash "$D/start_server.sh" 7d1v-nobatch
```

另一终端使用相同 MODEL。可单独保留传统 npu-smi 文本日志。

```bash
curl -f http://127.0.0.1:8000/health
python benchmarks/dit_vae/benchmark.py --concurrency 16 --requests 56 --warmup 8 --steps 30 --output-dir results/manual
bash benchmarks/dit_vae/collect_memory.sh 1 > memory.log
```

## 实现与计量口径

- 耦合部署由同一 API 入口的 StagePool 轮询完整副本。分离部署由 MultiprocDiffusionExecutor 启动多个独立组和一个 VAE 进程。ModelRunner 与对应 DiT Worker 在同一进程。组内 rank 0 把潜变量同步复制到 CPU，以原始字节、形状、精度和请求元数据提交到共享队列。提交后 DiT 可以接收下一请求，原请求在 Engine 中保持 DECODING，收到对应结果后才完成。VAE 收批后把各潜变量复制到本卡，再拼接、解码和拆分。1024×1024 的单图 BF16 潜变量为 512 KiB，队列积压会增加主机内存占用。DiTGroupRouter 在最低负载的组间轮转，同一请求保持原组。
- Qwen-Image 的量化配置传给 transformer 的支持层，VAE 不参与 INT8 量化。分离模式的 DiT 只读 VAE 配置。独立 VAE 加载 vae 子目录。两条路径显式指定 VAE dtype，关闭 slicing 和 tiling。启动时核对各进程设备与角色、DiT 参数是否含 INT8、VAE dtype。INT8 张量计数不能证明每层实际使用何种算子。审查量化跳过层、算子和精度仍需上机。
- HTTP 客户端预热后发起固定数量的异步请求流，每完成一个立即补一个，耗尽请求后排空。并发为在途上限。各模式按相同索引生成相同的短提示词和采样参数。客户端检查返回数量和每条 b64_json 非空。计时包含客户端提交、排队、推理、解码、服务器图片编码、响应下载与 JSON 解析。总吞吐为成功图片数除以该轮完整墙钟时长。延迟分位数只统计成功请求，失败保留错误和耗时。
- 服务端生成的请求 ID 由响应头回传。按正式请求 ID 精确选择 admission 和批次，排除 dummy、预热与其他轮次。批次键为本轮内的 Worker PID 和 vae_batch_id，混入其他请求、缺漏、重复或批次越界会报错。每个实际解码只写一次。平均批次为图片数除以调用次数。多请求批次比例按批次计，参与组批的请求比例按请求计。
- `latent_transport` 在分离模式为 `cpu`，耦合模式为 `inline`。`source_cpu_pack_ms` 记录 DiT 端等待源数据就绪、复制到 CPU 和打包的总耗时。`submit_to_receive_ms` 从提交标记到 VAE 取出任务，包含队列传输及积压。`input_copy_ms` 覆盖 CPU 数据恢复和上传到 VAE 卡。三项按请求 ID 顺序记录。旧版 `source_export_ms` 已移除。
- VAE 的 `batch_start_time`、`batch_end_time` 使用同机 monotonic 纳秒，记录已准备输入到解码结束同步的区间。`queue_wait_time_ms` 从提交标记到收批结束，`batch_formation_wait_ms` 从首个任务取出到收批结束。两项与提交到接收的时间有重叠，不能简单相加。5 ms 预算从 CPU 打包完成、即将入队时开始，限制主动等待。VAE 忙时队列等待可更长。
- npu-smi 默认每秒读取一轮 910B 的 HBM-Usage(MB)，按驱动二进制容量记录为 MiB。预热排空后单独采 idle 快照。benchmark 仅使用起止均位于正式窗口内的完整读数。system 为同轮参与设备之和，dit_mean 是同轮 DiT 所在卡平均值。峰值均为采样峰值，可能遗漏短时尖峰。微基准的 peak_memory_mib 为 TorchNPU 进程内分配峰值，不能与设备 HBM 或预留内存相加。
- 微基准复用 VAEWorkerProc 加载、解包、归一化与 decode_prepared。输入提前放在设备上。一次同步计时包含 B 次串行单样本调用或一次 B 样本调用。计时外校验有限值、形状、逐索引误差及实际 decoder 收到的批维，误差阈值用 `--atol` 和 `--rtol` 设置，默认均为 0.05。记录 OOM 后尝试后续批次。速度比使用直接测得的两种总时长的均值之比。

## 数据位置

| 相对目录 | 文件与用途 |
|---|---|
| metadata/每次执行/ | plan.json、environment.json、npu-smi.log、Git 版本、代码摘要、依赖版本、启动前设备信息 |
| metadata/每次执行/模式/ | 完整 server.log、stage.yaml、workers.json、worker-*.jsonl、退出后 after-stop.log |
| 模式/c16/run_01/ | config.json、identity.json、status.json、warmup.jsonl、metrics.json、requests.jsonl、worker_counts.json、当前轮次 server.log，失败时查看 error.log |
| 同一轮次目录 | 开启监测时的 memory.log、memory.jsonl、memory_summary.jsonl，分离部署的 vae_batches.jsonl |
| vae-microbenchmark/ | config.json、checks.json、vae_batch_raw.csv、vae_batch_summary.csv |
| summary/ | e2e_summary.csv、e2e_requests.csv、memory_raw.csv、memory_summary.csv、vae_batches_raw.csv、vae_batches_summary.csv、ablation_summary.csv 以及微基准两表 |
| summary/*_repeats.csv | 端到端、显存、VAE 的轮间均值和样本标准差，另列成功重复数、失败或中断次数 |

汇总 CSV 使用 UTF-8 BOM。status 区分成功、失败和中断，只用成功轮次计算轮间统计，不按性能筛选。微基准每个 B 分 serial 和 batched 两行，配对列相同，吞吐单位均为图/秒。单独微基准先查看 trial_status（统一入口）和两行 status。没有完整数据的指标留空。num_vae_workers 仅统计独立进程，耦合模式为 0。端到端主表比较时选择前三种模式，消融按相同并发和 repeat_id 对照两种分离模式。显存主比较筛选并发 16，查看 idle 与 benchmark 两个阶段。

## 排障与上机验收

- 服务启动失败，先看 metadata 下的 server.log、环境、可见卡与端口。自动模式仅绑定 127.0.0.1，默认 PORT=8000。STAGE_INIT_TIMEOUT 和 INIT_TIMEOUT 分别默认 900 和 1800 秒。另有执行器自身的 Worker 初始化超时，检查权重读取、HCCL 和设备互联。
- 传输失败时先跑两卡 `--mode ipc`。此命令验证 CPU 中转。确认 `latent_transport` 为 `cpu`，核对源卡与 VAE 卡编号、进程版本、主机内存和队列积压。真实长时间运行还需观察在途潜变量释放、共享内存和退出后的残留进程。自动模式只向自己创建的服务进程及进程组发信号。可用 Ctrl+C 退出。不要按进程名批量终止。
- 分配或批次校验失败时比对原始请求、worker-*.jsonl 和 worker_counts.json。确认启动了当前源码且端口没有其他流量。实际 B=1 也要保留。使用 smoke 的 overlap 模式和时间线核对下一次去噪是否早于上一请求解码完成。
- HBM 解析失败时查看 memory.log，确认设备编号和最后一列 HBM-Usage 格式，排除其他进程占用。不能用 Memory-Usage 或模型估计值补缺。运行中检查请求超时、失败、客户端 CPU 与网络饱和、各卡使用率。首次完整实验前检查真实 1024 分辨率下的单卡容量、VAE 大批 OOM 行为及批量输出误差。
