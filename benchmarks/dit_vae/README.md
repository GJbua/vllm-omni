# Qwen-Image DiT/VAE serving on Ascend

Run from the root of the `research/dit-vae-integration` checkout with this
fork installed in the active vLLM-Omni Ascend environment. The server uses
the branch's legacy `--stage-configs-path` loader. The generator needs PyYAML.
The client uses the existing [diffusion benchmark](../diffusion/README.md)
and its dependencies. Use the same model path in both terminals.

## Before reserving a full node

```bash
D=benchmarks/dit_vae
bash "$D/start_server.sh" --dry-run 2d1v
bash "$D/start_server.sh" --dry-run baseline-3
python -m pytest -q tests/benchmarks/test_dit_vae.py
```

Dry runs print YAML without starting vLLM. Tests use CPU and a loopback HTTP
server. On the NPU host, run the
[IPC and offline checks](../../examples/offline_inference/text_to_image/vae_disaggregation_p0.md)
before scaling up. Verify that one DiT fits per card with your model, precision
and target image size. Use `--tp 2` if it needs two NPUs.

## Serve

```bash
export MODEL=/path/to/Qwen-Image
export ASCEND_RT_VISIBLE_DEVICES=0,1,2
D=benchmarks/dit_vae
bash "$D/start_server.sh" 2d1v --vae-batch-size 2 --vae-max-wait-ms 5
```

Check the server log for `VAE_DEVICE_MAP` and `Standalone VAE worker is ready`.
The first command below starts an eight-card split deployment. Stop it before
running the second command on the same host and port.

```bash
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
bash "$D/start_server.sh" 7d1v
# After stopping 7d1v
bash "$D/start_server.sh" baseline-8
```

| Layout | Configuration | NPUs at TP=1 |
| --- | --- | ---: |
| `baseline` | One coupled pipeline | 1 |
| `baseline-N` | N coupled stage replicas behind one API | N |
| `Nd1v` | N independent DiT groups in one engine sharing one VAE | N + 1 |

With TP=T, the split layout uses N × T + 1 NPUs and the coupled layout uses
N × T. The VAE occupies logical index N × T. The generator preserves the
inherited visibility mask and selects the first required devices. Set the mask
to the NPUs assigned to your job. Only one shared VAE is supported.

Both layouts use step execution, eager mode, one active sequence per DiT group
or replica, and INT8 DiT quantization by default. Pass `--quantization none`
for BF16 on a non-quantized checkpoint. Split defaults are a maximum VAE
batch of 4 and 5 ms extra wait. Tune these starting values against measured workloads.
For equal card budgets compare `7d1v` with `baseline-8`. For equal DiT counts
compare it with `baseline-7` and report the extra VAE card.

The launcher prints the effective YAML. Save it with `--dry-run` and the same
arguments for each experiment. Server environment overrides are `HOST`
(127.0.0.1), `PORT` (8000), `STAGE_INIT_TIMEOUT` (900 s) and `INIT_TIMEOUT` (1800 s).

## Benchmark a running server

In another terminal, wait until the server is ready and use a new directory per run.

```bash
export MODEL=/path/to/Qwen-Image
D=benchmarks/dit_vae
curl -fsS http://127.0.0.1:8000/health
python "$D/benchmark.py" --concurrency 2 --requests 4 --warmup 2 \
    --steps 5 --width 512 --height 512 --output-dir results/2d1v-check
```

For a longer run, start the chosen layout first, then use e.g.

```bash
python "$D/benchmark.py" --concurrency 16 --requests 100 --warmup 8 \
    --steps 20 --width 1024 --height 1024 --output-dir results/7d1v-c16-run1
```

The client posts one image per request to `/v1/images/generations`. It uses
synthetic prompts, a fixed seed and bounded concurrency with no arrival-rate
limit. Warmup uses the same step count and is excluded from timed results.
Use `--base-url` to change the server address. The output directory contains
`command.json`, `metrics.json` (successful requests/s and latency in seconds),
and `requests.jsonl` (measured requests in input order, including errors).
A failed measured request makes the wrapper exit nonzero. Check the server
and error log before comparing runs. HTTP timings include response transfer.

## Sample memory

In a separate terminal on the server host, start before the benchmark and stop
with Ctrl+C. The optional interval is an integer number of seconds.

```bash
bash benchmarks/dit_vae/collect_memory.sh 1 > 7d1v-c16-run1.npu.log
```

The raw samples retain UTC timestamps, physical device IDs and driver-specific
column headers. Use the HBM usage column for the allocated cards only. Report
per-DiT, VAE and total usage separately. A sampled maximum can miss short
peaks. Missing API memory counters in the benchmark can appear as zero and
should not be interpreted as measured HBM usage.
