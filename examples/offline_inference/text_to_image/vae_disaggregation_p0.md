# DiT/VAE disaggregation: P0 verification on Ascend

Run from the repository root using the installed vLLM-Omni Ascend environment.
The [online launcher and benchmark](../../../benchmarks/dit_vae/README.md) use the same executor.
The executor owns the DiT and VAE workers. `num_gpus` counts the ranks in
one DiT group. `vae_device` indexes the stage's visible devices.
For explicit stage YAML, include both DiT and VAE cards in
`runtime.devices`; the two default configuration factories now include the VAE.

First record `npu-smi info`, the installed HDK/CANN versions and the Git commit.
The script reports Torch/TorchNPU versions, visibility and `latent_transport=cpu`.
Restart all workers after upgrading. The CPU queue format replaces the old
device descriptors and does not require TorchNPU peer IPC support.

## 1. CPU transfer, two spawned processes and two NPUs

```bash
export ASCEND_RT_VISIBLE_DEVICES=0,1
python examples/offline_inference/text_to_image/vae_disaggregation_smoke.py --mode ipc --height 1024 --width 1024
```

Both workers should report `ok: true`. The existing `--mode ipc` command now
checks the CPU path. The sender stages a detached, contiguous CPU snapshot
and sends its raw bytes, shape, dtype and request metadata through the same
queue format as serving. The receiver checks the device copy bit-for-bit.
At 1024 × 1024 the packed BF16 payload contains 524288 bytes per image.
The sender does not wait for an acknowledgment from the receiving NPU.

## 2. Fixed-latent decode parity, VAE weights only

```bash
python examples/offline_inference/text_to_image/vae_disaggregation_smoke.py \
  --mode decode --model /path/to/Qwen-Image-2512 --height 512 --width 512
```

Check CPU transfer equality and decode parity. This invokes the original
`QwenImagePipeline._decode_latents` as reference, sharing the same VAE weights,
dtype, slicing and tiling settings. It isolates the transfer/decode contract and
does not load a full DiT or validate denoising quality. Report the measured
maximum error and the supplied tolerances; defaults are `rtol=atol=1e-3`.

## 3. Real Engine, DECODING completion and overlap traces

```bash
python examples/offline_inference/text_to_image/vae_disaggregation_smoke.py \
  --mode overlap --model /path/to/Qwen-Image-2512 \
  --dit-devices 1 --vae-device 1 --requests 3 --steps 20 \
  --trace-dir ./p0_traces 2>&1 | tee p0_overlap.log
```

This runs the actual Engine/Scheduler/Executor/Worker/Runner/Pipeline chain,
including the constructor warmup. All requests must return decoded tensors and
leave no pending Futures or DECODING states. The script timeout applies to
request execution; external startup/job timeouts should also cover model load
and warmup. A single DiT NPU must have enough memory for the model. If DiT needs
two cards, expose three and use `--dit-devices 2 --vae-device 2`.

`--trace-dir` enables the existing platform profiler for DiT and an independent
profiler in the VAE process. VAE tracing includes warmup and stops on shutdown.
Compare device execution intervals across ranks, not merely host log ordering.
`DENOISE_BEGIN/END`, `VAE_SUBMIT/RECEIVE`, `VAE_LOCAL_COPY_END` and
`VAE_DECODE_BEGIN/END` contain same-host monotonic timestamps. A positive device
overlap between A's VAE decode and B's DiT work establishes pipeline overlap;
the script does not claim overlap just because all requests completed.

The producer waits for device-to-host staging before submission. The 5 ms
budget (when configured) begins just before Queue.put, so queue transport
and backlog can consume the available wait. VAE uploads each input to its
own device after collection. Outputs, including small tensors below the
shared-memory threshold, return on CPU. Packing errors and malformed
payloads fail the corresponding request. Process death follows
the executor's existing failure path. Live-but-stalled worker recovery,
cancellation of queued VAE tasks and production backpressure remain outside
this check.

## 4. Independent INT8 DiT groups sharing one VAE

```bash
ASCEND_RT_VISIBLE_DEVICES=0,1,2 \
python examples/offline_inference/text_to_image/vae_disaggregation_smoke.py \
  --mode overlap --model /path/to/Qwen-Image --quantization int8 \
  --dit-devices 1 --dit-groups 2 --vae-device 2 --vae-batch-size 2 \
  --vae-max-wait-ms 5 --height 512 --width 512 --steps 5 --requests 4
```

`--dit-devices` is TP per group. `--quantization int8` only applies to
`overlap` and leaves the VAE dtype unchanged. Omit it for the original
unquantized path on BF16 weights. Check `groups`, `batch_sizes` and
`shared_full_batch` in the output. Add `--require-shared-batch` only when
testing that a full batch actually mixed requests from different groups.
A short wait can legitimately produce singleton batches.

## CPU contract and regression tests

```bash
python -m pytest --confcutdir=tests/diffusion tests/diffusion/test_vae_ipc.py
# With full project dependencies
python -m pytest tests/diffusion/test_diffusion_step_pipeline.py \
  tests/diffusion/test_diffusion_scheduler.py tests/diffusion/test_vae_disaggregation.py -m cpu
```
