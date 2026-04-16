"""
NPU benchmark via OpenVINO.

Measures throughput on every OpenVINO-visible device (CPU, iGPU, dGPU, NPU) so
you can compare the NPU directly against the other compute units in the laptop.

Workloads:
  - MatMul  (single 2048x2048 x 2048x2048 with a baked-in weight constant)
  - MLP     (stack of MatMul + GELU, transformer-FFN shaped)

Run:  py -3.11 npu_benchmark.py
"""

import time
import statistics

import numpy as np
import openvino as ov
from openvino import opset13 as ops


def build_matmul(m: int, k: int, n: int, dtype=np.float16):
    x = ops.parameter([m, k], dtype=dtype, name="x")
    w = ops.constant(np.random.randn(k, n).astype(dtype) * 0.02, dtype=dtype)
    y = ops.matmul(x, w, transpose_a=False, transpose_b=False)
    return ov.Model([y], [x], "matmul")


def build_mlp(batch: int, seq: int, d: int, depth: int = 6, dtype=np.float16):
    """Transformer-FFN-style stack: (d -> 4d -> d) repeated `depth` times."""
    x = ops.parameter([batch, seq, d], dtype=dtype, name="x")
    h = x
    for _ in range(depth):
        w1 = ops.constant(np.random.randn(d, 4 * d).astype(dtype) * 0.02, dtype=dtype)
        w2 = ops.constant(np.random.randn(4 * d, d).astype(dtype) * 0.02, dtype=dtype)
        h = ops.matmul(h, w1, False, False)
        h = ops.gelu(h, approximation_mode="ERF")
        h = ops.matmul(h, w2, False, False)
    return ov.Model([h], [x], "mlp")


def _time_infer(compiled, x, iters: int = 20, warmup: int = 3):
    req = compiled.create_infer_request()
    for _ in range(warmup):
        req.infer({0: x})
    times = []
    for _ in range(iters):
        t0 = time.perf_counter()
        req.infer({0: x})
        times.append(time.perf_counter() - t0)
    return min(times), statistics.median(times)


def bench_matmul(core, devices, m=2048, k=2048, n=2048):
    print("=" * 72)
    print(f"MatMul  ({m}x{k}) @ ({k}x{n})  fp16")
    print("=" * 72)
    flops = 2.0 * m * k * n
    model = build_matmul(m, k, n, dtype=np.float16)
    x = np.random.randn(m, k).astype(np.float16)
    for dev in devices:
        try:
            t0 = time.perf_counter()
            compiled = core.compile_model(model, dev)
            compile_s = time.perf_counter() - t0
            best, median = _time_infer(compiled, x)
            tflops = flops / best / 1e12
            print(f"  {dev:<7} compile {compile_s:5.1f}s   "
                  f"best {best*1000:7.2f} ms   median {median*1000:7.2f} ms   "
                  f"{tflops:6.2f} TFLOPS")
        except Exception as e:
            print(f"  {dev:<7} skipped: {e}")
    print()


def bench_mlp(core, devices, batch=1, seq=512, d=768, depth=6):
    print("=" * 72)
    print(f"Transformer-FFN stack  (B={batch}, seq={seq}, d={d}, depth={depth})  fp16")
    print("=" * 72)
    # MatMul FLOPs per layer: 2 * B*seq * d * 4d  +  2 * B*seq * 4d * d = 16 * B*seq*d^2
    flops = depth * 16.0 * batch * seq * d * d
    model = build_mlp(batch, seq, d, depth, dtype=np.float16)
    x = np.random.randn(batch, seq, d).astype(np.float16)
    for dev in devices:
        try:
            t0 = time.perf_counter()
            compiled = core.compile_model(model, dev)
            compile_s = time.perf_counter() - t0
            best, median = _time_infer(compiled, x)
            tokens = batch * seq
            tflops = flops / best / 1e12
            print(f"  {dev:<7} compile {compile_s:5.1f}s   "
                  f"best {best*1000:7.2f} ms   {tokens/best:8.0f} tok/s   "
                  f"{tflops:6.2f} TFLOPS")
        except Exception as e:
            print(f"  {dev:<7} skipped: {e}")
    print()


def main():
    core = ov.Core()
    devices = core.available_devices
    print("OpenVINO devices:")
    for d in devices:
        try:
            name = core.get_property(d, "FULL_DEVICE_NAME")
        except Exception:
            name = "?"
        print(f"  {d:<7} {name}")
    print()

    bench_matmul(core, devices)
    bench_mlp(core, devices)


if __name__ == "__main__":
    main()
