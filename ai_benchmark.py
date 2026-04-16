"""
AI laptop benchmark.

Measures throughput on workloads representative of AI inference/training:
  - CPU matmul (fp32, fp64)
  - Memory bandwidth (STREAM-ish copy)
  - GPU matmul (fp32, fp16, bf16) if CUDA/MPS is available
  - Small transformer forward pass

Run:  python ai_benchmark.py
"""

import platform
import time
import statistics
import sys

import numpy as np

try:
    import torch
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False


def _tflops(flops: float, seconds: float) -> float:
    return flops / seconds / 1e12


def _time_it(fn, warmup: int = 2, iters: int = 5, sync=None):
    for _ in range(warmup):
        fn()
        if sync:
            sync()
    times = []
    for _ in range(iters):
        t0 = time.perf_counter()
        fn()
        if sync:
            sync()
        times.append(time.perf_counter() - t0)
    return min(times), statistics.median(times)


def system_info():
    print("=" * 60)
    print("System")
    print("=" * 60)
    print(f"  Platform : {platform.platform()}")
    print(f"  Processor: {platform.processor()}")
    print(f"  Python   : {sys.version.split()[0]}")
    print(f"  NumPy    : {np.__version__}")
    if HAS_TORCH:
        print(f"  PyTorch  : {torch.__version__}")
        if torch.cuda.is_available():
            print(f"  CUDA GPU : {torch.cuda.get_device_name(0)}")
        elif getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            print("  GPU      : Apple MPS")
        else:
            print("  GPU      : (none detected)")
    else:
        print("  PyTorch  : not installed  (pip install torch for GPU tests)")
    print()


def bench_cpu_matmul(n: int = 2048):
    print("=" * 60)
    print(f"CPU matmul  ({n}x{n})")
    print("=" * 60)
    flops = 2.0 * n ** 3
    for dtype, label in [(np.float32, "fp32"), (np.float64, "fp64")]:
        a = np.random.rand(n, n).astype(dtype)
        b = np.random.rand(n, n).astype(dtype)
        best, _ = _time_it(lambda: np.dot(a, b))
        print(f"  {label}: {_tflops(flops, best):6.3f} TFLOPS   ({best * 1000:7.1f} ms)")
    print()


def bench_memory_bandwidth(size_mb: int = 512):
    print("=" * 60)
    print(f"Memory bandwidth  ({size_mb} MB)")
    print("=" * 60)
    n = size_mb * 1024 * 1024 // 8
    a = np.random.rand(n)
    b = np.empty_like(a)
    best, _ = _time_it(lambda: np.copyto(b, a))
    bytes_moved = 2 * a.nbytes
    print(f"  copy : {bytes_moved / best / 1e9:6.1f} GB/s")
    best, _ = _time_it(lambda: np.add(a, a, out=b))
    print(f"  add  : {bytes_moved / best / 1e9:6.1f} GB/s")
    print()


def _pick_gpu_device():
    if not HAS_TORCH:
        return None
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return None


def bench_gpu_matmul(device, n: int = 4096):
    print("=" * 60)
    print(f"GPU matmul  ({n}x{n}) on {device}")
    print("=" * 60)
    flops = 2.0 * n ** 3
    sync = torch.cuda.synchronize if device.type == "cuda" else (lambda: None)

    dtypes = [(torch.float32, "fp32"), (torch.float16, "fp16")]
    if device.type == "cuda" and torch.cuda.is_bf16_supported():
        dtypes.append((torch.bfloat16, "bf16"))

    for dtype, label in dtypes:
        try:
            a = torch.randn(n, n, device=device, dtype=dtype)
            b = torch.randn(n, n, device=device, dtype=dtype)
            best, _ = _time_it(lambda: torch.matmul(a, b), sync=sync)
            print(f"  {label}: {_tflops(flops, best):7.2f} TFLOPS   ({best * 1000:7.1f} ms)")
        except RuntimeError as e:
            print(f"  {label}: skipped ({e})")
    print()


def bench_transformer(device, seq_len: int = 512, d_model: int = 768,
                      n_heads: int = 12, n_layers: int = 12, batch: int = 1):
    print("=" * 60)
    print(f"Transformer forward  (L={n_layers}, d={d_model}, seq={seq_len}) on {device}")
    print("=" * 60)
    layer = torch.nn.TransformerEncoderLayer(
        d_model=d_model, nhead=n_heads, dim_feedforward=4 * d_model,
        batch_first=True, activation="gelu",
    )
    model = torch.nn.TransformerEncoder(layer, num_layers=n_layers).to(device).eval()
    x = torch.randn(batch, seq_len, d_model, device=device)
    sync = torch.cuda.synchronize if device.type == "cuda" else (lambda: None)

    def run():
        with torch.inference_mode():
            model(x)

    best, median = _time_it(run, warmup=3, iters=10, sync=sync)
    tokens = batch * seq_len
    print(f"  best   : {best * 1000:7.1f} ms   ({tokens / best:8.0f} tokens/s)")
    print(f"  median : {median * 1000:7.1f} ms   ({tokens / median:8.0f} tokens/s)")
    print()


def main():
    system_info()
    bench_cpu_matmul()
    bench_memory_bandwidth()

    if HAS_TORCH:
        device = _pick_gpu_device()
        if device is not None:
            bench_gpu_matmul(device)
            bench_transformer(device)
        else:
            print("No GPU detected; running transformer on CPU.\n")
            bench_transformer(torch.device("cpu"), n_layers=4, seq_len=256)
    else:
        print("Install PyTorch to benchmark GPU and transformer workloads:")
        print("  pip install torch")


if __name__ == "__main__":
    main()
