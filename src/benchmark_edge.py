"""Benchmark one exported tile filter on this machine.

Usage (from the repo root):
    python src/benchmark_edge.py --model R4_mnv3s_4b_fp32 --threads 1
    python src/benchmark_edge.py --model R4_mnv3s_4b_fp32 --provider trt-fp16     # Jetson GPU

Reads bench_pack/tiles.npz, bench_pack/<run>.npz and bench_pack/<model>.onnx.
Appends one JSON line to results/edge_bench.jsonl. Needs only numpy and onnxruntime.
"""
import argparse, json, os, platform, resource, sys, time
import numpy as np
import onnxruntime as ort

p = argparse.ArgumentParser()
p.add_argument("--model", required=True)                  # e.g. R5_effl0_13b_int8
p.add_argument("--threads", type=int, default=1)           # CPU threads ONNX Runtime may use
p.add_argument("--warmup", type=int, default=20)
p.add_argument("--runs", type=int, default=200)            # timed runs, model only
p.add_argument("--full-runs", type=int, default=50)        # timed runs, raw tile -> decision
p.add_argument("--pack", default="bench_pack")
p.add_argument("--device", default=platform.node())        # a label for this machine
p.add_argument("--provider", default="cpu", choices=["cpu", "cuda", "trt", "trt-fp16"])
a = p.parse_args()

# Where ONNX Runtime runs the model. "trt" = TensorRT (needs onnxruntime-gpu built with TensorRT, e.g. on a Jetson);
# "trt-fp16" also lets TensorRT use FP16. Engines are cached, so only the first run of a model builds one (minutes).
TRT = {"trt_engine_cache_enable": True, "trt_engine_cache_path": "trt_cache"}
PROVIDERS = {
    "cpu": ["CPUExecutionProvider"],
    "cuda": ["CUDAExecutionProvider", "CPUExecutionProvider"],
    "trt": [("TensorrtExecutionProvider", TRT), "CUDAExecutionProvider", "CPUExecutionProvider"],
    "trt-fp16": [("TensorrtExecutionProvider", {**TRT, "trt_fp16_enable": True}),
                 "CUDAExecutionProvider", "CPUExecutionProvider"],
}


def peak_mb():
    """Peak memory of this process so far (MB)."""
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return r / 1e6 if sys.platform == "darwin" else r / 1024   # macOS reports bytes, Linux KB


run, prec = a.model.rsplit("_", 1)                          # "R5_effl0_13b_int8" -> run, "int8"
tiles = np.load(f"{a.pack}/tiles.npz")
meta = np.load(f"{a.pack}/{run}.npz")
raw, valid = tiles["raw"], tiles["valid"]                   # (N, 13, H, W) as cached; (N, H, W) bool
bands, scale, offset = meta["bands"], meta["scale"], meta["offset"]
score_kind, t = str(meta["score"]), float(meta["t"])
expected = meta[f"score_{prec}"]                            # scores this file gave on Kaggle

mem_before = peak_mb()
so = ort.SessionOptions()
so.intra_op_num_threads = a.threads
so.inter_op_num_threads = 1
sess = ort.InferenceSession(f"{a.pack}/{a.model}.onnx", so, providers=PROVIDERS[a.provider])
used = sess.get_providers()[0]                              # what ONNX Runtime actually picked
if a.provider != "cpu" and used == "CPUExecutionProvider":
    print("WARNING: asked for", a.provider, "but ONNX Runtime fell back to the CPU")
name = sess.get_inputs()[0].name


def prepare(tile):
    """Raw tile -> model input: pick the model's bands, then the per-band normalization."""
    x = tile[bands].astype(np.float32) * scale[:, None, None] + offset[:, None, None]
    return x[None]


def decide(z, v):
    """Logits (1, 4, H, W) -> (tile score, keep?). Same rule as Days 6-9."""
    z = z[0]
    n = max(int(v.sum()), 1)
    if score_kind == "hard":
        s = float(((z.argmax(0) == 0) & v).sum() / n)                 # share of pixels called clear
    else:
        e = np.exp(z - z.max(0, keepdims=True))
        s = float((e[0] / e.sum(0) * v).sum() / n)                    # mean clear probability
    return s, s >= t


# 1. Same decisions as on Kaggle? (raw tile -> decision, the full on-board path)
scores = np.array([decide(sess.run(None, {name: prepare(r)})[0], v)[0] for r, v in zip(raw, valid)])
same = int(((scores >= t) == (expected >= t)).sum())

# 2. Timing. Inputs are prepared once for the model-only timing.
xs = [prepare(r) for r in raw]
for i in range(a.warmup):
    sess.run(None, {name: xs[i % len(xs)]})
model_ms = []
for i in range(a.runs):
    t0 = time.perf_counter()
    sess.run(None, {name: xs[i % len(xs)]})
    model_ms.append((time.perf_counter() - t0) * 1000)
full_ms = []
for i in range(a.full_runs):
    k = i % len(raw)
    t0 = time.perf_counter()
    decide(sess.run(None, {name: prepare(raw[k])})[0], valid[k])
    full_ms.append((time.perf_counter() - t0) * 1000)

out = {
    "device": a.device, "machine": platform.machine(), "processor": platform.processor() or platform.machine(),
    "cpu_count": os.cpu_count(), "onnxruntime": ort.__version__, "model": a.model, "threads": a.threads,
    "provider": used.replace("ExecutionProvider", "") + ("-fp16" if a.provider == "trt-fp16" else ""),
    "file_MB": round(os.path.getsize(f"{a.pack}/{a.model}.onnx") / 1e6, 2),
    "model_median_ms": round(float(np.median(model_ms)), 1), "model_p95_ms": round(float(np.percentile(model_ms, 95)), 1),
    "full_median_ms": round(float(np.median(full_ms)), 1),
    "peak_mem_MB": round(peak_mb() - mem_before, 1),
    "same_decisions": f"{same}/{len(raw)}", "max_score_diff": round(float(np.abs(scores - expected).max()), 6),
}
os.makedirs("results", exist_ok=True)
with open("results/edge_bench.jsonl", "a") as f:
    f.write(json.dumps(out) + "\n")
print(json.dumps(out, indent=1))