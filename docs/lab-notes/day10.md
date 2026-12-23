# Day 10 — On the device: latency, memory and an orbit budget

Dec 26, 2026

By tonight the deployable models have run on a small computer that stands in for the satellite’s, starting from a **raw tile** and ending with a **keep/drop decision**. You know their latency (median and p95), peak memory and file size, you have checked that the device makes the same decisions as Kaggle, and you know whether the filter keeps up with one orbit of imagery under stated assumptions. **Checkpoint:** `src/benchmark_edge.py`, `results/edge_bench.jsonl`, `results/edge_env.txt` and `results/day10_orbit_budget.csv`.

| Block | Time |
| --- | --- |
| Study | 30 min |
| Step 1 — Build the benchmark pack (Kaggle) | 30 min |
| Step 2 — The benchmark script (laptop, VS Code) | 20 min |
| Step 3 — Set up the device | 20 min |
| Step 4 — Run the benchmark | 40–60 min (mostly waiting) |
| Step 5 — Results and the orbit budget | 40 min |
| Checks and lab log | 20 min |

## What goes on the device

After Day 9, three files are worth measuring:

| File | Size | Status |
| --- | --- | --- |
| `R4_mnv3s_4b_fp32.onnx` | 14.4 MB | Lead model: 99.3% useful tiles kept on test; decisions identical to PyTorch |
| `R5_effl0_13b_fp32.onnx` | 20.8 MB | 13-band comparison (93.2% on test) |
| `R5_effl0_13b_int8.onnx` | 5.65 MB | Passes INT8 checks: −0.4 mIoU, 1 decision changed on test |

R4 FP16 (NaN) and R4 INT8 (collapse) are not measured; both failures are reported as findings.

**Which device?** Use the best you have; the plan’s order is:

- **Raspberry Pi 5** (ARM CPU): the main path. Everything below is written for it.
- **Laptop CPU limited to 1 thread:** the fallback if you have no Pi. Present it as a constrained compute budget, not as satellite hardware.
- **NVIDIA Jetson Orin Nano:** if you can borrow one. Same steps, plus the Jetson notes in Step 4.

## Rules for today

1. **Same files, same thresholds.** Nothing is retrained, re-quantized or re-tuned. The device only measures.
2. **Check decisions on the device first.** A fast model that decides differently is not the same model. The script checks this before it times anything.
3. **Record the conditions.** Latency means little without the device, thread count, software versions and temperature. They go in `results/edge_env.txt`.
4. **State every assumption in the orbit budget.** It depends on swath, resolution and imaging time; these are illustrative numbers, not STAR.VISION’s.

## Study (30 min)

**1. Latency, not throughput.** On board, tiles arrive one at a time, so the plan measures batch size 1. Report the **median** (typical tile) and the **p95** (the slow tiles: 1 in 20 is slower). A real-time system must budget for the slow ones.

**2. Warm-up.** The first runs are slow: memory gets allocated, caches fill and kernels are chosen. The plan does 20 warm-up runs, then 200 timed ones.

**3. Model time vs. the full step.** The model is not the whole job. On board, each tile must be cut to the right bands, normalized, run through the model, turned into a score and compared with t. The script times the model alone and the **full step (raw tile → decision)** separately; the difference shows whether pre- and post-processing matter.

**4. Threads.** More threads usually means lower latency, but an on-board computer also runs other software, and every core draws power. Measuring 1 thread and all cores gives the range: 1 thread is the cautious case.

**5. Peak memory.** Small on-board computers have little RAM. Peak memory (RSS) counts the model’s weights plus every intermediate tensor; at 512 × 512 the decoder’s full-resolution tensors dominate.

**6. Thermal throttling.** A Raspberry Pi slows its CPU when it gets hot (about 80 °C without cooling). Long benchmarks on a bare Pi can get slower halfway through. Use the active cooler if you have one, and record the temperature before and after. (Space has a harder version of this problem: there is no air, so heat leaves only by conduction and radiation.)

**7. Energy per tile.** Power (W) × time (s) = energy (J). For a satellite with a fixed power budget, the cost of filtering a tile is energy, not just time. Measure it if you can: `tegrastats` on a Jetson, or a USB-C power meter on a Pi.

## Step 1 — Build the benchmark pack (Kaggle, 30 min)

The device shouldn’t need PyTorch, the dataset or the repo’s training code. This step packs everything it needs into one folder: 10 raw test tiles with their valid-pixel masks, the three ONNX files, and for each model the exact preprocessing and the scores Kaggle produced, so the device can check its own decisions.

**1a. Session.** GPU T4 on (for `load_run`). Attach the cache dataset, the `cloud-grid` version and the **Day 9 output version** (it holds the FP32 copies and `R5_effl0_13b_int8.onnx`). Run the Day 9 Step 1 cells (installs, Day 5 cells, `load_run`, the imports cell). Then copy the INT8 file too:

```python
for f in glob.glob("/kaggle/input/**/models/R5_effl0_13b_int8.onnx", recursive=True):
    shutil.copy(f, "models/")
print(sorted(os.listdir("models")))
```

**1b. Tiles, preprocessing and reference scores.**

```python
os.makedirs("bench_pack", exist_ok=True)
PACK_IDX = np.linspace(0, 199, 10).astype(int)              # 10 test tiles spread over the set
ds0 = DS[(CAND[0], "test")]
raw = np.stack([np.load(ds0.imgs[i]) for i in PACK_IDX])   # raw cached tiles, all 13 bands
valid = np.stack([np.load(ds0.imgs[i].replace("_img", "_lbl")) != 255 for i in PACK_IDX])
np.savez_compressed("bench_pack/tiles.npz", raw=raw, valid=valid,
                    pos=np.array([ds0.pos(int(i)) for i in PACK_IDX]))
print("raw", raw.shape, raw.dtype)

def fit_input_transform(x, r):
    """For each model input channel, find the raw band it comes from and the straight-line map
    raw -> input (input = raw * scale + offset). Returns bands, scales, offsets and the worst fit error."""
    x, r = x.astype(np.float64), r.astype(np.float64)
    bands, scale, offset, errs = [], [], [], []
    for c in range(x.shape[0]):
        best = None
        for b in range(r.shape[0]):
            A = np.stack([r[b].ravel(), np.ones(r[b].size)], 1)
            coef = np.linalg.lstsq(A, x[c].ravel(), rcond=None)[0]
            err = float(np.abs(A @ coef - x[c].ravel()).max())
            if best is None or err < best[0]:
                best = (err, b, coef)
        errs.append(best[0]); bands.append(best[1]); scale.append(best[2][0]); offset.append(best[2][1])
    return np.array(bands), np.array(scale, np.float32), np.array(offset, np.float32), max(errs)

def tile_score(z, v, kind):                                    # same rule as Days 6-9
    n = max(int(v.sum()), 1)
    if kind == "hard":
        return float(((z.argmax(0) == 0) & v).sum() / n)
    e = np.exp(z - z.max(0, keepdims=True))
    return float((e[0] / e.sum(0) * v).sum() / n)

FILES = {"R4_mnv3s_4b": ["fp32"], "R5_effl0_13b": ["fp32", "int8"]}
for run, precs in FILES.items():
    ds = DS[(run, "test")]
    bands, scale, offset, err = fit_input_transform(ds[int(PACK_IDX[0])][0].numpy(), raw[0])
    print(run, "| raw bands used:", bands.tolist(), "| worst fit error:", f"{err:.1e}")
    assert err < 1e-3, "preprocessing is not a per-band straight line: stop and look at CloudDataset"
    rule = FROZEN["methods"][run]
    out = {"bands": bands, "scale": scale, "offset": offset, "score": rule["score"], "t": rule["t"]}
    for prec in precs:
        src = f"models/{run}_{prec}.onnx"
        shutil.copy(src, f"bench_pack/{run}_{prec}.onnx")
        sess = ort.InferenceSession(src, providers=["CPUExecutionProvider"])
        out[f"score_{prec}"] = np.array([
            tile_score(sess.run(None, {"image": ds[int(i)][0][None].float().numpy()})[0][0], valid[j], rule["score"])
            for j, i in enumerate(PACK_IDX)])
    np.savez(f"bench_pack/{run}.npz", **out)

!rm -f bench_pack.zip && zip -qr bench_pack.zip bench_pack && ls -lh $(pwd)/bench_pack.zip   # zips the folder made above, in the repo folder
```

> **What this code does:**
>
> - Saves 10 raw test tiles (all 13 bands, as cached) and their valid-pixel masks.
> - Works out each model’s preprocessing from the data itself: for every input channel it tries all 13 raw bands and fits a straight line `input = raw × scale + offset`. The band that fits exactly is the one the model uses. This captures `CloudDataset`’s band selection and normalization without copying its code to the device.
> - Scores the 10 tiles with each ONNX file on the Kaggle CPU, using the dataset’s own inputs. Those scores are what the device must reproduce, **starting from the raw tiles**, so the check also tests the preprocessing.
>
> **Expected:** R4 uses 4 raw bands; R5 uses all 13. Fit errors are around 1e-6. The zip is roughly 60–100 MB; download it from the Output panel.
>
> **If the assert fails:** the dataset does something besides a straight-line normalization (clipping, for example). Paste the printed errors; the device then needs that step too.

## Step 2 — The benchmark script (laptop, VS Code, 20 min)

Create `src/benchmark_edge.py` in your repo (the plan already reserves this name), commit and push. It needs only `numpy` and `onnxruntime`, so it runs on any device.

```python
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
```

> **What this script does, in order:**
>
> 1. **Loads** the pack and builds an ONNX Runtime session limited to `--threads` CPU threads.
> 2. **Checks decisions first** (Rule 2): runs all 10 raw tiles through the full on-board path and compares each keep/drop with Kaggle’s. `same_decisions` should be `10/10`; `max_score_diff` should be tiny (about 1e-5 or less for FP32; INT8 kernels on ARM may differ slightly more).
> 3. **Times the model alone:** 20 warm-up runs, then 200 timed runs (the plan’s protocol), reporting the median and the 95th percentile.
> 4. **Times the full step** (raw tile → bands → normalize → model → score → decision) over 50 runs.
> 5. **Records peak memory** added by the model, the file size, the device and versions, and appends one line to `results/edge_bench.jsonl`.
>
> **Each run is its own process,** so the peak memory belongs to one model only. I tested the script on a small stand-in model; it hasn’t run on your real files yet.

## Step 3 — Set up the device (20 min)

**From here on, everything runs on the device itself, in its terminal, not in Kaggle.** These are shell commands, so a Python notebook cell rejects them. On a Jetson, use the J1 commands below instead of this first block. On a Raspberry Pi 5 (64-bit Raspberry Pi OS) or a laptop for the fallback:

```bash
python3 -m venv ~/cloudfilter && source ~/cloudfilter/bin/activate
pip install numpy onnxruntime
git clone https://github.com/morethanIever/onboard-cloud-fillter.git && cd onboard-cloud-fillter
# copy bench_pack.zip here (scp from your laptop, or a USB stick), then:
unzip -q bench_pack.zip && ls bench_pack
```

Record the conditions (Rule 3):

```bash
{ date; uname -a; lscpu 2>/dev/null | head -20;
  python -c "import onnxruntime as o, numpy as n; print('onnxruntime', o.__version__, '| numpy', n.__version__)";
  vcgencmd measure_temp 2>/dev/null; vcgencmd get_throttled 2>/dev/null; } > results/edge_env.txt
cat results/edge_env.txt
```

> **What this does:** a clean Python environment with only the two packages the script needs, your repo, and a record of the device. On a Pi, `vcgencmd` adds the CPU temperature and whether it has been throttled (`throttled=0x0` means never). On a laptop those lines are simply skipped.
>
> **Pi tips:** use the official 27 W power supply (a weak supply also causes throttling), fit the active cooler if you have one, and close other programs.

```
2026-12-22 17:29:57.245004021 [W:onnxruntime:Default, device_discovery.cc:211 DiscoverDevicesForPlatform] GPU device discovery failed: device_discovery.cc:91 ReadFileContents Failed to open file: "/sys/class/drm/card1/device/vendor"
2026. 12. 22. (화) 17:29:57 KST
Linux linux-eunhye-86 5.15.148-tegra #1 SMP PREEMPT Mon Jun 16 08:24:48 PDT 2025 aarch64 aarch64 aarch64 GNU/Linux
Architecture:                       aarch64
CPU op-mode(s):                     32-bit, 64-bit
Byte Order:                         Little Endian
CPU(s):                             6
On-line CPU(s) list:                0-5
Vendor ID:                          ARM
Model name:                         Cortex-A78AE
Model:                              1
Thread(s) per core:                 1
Core(s) per cluster:                3
Socket(s):                          -
Cluster(s):                         2
Stepping:                           r0p1
CPU max MHz:                        1728.0000
CPU min MHz:                        115.2000
BogoMIPS:                           62.50
Flags:                              fp asimd evtstrm aes pmull sha1 sha2 crc32 atomics fphp asimdhp cpuid asimdrdm lrcpc dcpop asimddp uscat ilrcpc flagm paca pacg
L1d cache:                          384 KiB (6 instances)
L1i cache:                          384 KiB (6 instances)
L2 cache:                           1.5 MiB (6 instances)
onnxruntime 1.24.0 | numpy 2.2.6
```

> **Result:** Jetson Orin Nano with a 6-core **Cortex-A78AE** CPU at up to 1.73 GHz, Linux 5.15 (L4T, JetPack 6), ONNX Runtime 1.24.0 (the GPU build), numpy 2.2.6. The CPU flags include `asimddp`: the 8-bit dot-product instructions that make INT8 fast on ARM. **Not recorded:** the power mode (the device label came out as `orin-nano-mode`, because the `nvpmodel` lookup found no wattage) and the temperature. Add `sudo nvpmodel -q` to the env file; temperatures are in the `tegrastats` logs (`cpu@…C`, `gpu@…C`).

## Step 4 — Run the benchmark (40–60 min, mostly waiting)

```bash
DEV=jetson-orin-nano                                 # or laptop-1thread, jetson-orin-nano
for m in R4_mnv3s_4b_fp32 R5_effl0_13b_fp32 R5_effl0_13b_int8; do
  for th in 1 4; do
    python src/benchmark_edge.py --model $m --threads $th --device $DEV
  done
done
vcgencmd measure_temp 2>/dev/null; vcgencmd get_throttled 2>/dev/null   # after: did it overheat?
```

> **What this does:** 6 runs (3 models × 1 and 4 threads), each in a fresh process, each adding one line to `results/edge_bench.jsonl`. Watch `same_decisions` in each printout: if it isn’t `10/10`, stop and note which model.
>
> **Laptop fallback:** set `DEV=laptop-1thread` and use only `--threads 1`, pinned to one core so the operating system can’t spread the work: on Linux, put `OMP_NUM_THREADS=1 taskset -c 0` in front of `python`. On macOS there’s no `taskset`; `--threads 1` is the closest.
>
> **Jetson:** the same loop measures the ARM CPU. For the GPU, which is what a Jetson is for, also time R5 in FP16 with TensorRT: `/usr/src/tensorrt/bin/trtexec --onnx=bench_pack/R5_effl0_13b_fp32.onnx --fp16` prints a median latency. Run `tegrastats --interval 500` in a second terminal and note the average power during the timed runs.
>
> **Power (optional):** with a USB-C power meter between the supply and the Pi, note the average watts while a run is timing. Energy per tile (mJ) = watts × median seconds × 1,000.

### Jetson Orin Nano path (the device we’re using)

A Jetson has two very different processors: a 6-core ARM CPU (Pi-class) and an NVIDIA GPU with tensor cores. Measure both: the CPU result is comparable with a Pi, and the GPU result is what a Jetson is for. `--provider` in the script picks which one ONNX Runtime uses, and the output line records which one it really used.

**J1. Set up.** JetPack 6 is assumed. The ordinary `pip install onnxruntime` on a Jetson is CPU-only; for the GPU you need the Jetson build of `onnxruntime-gpu` that matches your JetPack version, from NVIDIA’s Jetson AI Lab package index (or the Jetson Zoo page). Check `cat /etc/nv_tegra_release` for your JetPack/L4T version first.

```bash
python3 -m venv --system-site-packages ~/cloudfilter && source ~/cloudfilter/bin/activate   # keeps JetPack's TensorRT visible
pip install numpy
pip install onnxruntime-gpu            # the Jetson wheel for your JetPack; see above
python -c "import onnxruntime as o; print(o.__version__, o.get_available_providers())"
# want: TensorrtExecutionProvider, CUDAExecutionProvider, CPUExecutionProvider

sudo nvpmodel -q                       # record the power mode (e.g. 15W, or 25W/MAXN SUPER on JetPack 6.2)
sudo jetson_clocks                     # fix clocks at the mode's maximum so runs are comparable; note that you did
```

Add `sudo nvpmodel -q` and `jetson_clocks --show` to `results/edge_env.txt` (Step 3’s command, plus these two).

**J2. Run.** CPU with all 6 cores, then the GPU through CUDA and through TensorRT FP16. `tegrastats` logs power during each GPU run.

```bash
DEV=orin-nano-15W                      # put the power mode in the label
for m in R4_mnv3s_4b_fp32 R5_effl0_13b_fp32 R5_effl0_13b_int8; do
  python src/benchmark_edge.py --model $m --provider cpu --threads 6 --device $DEV
  for pv in cuda trt-fp16; do
    tegrastats --interval 500 --logfile results/tegra_${m}_${pv}.log & TP=$!
    python src/benchmark_edge.py --model $m --provider $pv --device $DEV
    kill $TP
  done
done
```

> **What this does:** 9 runs, each adding one line to `results/edge_bench.jsonl` with the provider actually used. The first TensorRT run of each model builds an engine (a few minutes, then cached in `trt_cache/`), so run the loop twice and keep the second set of TRT numbers.
>
> **Three things to watch:**
>
> - **R4 with `trt-fp16`:** on Day 8, ONNX Runtime’s FP16 converter turned R4’s output into NaN. TensorRT chooses FP16 per layer by its own rules, so it may or may not hit the same problem. `same_decisions` tells you: if it’s 10/10, R4 runs in FP16 on the Jetson after all, which is a real finding. If not, report R4 GPU = FP32 (`cuda`).
> - **R5 INT8 with TensorRT:** TensorRT wants symmetric INT8 ranges, and Day 9 quantized with ONNX Runtime’s default ranges, which aren’t symmetric. If TensorRT rejects the file or `same_decisions` drops, use the `cuda` row for R5 INT8 and note it. Re-quantizing with `ActivationSymmetric` (Day 9 Step 7 note) is the fix, but it is a new version that would need the val check again.
> - **Fallbacks:** a `WARNING: … fell back to the CPU` line means the GPU build of ONNX Runtime isn’t installed; fix J1 before trusting the GPU rows.

```
{"device": "test", "machine": "aarch64", "processor": "aarch64", "cpu_count": 6, "onnxruntime": "1.24.0", "model": "R4_mnv3s_4b_fp32", "threads": 6, "provider": "CPU", "file_MB": 14.37, "model_median_ms": 203.4, "model_p95_ms": 206.5, "full_median_ms": 211.8, "peak_mem_MB": 195.6, "same_decisions": "10/10", "max_score_diff": 0.0}
{"device": "orin-nano-mode", "machine": "aarch64", "processor": "aarch64", "cpu_count": 6, "onnxruntime": "1.24.0", "model": "R4_mnv3s_4b_fp32", "threads": 6, "provider": "CPU", "file_MB": 14.37, "model_median_ms": 204.0, "model_p95_ms": 209.1, "full_median_ms": 210.7, "peak_mem_MB": 197.4, "same_decisions": "10/10", "max_score_diff": 0.0}
{"device": "orin-nano-mode", "machine": "aarch64", "processor": "aarch64", "cpu_count": 6, "onnxruntime": "1.24.0", "model": "R4_mnv3s_4b_fp32", "threads": 1, "provider": "CUDA", "file_MB": 14.37, "model_median_ms": 27.9, "model_p95_ms": 28.2, "full_median_ms": 34.5, "peak_mem_MB": 657.5, "same_decisions": "10/10", "max_score_diff": 0.000267}
{"device": "orin-nano-mode", "machine": "aarch64", "processor": "aarch64", "cpu_count": 6, "onnxruntime": "1.24.0", "model": "R4_mnv3s_4b_fp32", "threads": 1, "provider": "Tensorrt-fp16", "file_MB": 14.37, "model_median_ms": 7.4, "model_p95_ms": 7.5, "full_median_ms": 14.6, "peak_mem_MB": 1808.9, "same_decisions": "10/10", "max_score_diff": 0.004177}
{"device": "orin-nano-mode", "machine": "aarch64", "processor": "aarch64", "cpu_count": 6, "onnxruntime": "1.24.0", "model": "R5_effl0_13b_fp32", "threads": 6, "provider": "CPU", "file_MB": 20.77, "model_median_ms": 244.0, "model_p95_ms": 248.0, "full_median_ms": 259.1, "peak_mem_MB": 313.0, "same_decisions": "10/10", "max_score_diff": 0.0}
{"device": "orin-nano-mode", "machine": "aarch64", "processor": "aarch64", "cpu_count": 6, "onnxruntime": "1.24.0", "model": "R5_effl0_13b_fp32", "threads": 1, "provider": "CUDA", "file_MB": 20.77, "model_median_ms": 40.5, "model_p95_ms": 40.7, "full_median_ms": 62.2, "peak_mem_MB": 661.8, "same_decisions": "10/10", "max_score_diff": 0.000306}
{"device": "orin-nano-mode", "machine": "aarch64", "processor": "aarch64", "cpu_count": 6, "onnxruntime": "1.24.0", "model": "R5_effl0_13b_fp32", "threads": 1, "provider": "Tensorrt-fp16", "file_MB": 20.77, "model_median_ms": 10.8, "model_p95_ms": 11.0, "full_median_ms": 27.3, "peak_mem_MB": 1849.6, "same_decisions": "10/10", "max_score_diff": 0.001905}
{"device": "orin-nano-mode", "machine": "aarch64", "processor": "aarch64", "cpu_count": 6, "onnxruntime": "1.24.0", "model": "R5_effl0_13b_int8", "threads": 6, "provider": "CPU", "file_MB": 5.65, "model_median_ms": 109.7, "model_p95_ms": 111.6, "full_median_ms": 125.7, "peak_mem_MB": 304.9, "same_decisions": "10/10", "max_score_diff": 0.00632}
{"device": "orin-nano-mode", "machine": "aarch64", "processor": "aarch64", "cpu_count": 6, "onnxruntime": "1.24.0", "model": "R5_effl0_13b_int8", "threads": 1, "provider": "CUDA", "file_MB": 5.65, "model_median_ms": 51.3, "model_p95_ms": 51.5, "full_median_ms": 67.8, "peak_mem_MB": 740.1, "same_decisions": "10/10", "max_score_diff": 0.003455}
{"device": "orin-nano-mode", "machine": "aarch64", "processor": "aarch64", "cpu_count": 6, "onnxruntime": "1.24.0", "model": "R5_effl0_13b_int8", "threads": 1, "provider": "Tensorrt-fp16", "file_MB": 5.65, "model_median_ms": 66.7, "model_p95_ms": 71.2, "full_median_ms": 122.4, "peak_mem_MB": 2764.6, "same_decisions": "10/10", "max_score_diff": 0.004812}

```

**J3. Power and energy per tile.**

```python
import re, glob, json, numpy as np
bench = [json.loads(l) for l in open("results/edge_bench.jsonl")]
for f in sorted(glob.glob("results/tegra_*.log")):
    w = [int(x) / 1000 for x in re.findall(r"VDD_IN (\d+)mW", open(f).read())]   # whole-board input power
    print(f"{f}: {np.mean(w):.2f} W average, {max(w):.2f} W peak ({len(w)} samples)")
```

> **What this does:** averages the board’s input power (`VDD_IN`) from each `tegrastats` log. Energy per tile (mJ) = average W × the run’s `model_median_ms`. The log also covers loading and the warm-up, so this slightly understates the power while busy. Say so, or use the peak as an upper bound.

```
R4_mnv3s_4b_fp32     cuda      avg 12.01 W  peak 16.33 W  -> 335 mJ/tile
R4_mnv3s_4b_fp32     trt-fp16  avg  8.46 W  peak 15.54 W  -> 63 mJ/tile
R5_effl0_13b_fp32    cuda      avg 14.69 W  peak 16.66 W  -> 595 mJ/tile
R5_effl0_13b_fp32    trt-fp16  avg 10.46 W  peak 16.19 W  -> 113 mJ/tile
R5_effl0_13b_int8    cuda      avg 14.37 W  peak 16.23 W  -> 737 mJ/tile
R5_effl0_13b_int8    trt-fp16  avg  6.04 W  peak 10.81 W  -> 403 mJ/tile
```

> **Result:**
>
> | Model | Provider | Avg power (W) | Peak (W) | Energy per tile (mJ) |
> | --- | --- | --- | --- | --- |
> | R4 FP32 | CUDA | 12.0 | 16.3 | 335 |
> | **R4 FP32** | **TensorRT FP16** | **8.5** | 15.5 | **63** |
> | R5 FP32 | CUDA | 14.7 | 16.7 | 595 |
> | R5 FP32 | TensorRT FP16 | 10.5 | 16.2 | 113 |
> | R5 INT8 | CUDA | 14.4 | 16.2 | 737 |
> | R5 INT8 | TensorRT FP16 | 6.0 | 10.8 | 403 |
>
> - **R4 with TensorRT FP16 costs 63 mJ per tile,** 5× less than the same model under CUDA and the lowest of all. Faster runs also finish before they draw much power.
> - **Per orbit** (15,564 tiles): R4 TensorRT FP16 ≈ 15,564 × 0.063 J ≈ **0.98 kJ ≈ 0.27 Wh**. Under CUDA it’s ≈ 5.2 kJ ≈ 1.45 Wh. On a small satellite with a power budget of a few tens of watts, the first is easy and the second is noticeable.
> - **Caveat:** the averages include model loading and warm-up, so the power while busy is somewhat higher; the peak is an upper bound. This is board input power (`VDD_IN`), so it includes the CPU, memory and everything else on the module.

## Step 5 — Results and the orbit budget (40 min)

Run this on the Jetson, in the repo folder: save it as `src/edge_summary.py` and run `python src/edge_summary.py` (needs `python -m pip install pandas` once). It also works on the laptop or Kaggle after copying `results/edge_bench.jsonl`.

```python
import json, numpy as np, pandas as pd

bench = pd.DataFrame([json.loads(l) for l in open("results/edge_bench.jsonl")])
cols = ["device", "model", "threads", "file_MB", "model_median_ms", "model_p95_ms",
        "full_median_ms", "peak_mem_MB", "same_decisions"]
print(bench[cols].to_string(index=False))

# ---- Orbit budget. ILLUSTRATIVE assumptions: replace with the mission's numbers. ----
GSD_M, TILE_PX = 10, 512          # ground sample distance (m) and tile size (pixels): Sentinel-2 10 m bands
SWATH_KM = 100                    # width of the imaged strip
GROUND_SPEED_KMS = 6.8            # how fast the ground track moves in low Earth orbit
IMAGING_MIN = 10                  # minutes of imaging per orbit
ORBIT_MIN = 95                    # one orbit

tile_km = GSD_M * TILE_PX / 1000                                  # 5.12 km per tile side
tiles = (SWATH_KM / tile_km) * (GROUND_SPEED_KMS * IMAGING_MIN * 60 / tile_km)
realtime_ms = IMAGING_MIN * 60_000 / tiles        # budget if each tile is filtered as it is imaged
orbit_ms = ORBIT_MIN * 60_000 / tiles             # budget if tiles are stored and filtered over the orbit
print(f"{tiles:,.0f} tiles per orbit | real-time budget {realtime_ms:.0f} ms/tile | "
      f"whole-orbit budget {orbit_ms:.0f} ms/tile")

bench["cores_for_realtime"] = np.ceil(bench.full_median_ms / realtime_ms).astype(int)
bench["fits_in_orbit"] = bench.full_median_ms <= orbit_ms
bench["orbit_share_used"] = (bench.full_median_ms * tiles / (ORBIT_MIN * 60_000)).round(2)
bench.to_csv("results/day10_orbit_budget.csv", index=False)
print(bench[["device", "model", "provider", "threads", "full_median_ms", "cores_for_realtime",
               "fits_in_orbit", "orbit_share_used"]].to_string(index=False))
```

> **What this code does:** shows the benchmark table, then turns latency into an orbit budget. With the assumptions above, one orbit images about **15,600 tiles**. Filtering them *as they are imaged* leaves about **39 ms per tile**; storing them and filtering over the whole 95-minute orbit leaves about **366 ms per tile**. For each run it then computes how many such devices (or cores, if they scale) real-time filtering would need, whether whole-orbit filtering fits, and what share of the orbit the filter would keep the CPU busy (above 1.0 means it doesn’t fit).
>
> **Read it like this:**
>
> - **Same decisions everywhere?** All `10/10` means the device reproduces the tested filter. That’s the condition for the rest to count.
> - **Model vs. full step:** if `full_median_ms` is much larger than `model_median_ms`, preprocessing or the softmax matters on this CPU. NumPy on a Pi is not free at 512 × 512 × 13.
> - **INT8 vs. FP32 for R5:** on the Pi 5’s Cortex-A76 (which has 8-bit dot-product instructions), INT8 should finally be faster, unlike on Kaggle. If it isn’t, that’s a finding; Day 9’s note under Step 6 gives the next thing to try (unsigned activations).
> - **R4 vs. R5:** R4 sends a third of R5’s megabytes. If R4 is also faster on the device, it wins on every axis except file size.
> - **The budget:** real-time filtering of a 100 km swath at 10 m is almost certainly out of reach for a Pi-class CPU. Whole-orbit filtering may fit. Smaller satellites often image narrower swaths or fewer minutes per orbit; try `SWATH_KM = 30` or `IMAGING_MIN = 3` and see how the answer changes. Present it as “fits if …”, not as a yes or no.

**Jetson Orin Nano benchmark** (device label `orin-nano-mode`; 10/10 same decisions in every run)

| Model | Provider | Threads | File (MB) | Model median (ms) | Model p95 (ms) | Full step median (ms) | Peak memory (MB) | Same decisions |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| R4 FP32 | CPU | 6 | 14.37 | 204.0 | 209.1 | 210.7 | 197.4 | 10/10 |
| R4 FP32 | CUDA | 1 | 14.37 | 27.9 | 28.2 | 34.5 | 657.5 | 10/10 |
| R4 FP32 | TensorRT FP16 | 1 | 14.37 | 7.4 | 7.5 | 14.6 | 1808.9 | 10/10 |
| R5 FP32 | CPU | 6 | 20.77 | 244.0 | 248.0 | 259.1 | 313.0 | 10/10 |
| R5 FP32 | CUDA | 1 | 20.77 | 40.5 | 40.7 | 62.2 | 661.8 | 10/10 |
| R5 FP32 | TensorRT FP16 | 1 | 20.77 | 10.8 | 11.0 | 27.3 | 1849.6 | 10/10 |
| R5 INT8 | CPU | 6 | 5.65 | 109.7 | 111.6 | 125.7 | 304.9 | 10/10 |
| R5 INT8 | CUDA | 1 | 5.65 | 51.3 | 51.5 | 67.8 | 740.1 | 10/10 |
| R5 INT8 | TensorRT FP16 | 1 | 5.65 | 66.7 | 71.2 | 122.4 | 2764.6 | 10/10 |

The quick test run (`test`, R4 FP32, CPU, 6 threads: 203.4 / 206.5 / 211.8 ms, 10/10) matches the real CPU run and is left out. Threads only matter for CPU rows.

**Orbit budget** (15,564 tiles per orbit; real-time budget 39 ms/tile; whole-orbit budget 366 ms/tile)

| Model | Provider | Full step median (ms) | Devices for real time | Fits in one orbit? | Share of orbit used |
| --- | --- | --- | --- | --- | --- |
| R4 FP32 | CPU | 210.7 | 6 | Yes | 0.58 |
| R4 FP32 | CUDA | 34.5 | 1 | Yes | 0.09 |
| R4 FP32 | TensorRT FP16 | 14.6 | 1 | Yes | 0.04 |
| R5 FP32 | CPU | 259.1 | 7 | Yes | 0.71 |
| R5 FP32 | CUDA | 62.2 | 2 | Yes | 0.17 |
| R5 FP32 | TensorRT FP16 | 27.3 | 1 | Yes | 0.07 |
| R5 INT8 | CPU | 125.7 | 4 | Yes | 0.34 |
| R5 INT8 | CUDA | 67.8 | 2 | Yes | 0.19 |
| R5 INT8 | TensorRT FP16 | 122.4 | 4 | Yes | 0.33 |

> **Result:**
>
> - **Every run made the same 10 decisions as Kaggle,** on the CPU, CUDA and TensorRT alike. The largest score difference was 0.006 (R5 INT8 on CPU), far from flipping a decision.
> - **R4 runs in FP16 on the Jetson after all.** Under TensorRT FP16 it gives the same decisions (score difference 0.004) at **7.4 ms per tile**: 28× faster than the 6-core CPU and 3.8× faster than CUDA FP32. Day 8’s NaN came from ONNX Runtime’s FP16 *converter*, not from FP16 itself; TensorRT chooses per-layer precision differently. That’s worth a sentence in the write-up.
> - **On the GPU, pre- and post-processing take half the time.** R4’s full step is 14.6 ms against 7.4 ms for the model alone: about 7 ms of NumPy band selection, normalization and scoring on the CPU. For R5 (13 bands) it’s 16–22 ms extra. Moving these into the model graph or onto the GPU is the next speed-up, bigger than any model change.
> - **INT8 finally pays off, on the ARM CPU:** R5 INT8 takes 110 ms against 244 ms for FP32 (2.2× faster), as Study point 4 of Day 9 predicted for a CPU with dot-product instructions. On Kaggle’s server CPU it was *slower*. On the GPU, INT8 doesn’t help: CUDA runs it slower than FP32 (51 vs. 41 ms), and TensorRT rejected its asymmetric layers (Day 9’s QDQ), giving 67 ms.
> - **R4 vs. R5 on the CPU:** 204 vs. 244 ms, only 16% apart, as on Kaggle. The full-resolution U-Net decoder dominates.
> - **Memory:** 200–310 MB on the CPU. GPU runs show 660–1,850 MB because the process also loads the CUDA and TensorRT runtimes (the Jetson shares its 8 GB between CPU and GPU). The 2.8 GB for R5 INT8 under TensorRT comes from its failed INT8 build.
> - **Orbit budget** (illustrative: 100 km swath, 10 m pixels, 10 min of imaging per orbit = 15,564 tiles, 39 ms per tile in real time): **R4 TensorRT FP16 (14.6 ms), R5 TensorRT FP16 (27.3 ms) and R4 CUDA (34.5 ms) all keep up in real time on one Jetson.** The CPU would need 6–7 Jetsons’ worth of cores. Every configuration fits if tiles are stored and filtered over the whole orbit; R4 TensorRT FP16 then uses **4%** of the orbit.

**5b. Findings (draft).** On a Jetson Orin Nano (JetPack 6, ONNX Runtime 1.24), every exported model reproduced the Kaggle keep/drop decisions on all 10 benchmark tiles. The lead model, R4 (MobileNetV3-S U-Net, 4 bands), runs at 7.4 ms per tile (p95 7.5 ms) with TensorRT FP16, 14.6 ms including pre- and post-processing, and uses about 63 mJ per tile; on the 6-core ARM CPU it needs 204 ms. TensorRT FP16 kept R4’s decisions identical, unlike ONNX Runtime’s FP16 converter on Day 8. INT8 sped up R5 by 2.2× on the ARM CPU but not on the GPU, where TensorRT needs symmetric quantization. Under illustrative assumptions (100 km swath, 10 m pixels, 10 minutes of imaging per orbit), R4 on the Jetson’s GPU filters tiles in real time with headroom and would use about 0.27 Wh per orbit; on the CPU alone it fits only if tiles are stored and filtered over the whole orbit.

**Compare with Kaggle** (Days 8–9, 4 threads of a server CPU): R4 FP32 116–125 ms, R5 FP32 142–155 ms, R5 INT8 197 ms per tile (model only). A Pi 5 is expected to be several times slower per tile; the ratio between models matters more than the absolute numbers.

**5b. Findings** (5–6 sentences, numbers from the tables): the device and conditions; same decisions or not; median and p95 latency and peak memory for each model at 1 and 4 threads; whether INT8 helps on this CPU; the orbit budget under the stated assumptions, and which assumption changes it most.

## End-of-day checks

- [ ] `src/benchmark_edge.py` committed; runs with only numpy and onnxruntime
- [ ] `results/edge_env.txt` records device, versions, threads and temperature
- [ ] Every run shows `same_decisions` 10/10 (or the exception is explained)
- [ ] Median and p95 latency, full-step time, peak memory and size for all three files
- [ ] Throttling checked before and after
- [ ] Orbit budget computed with its assumptions written next to it
- [ ] `results/edge_bench.jsonl`, `results/day10_orbit_budget.csv` committed (`bench_pack.zip` is not)

## Lab log

| Field | Entry |
| --- | --- |
| Hours worked |  |
| Device, OS, ONNX Runtime version, cooling | Jetson Orin Nano, 6× Cortex-A78AE @ 1.73 GHz, L4T/JetPack 6 (Linux 5.15), ONNX Runtime 1.24.0 GPU build; power mode and cooling not recorded |
| Same decisions on device (each model) | 10/10 for every model and provider (max score diff 0.006) |
| R4 FP32: median / p95 ms, 1 and 4 threads | CPU 6 thr 204.0 / 209.1; CUDA 27.9 / 28.2; TensorRT FP16 7.4 / 7.5 |
| R5 FP32: median / p95 ms, 1 and 4 threads | CPU 6 thr 244.0 / 248.0; CUDA 40.5 / 40.7; TensorRT FP16 10.8 / 11.0 |
| R5 INT8: median / p95 ms, 1 and 4 threads | CPU 6 thr 109.7 / 111.6 (2.2× faster than FP32); CUDA 51.3 / 51.5; TensorRT 66.7 / 71.2 (asymmetric INT8 rejected) |
| Full step vs. model only (extra ms) | CPU +6–16 ms; GPU R4 +7 ms (half the total), R5 +16–22 ms |
| Peak memory (MB) per model | CPU 197 (R4) / 313 (R5) / 305 (R5 INT8); GPU 660–1,850 incl. CUDA/TensorRT runtimes |
| Temperature before / after; throttled? | Not recorded; read cpu@/gpu@ temps from the tegrastats logs |
| Energy per tile (if measured) | R4 TensorRT FP16 63 mJ (8.5 W avg); R4 CUDA 335; R5 TensorRT 113; R5 CUDA 595; R5 INT8 CUDA 737 / TensorRT 403 |
| Orbit budget: tiles, ms per tile, fits? | 15,564 tiles; 39 ms real time / 366 ms whole orbit. Real time on 1 device: R4 TRT FP16, R5 TRT FP16, R4 CUDA. All fit over the orbit (R4 TRT FP16 uses 4%) |
| Problems and fixes | venv package missing; CPU-only ORT in user site; nested repo clones (old script ran); bench\_pack in wrong folder; TensorRT rejected R5 INT8 (asymmetric QDQ) |
| First task tomorrow | Day 11: export 3 scenes from Earth Engine; stream them with R4 on TensorRT FP16 |

## Self-test

- **1. Why report p95 as well as the median?**
  - The median is the typical tile; p95 shows how slow the slow ones get. A system that must keep up with incoming tiles has to budget for those, not for the average.
- **2. Why check decisions on the device before timing?**
  - A different runtime, CPU or INT8 kernel can change scores. If decisions change, the timed model is not the one that was tested, and its accuracy numbers don’t carry over.
- **3. Why time the full step and not only the model?**
  - On board, band selection, normalization, softmax and the threshold all run on the same CPU. At 512 × 512 × 13 they are not free, and leaving them out flatters the result.
- **4. INT8 was slower on Kaggle but faster on the Pi. How can both be true?**
  - INT8 speed depends on the CPU having fast 8-bit instructions. The Pi 5’s Cortex-A76 has dot-product instructions; the Kaggle server CPU apparently doesn’t use a fast INT8 path.
- **5. The orbit budget says real-time filtering needs 8 Pis. Is the filter useless?**
  - No. It can filter stored tiles over the whole orbit instead, or the mission’s swath and imaging time may be smaller than assumed. The budget shows which assumption matters, which is the useful part.

**Tomorrow (Day 11):** export three real Sentinel-2 scenes from Earth Engine, tile them and stream them through the filter on the Jetson.
