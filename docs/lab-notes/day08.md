# Day 08 — Export to ONNX and FP16: the model that would fly

Dec 24, 2026

By tonight both candidates exist as ONNX files in FP32 and FP16, and you have shown that the exported models make **exactly the same keep/drop decision as PyTorch on all 200 test tiles**, so the Day 7 numbers still hold for the files that would go on board. **Checkpoint:** `models/R4_mnv3s_4b_fp32.onnx` and `_fp16.onnx` (the same for R5), plus `results/day08_parity.csv` showing 0 decision flips.

| Block | Time |
| --- | --- |
| Study | 30 min |
| Step 1 — Setup | 20 min |
| Step 2 — Export to ONNX | 30 min |
| Step 3 — Does ONNX match PyTorch? | 30 min |
| Step 4 — FP16 | 30 min |
| Step 5 — Decision parity on 200 test tiles | 40 min |
| Step 6 — Size and a first timing | 20 min |
| Step 7 — Save and commit | 10 min |
| Checks and lab log | 20 min |

## Before you start: close Day 7

- If you haven’t yet, run Day 7 Step 6a (lock) and commit `results/day07_*`. Plot val 176 and R5’s other lost tiles when you have time; they don’t block today.
- **R4 is the lead candidate** (the only method at 99% on test). R5 stays as the 13-band comparison: its 93.2% is reported as it is, and exporting it still matters because Day 10 compares speed.

## Rules for today

1. **Nothing about the model changes.** Same weights, same thresholds from `day06_thresholds.json`. Today only changes the file format and the number precision.
2. **Judge by decisions, not only by numbers.** The pass test is that every test tile gets the same keep/drop as on Day 7. Logit differences are a diagnostic.
3. **Test tiles are used only to check equality with Day 7.** Nothing is chosen from them, so this is not a second look at test.
4. **Large binaries stay out of git.** `.onnx` files live in the Kaggle output; only the small `.json` sidecars and the result tables are committed.

## Study (30 min)

**1. What ONNX is.** A file format that stores the network as a graph of standard operations (Conv, Add, Resize, …) together with the weights. Any runtime that implements those operations can run it: ONNX Runtime on a Raspberry Pi CPU, TensorRT on a Jetson, and the vendor toolchains of on-board computers. PyTorch isn’t needed on the satellite. The *opset* is the version of the operation list; 17 is widely supported.

**2. Tracing and a fixed input shape.** `torch.onnx.export` runs the model once on an example input and records the operations it sees. The input is fixed at 1 × C × 512 × 512: on board every tile has the same size, and a fixed shape lets the runtime plan memory and pick faster kernels. Python `if`s that depend on the data would be frozen at export time; a U-Net has none.

**3. Why the numbers change slightly.** Different kernels add the same numbers in a different order, so FP32 results differ in the last digits (around 1e-5). That is harmless. A large difference means an operation was exported wrongly; upsampling (Resize) modes are the usual culprit.

**4. FP16.** Half precision stores each number in 2 bytes instead of 4: half the file and memory, and much faster on GPUs with tensor cores (Jetson, T4). It keeps only about 3 significant digits and can’t go above 65,504. `keep_io_types=True` keeps the input and output in FP32, so nothing around the model changes. Plain ARM CPUs often gain nothing from FP16, which is why the plan’s CPU path (Raspberry Pi) keeps FP32 and goes to INT8 on Day 9.

**5. Why decision parity is the real test.** The filter’s output is one keep/drop per tile. A tile flips only if its score sits right at t and the tiny numeric change pushes it across. R4’s t is 0.045, so the tiles scored just above or below it are where a flip would happen; Step 5 prints how close the nearest one is.

**6. What would go on board.** Three things: the ONNX graph, the preprocessing (which bands, normalized with `band_stats.json`), and the threshold rule. Today’s `.json` sidecar records all three next to each model, so a model can’t be used with the wrong bands or threshold.

## Step 1 — Setup (20 min)

**1a. Session.** Attach the cache dataset, the `cloud-grid` version with all 8 checkpoints, and the Day 7 notebook output (for `results/day07_tile_scores_test.csv`). GPU T4, Internet on. Run Day 5 Step 1b and 1d, then the cell that defines `load_run` (Day 6 Step 1).

**1b. Install.**

```python
!pip -q install onnx onnxruntime-gpu onnxconverter-common onnxsim
```

> **What this does:** `onnx` reads and checks the files, `onnxruntime-gpu` runs them (on CPU and GPU), `onnxconverter-common` converts to FP16, and `onnxsim` cleans up the graph. Install only `onnxruntime-gpu`, not `onnxruntime` as well: having both breaks the GPU provider. If `onnxsim` fails to install, carry on without it; it’s optional.

**1c. Imports, thresholds and folders.**

```python
import os, json, time
import numpy as np, pandas as pd, torch
import onnx, onnxruntime as ort

print("onnx", onnx.__version__, "| onnxruntime", ort.__version__)
print("providers:", ort.get_available_providers())   # want CUDAExecutionProvider and CPUExecutionProvider

FROZEN = json.load(open("results/day06_thresholds.json"))   # the same thresholds as Day 7
TAU = FROZEN["tau"]
CAND = ["R4_mnv3s_4b", "R5_effl0_13b"]                      # R4 first: the lead after Day 7
os.makedirs("models", exist_ok=True)

# Keep the large model files out of git (Rule 4); add the line only once.
!grep -qxF 'models/*.onnx' .gitignore || echo 'models/*.onnx' >> .gitignore
```

> **What this code does:** checks the versions, loads the frozen thresholds and makes a `models/` folder whose `.onnx` files git will ignore. If `CUDAExecutionProvider` is missing from the list, FP16 will still run in Step 4, but on the CPU and slowly.

```
onnx 1.23.2 | onnxruntime 1.32.0
providers: ['TensorrtExecutionProvider', 'CUDAExecutionProvider', 'CPUExecutionProvider']
```

> **Result:** onnx 1.23.2, ONNX Runtime 1.32.0, and the CUDA provider is available, so FP16 runs on the T4. TensorRT is listed too, but `ort_session` only asks for CUDA or CPU, so it isn’t used today.

## Step 2 — Export to ONNX (30 min)

```python
def export(run):
    m, bands = load_run(run)
    m = m.float().cpu().eval()                     # export the FP32 model on the CPU, in eval mode
    ds = data.CloudDataset(ROOT, "test", bands=bands)
    x, _ = ds[0]
    dummy = x[None].float()                        # (1, C, 512, 512): the one fixed shape used on board
    path = f"models/{run}_fp32.onnx"
    torch.onnx.export(m, dummy, path, opset_version=17,
                      input_names=["image"], output_names=["logits"],
                      do_constant_folding=True,     # pre-compute parts that never change
                      dynamo=False)                 # the classic tracing exporter
    onnx.checker.check_model(onnx.load(path))      # fails loudly if the graph is malformed
    try:                                           # optional clean-up of the graph
        from onnxsim import simplify
        simp, ok = simplify(onnx.load(path))
        if ok:
            onnx.save(simp, path)
        print("  onnxsim:", "simplified" if ok else "check failed, kept original")
    except Exception as e:
        print("  onnxsim skipped:", type(e).__name__)
    # Sidecar: everything needed to use this file correctly on board.
    meta = {"run": run, "bands": [str(b) for b in bands], "input_shape": list(dummy.shape),
            "output": "logits (1, 4, 512, 512): 0 clear, 1 thick, 2 thin, 3 shadow",
            "preprocessing": "band selection and normalization as data.CloudDataset (results/band_stats.json)",
            "tau": TAU, "rule": FROZEN["methods"][run]}
    json.dump(meta, open(f"models/{run}.json", "w"), indent=1)
    print(run, "->", path, f"{os.path.getsize(path) / 1e6:.2f} MB")
    return m, ds

MODELS = {run: export(run) for run in CAND}       # keeps the PyTorch model and the test set for Steps 3–5
```

> **What this code does:** loads each checkpoint, traces it once with a real test patch, saves the graph, checks it, optionally simplifies it, and writes a `.json` sidecar with the bands, shapes and the frozen rule.
>
> **Expected:** two files of about the Day 5 size (R4 ≈ 14.5 MB, R5 ≈ 21 MB) and no errors. `TracerWarning`s about shapes are normal.
>
> **If it fails:** `unexpected keyword argument 'dynamo'` means an older PyTorch: delete `dynamo=False`. An error naming an operation (often an activation like `hardswish`) means the opset is too old for it: try `opset_version=18`.

```
 onnxsim: simplified
R4_mnv3s_4b -> models/R4_mnv3s_4b_fp32.onnx 14.37 MB
  onnxsim: simplified
R5_effl0_13b -> models/R5_effl0_13b_fp32.onnx 20.77 MB
```

> **Result:** both exports passed the checker and `onnxsim` simplified both. **R4: 14.37 MB, R5: 20.77 MB,** in line with the Day 5 sizes (14.52 and 21.11 MB). The small gap is because the ONNX file holds only what inference needs.

## Step 3 — Does ONNX match PyTorch? (30 min)

```python
def ort_session(path, gpu=False):
    prov = ["CUDAExecutionProvider", "CPUExecutionProvider"] if gpu else ["CPUExecutionProvider"]
    return ort.InferenceSession(path, providers=prov)

def compare(run, path, gpu=False, n=50):
    m, ds = MODELS[run]
    sess = ort_session(path, gpu)
    idx = np.linspace(0, len(ds) - 1, n).astype(int)       # 50 patches spread over the test set
    max_diff, agree, total, bad = 0.0, 0, 0, 0
    for i in idx:
        x, _ = ds[i]
        xb = x[None].float()
        with torch.no_grad():
            ref = m(xb).numpy()                              # PyTorch, FP32, CPU
        out = sess.run(None, {"image": xb.numpy()})[0].astype(np.float32)
        if not np.isfinite(out).all():                       # NaN/inf: count it; max() would silently skip NaN
            bad += 1
        max_diff = max(max_diff, float(np.nan_to_num(np.abs(out - ref), nan=np.inf).max()))
        agree += int((out.argmax(1) == ref.argmax(1)).sum())   # same class per pixel?
        total += ref.shape[2] * ref.shape[3]
    return {"run": run, "file": os.path.basename(path), "provider": sess.get_providers()[0],
            "max_abs_logit_diff": max_diff, "pixel_agreement": agree / total,
            "nonfinite_patches": bad}

checks = [compare(run, f"models/{run}_fp32.onnx") for run in CAND]
pd.DataFrame(checks)
```

> **What this code does:** runs the same 50 test patches through PyTorch and through ONNX Runtime on the CPU (the Raspberry Pi path), and records the largest logit difference and the share of pixels that get the same class.
>
> **Pass (from the project plan):** max difference below **1e-3** and pixel agreement above **99.9%**. Expect something like 1e-5 and 100.000%. A difference near 1 or above points to a wrongly exported operation: stop and find it before going on.

|  | **run** | **file** | **provider** | **max\_abs\_logit\_diff** | **pixel\_agreement** |
| --: | --: | --: | --: | --: | --: |
| **0** | R4\_mnv3s\_4b | R4\_mnv3s\_4b\_fp32.onnx | CPUExecutionProvider | 0.000093 | 1.0 |
| **1** | R5\_effl0\_13b | R5\_effl0\_13b\_fp32.onnx | CPUExecutionProvider | 0.000189 | 1.0 |

> **Result: FP32 passes for both models.** The largest logit difference is 9.3e-5 (R4) and 1.9e-4 (R5), 5–10× under the 1e-3 bar, and **100% of pixels** get the same class. The differences are a little larger than the 1e-5 guess because the logits themselves are large (tens), and rounding scales with them. This is the file for the Raspberry Pi CPU path.

## Step 4 — FP16 (30 min)

```python
from onnxconverter_common import float16

for run in CAND:
    m32 = onnx.load(f"models/{run}_fp32.onnx")
    m16 = float16.convert_float_to_float16(m32, keep_io_types=True)   # weights and maths in FP16, input/output stay FP32
    p16 = f"models/{run}_fp16.onnx"
    onnx.save(m16, p16)
    print(run, "->", p16, f"{os.path.getsize(p16) / 1e6:.2f} MB")

checks += [compare(run, f"models/{run}_fp16.onnx", gpu=True) for run in CAND]
checks_df = pd.DataFrame(checks)
checks_df.to_csv("results/day08_onnx_checks.csv", index=False)
checks_df
```

> **What this code does:** converts each FP32 graph to FP16 and runs the same 50-patch comparison on the T4 GPU, where FP16 is actually used.
>
> **Pass (our engineering bar):** file about half the FP32 size; max logit difference below about **0.05** (FP16 keeps \~3 digits, so a logit of 10 can move by \~0.01) and pixel agreement above **99.5%**. Pixels that change class are the ones where two classes were almost tied, usually thin cloud vs. clear at cloud edges. Step 5 shows whether any of that reaches a tile decision.
>
> **Check the `provider` column:** it should say `CUDAExecutionProvider` for the FP16 rows. If it says CPU, the GPU runtime didn’t load; the comparison is still valid, just slow.

```
R5_effl0_13b -> models/R5_effl0_13b_fp16.onnx 10.41 MB

```

|  | **run** | **file** | **provider** | **max\_abs\_logit\_diff** | **pixel\_agreement** |
| --: | --: | --: | --: | --: | --: |
| **0** | R4\_mnv3s\_4b | R4\_mnv3s\_4b\_fp32.onnx | CPUExecutionProvider | 0.000093 | 1.000000 |
| **1** | R5\_effl0\_13b | R5\_effl0\_13b\_fp32.onnx | CPUExecutionProvider | 0.000189 | 1.000000 |
| **2** | R4\_mnv3s\_4b | R4\_mnv3s\_4b\_fp16.onnx | CUDAExecutionProvider | 0.000000 | 0.493675 |
| **3** | R5\_effl0\_13b | R5\_effl0\_13b\_fp16.onnx | CUDAExecutionProvider | 0.292485 | 0.998757 |

> **Result: R5 FP16 works; R4 FP16 is broken.**
>
> - **Sizes halved as expected:** R4 7.22 MB, R5 10.41 MB.
> - **R5 FP16:** 99.88% of pixels agree (above the 99.5% bar). The largest logit difference is 0.29, above our 0.05 guess. That bar was too strict for EfficientNet’s large logits; what counts is whether decisions change, and Step 5 shows only one tile does.
> - **R4 FP16: “0.000 difference” but only 49% agreement. Those two can’t both be true.** The model is outputting **NaN** (not-a-number). Python’s `max()` skips NaN, because every comparison with NaN is false, so the difference looked like zero. NumPy’s `argmax` over NaN returns class 0 (clear) for every pixel, so “agreement” is just the share of pixels that really are clear, about half.
> - **Why NaN:** FP16 can’t hold values above 65,504. If an activation inside the network grows past that, it becomes infinity, and the next operation (inf − inf, 0 × inf) produces NaN, which spreads to every pixel. R5’s activations stay small enough; something in R4’s MobileNetV3 doesn’t.
>
> The `compare` cell above is now fixed: it counts patches with NaN or infinity (`nonfinite_patches`) instead of hiding them. Steps 4b and 4c find the layer that overflows and keep only that part of the network in FP32.

**4b. Find where R4 breaks.**

```python
# 1. Confirm the NaN directly on one patch.
_, ds = MODELS["R4_mnv3s_4b"]
x = ds[0][0][None].float().numpy()
for prec, gpu in [("fp32", False), ("fp16", True)]:
    out = ort_session(f"models/R4_mnv3s_4b_{prec}.onnx", gpu).run(None, {"image": x})[0]
    fin = np.isfinite(out)
    print(prec, "| NaN share:", round(float(np.isnan(out).mean()), 3),
          "| inf share:", round(float(np.isinf(out).mean()), 3),
          "| largest finite value:", float(np.abs(out[fin]).max()) if fin.any() else "none")

# 2. Find the first layer whose output is NaN or infinity.
def first_nonfinite_node(path, xs):
    """Run the model with every intermediate tensor exposed as an output.
    Return the first node (in execution order) that produces NaN/inf on any input in xs,
    plus the largest value seen before it."""
    model = onnx.load(path)
    known = {o.name for o in model.graph.output}
    for node in model.graph.node:
        for name in node.output:
            if name not in known:
                model.graph.output.extend([onnx.ValueInfoProto(name=name)])   # expose it
    sess = ort.InferenceSession(model.SerializeToString(),
                                providers=["CUDAExecutionProvider", "CPUExecutionProvider"])
    names = [o.name for o in sess.get_outputs()]
    for x in xs:
        vals = dict(zip(names, sess.run(None, {"image": x})))
        big = 0.0
        for node in model.graph.node:              # ONNX stores nodes in execution order
            for name in node.output:
                v = vals.get(name)
                if v is None or not np.issubdtype(np.asarray(v).dtype, np.floating):
                    continue                       # skip shape/integer tensors
                if not np.isfinite(v).all():
                    return node, big
                big = max(big, float(np.abs(v).max()))
    return None, big

node, big = first_nonfinite_node("models/R4_mnv3s_4b_fp16.onnx", [x])
print("first NaN/inf at:", None if node is None else (node.name, node.op_type))
print("largest value before it:", round(big, 1))
```

> **What this code does:** part 1 counts NaN and infinity in R4’s FP16 output. Part 2 adds every intermediate tensor as an extra output, runs one patch, and walks the layers in order until it finds the first one whose output isn’t a normal number.
>
> **How to read it:** if the largest value before the bad layer is near 65,504, it’s an overflow, the usual case. If it is small, the NaN comes from somewhere else, such as a division by a number that rounded to 0 in FP16; note the layer type either way.

**4c. Fix: keep the overflowing layers in FP32.** The converter accepts a `node_block_list`: layers on it stay in FP32, and Cast nodes are added around them. The loop below adds the bad layer, re-converts and checks again until the output is clean. It checks on **train patches**, so nothing is chosen from test.

```python
run = "R4_mnv3s_4b"
_, bands = load_run(run)
train_ds = data.CloudDataset(ROOT, "train", bands=bands)
x_cal = [train_ds[i][0][None].float().numpy() for i in (0, 100, 200, 300)]   # 4 train patches

m32 = onnx.load(f"models/{run}_fp32.onnx")
orig = {n.name for n in m32.graph.node}
block = []
for it in range(30):
    m16 = float16.convert_float_to_float16(m32, keep_io_types=True, node_block_list=block)
    onnx.save(m16, "/tmp/try_fp16.onnx")
    node, big = first_nonfinite_node("/tmp/try_fp16.onnx", x_cal)
    if node is None:
        print(f"clean after {it} round(s); {len(block)} layer(s) kept in FP32")
        break
    if node.name in orig:          # an original layer overflowed: run it in FP32
        new = [node.name]
    else:                          # a Cast the converter added overflowed: run the layers it feeds in FP32
        new = [n.name for n in m16.graph.node if node.output[0] in n.input and n.name in orig]
    new = [n for n in new if n not in block]
    if not new:
        print("stuck at", node.name, node.op_type, "- stop and note it in the log")
        break
    block += new
    print(f"round {it}: first NaN/inf at {node.op_type} ({node.name}); keeping it in FP32")

onnx.save(m16, f"models/{run}_fp16.onnx")         # replaces the broken file
print(f"models/{run}_fp16.onnx {os.path.getsize(f'models/{run}_fp16.onnx') / 1e6:.2f} MB")
json.dump({"fp32_layers": block}, open(f"models/{run}_fp16_blocklist.json", "w"), indent=1)
```

> **What this code does:** converts to FP16, looks for the first non-finite layer, puts that layer on the FP32 list and repeats. A layer that overflows is usually followed by others in the same block, so expect a few rounds. The final list is saved next to the model, so the conversion can be repeated exactly.
>
> **Then rerun:** the Step 4 comparison for R4 FP16 (`compare("R4_mnv3s_4b", "models/R4_mnv3s_4b_fp16.onnx", gpu=True)`), then Steps 5 and 6. Expect `nonfinite_patches` 0, agreement above 99.5% and the file a little above 7.2 MB.
>
> **If it gets stuck or needs dozens of layers:** record “R4 FP16 not usable with a simple conversion” and move on. It doesn’t block the project: the Raspberry Pi path uses FP32 today and INT8 tomorrow. FP16 matters only for a GPU such as a Jetson, where TensorRT builds its own FP16 engine.

## Step 5 — Decision parity on all 200 test tiles (40 min)

The main check of the day. Recompute the tile scores with each ONNX file and compare every keep/drop decision with Day 7’s PyTorch scores at the frozen thresholds.

```python
REF = pd.read_csv("results/day07_tile_scores_test.csv")      # Day 7 PyTorch tile scores

def softmax(z):                                       # z: (4, H, W) logits
    e = np.exp(z - z.max(0, keepdims=True))           # subtract the max so exp never overflows
    return e / e.sum(0, keepdims=True)

def ort_tile_scores(run, path, gpu):
    _, ds = MODELS[run]
    sess = ort_session(path, gpu)
    rows = []
    for i in range(len(ds)):
        x, y = ds[i]
        z = sess.run(None, {"image": x[None].float().numpy()})[0][0].astype(np.float32)
        prob, y = softmax(z), y.numpy()
        valid = y != 255                              # same pixels as Day 6/7
        n = max(valid.sum(), 1)
        rows.append({"pos": ds.pos(i),
                     "hard": ((prob.argmax(0) == 0) & valid).sum() / n,   # share of pixels called clear
                     "soft": (prob[0] * valid).sum() / n})                 # mean clear probability
    return pd.DataFrame(rows)

rows, flips_all = [], []
for run in CAND:
    v = FROZEN["methods"][run]
    col = f"{run}_{v['score']}"
    for prec, gpu in [("fp32", False), ("fp16", True)]:
        s = ort_tile_scores(run, f"models/{run}_{prec}.onnx", gpu)
        d = REF[["pos", "u_true", col]].merge(s[["pos", v["score"]]], on="pos")
        d = d.rename(columns={col: "torch", v["score"]: "onnx"})
        keep_t, keep_o = d["torch"] >= v["t"], d["onnx"] >= v["t"]
        useful = d["u_true"] >= TAU
        flips = d[keep_t != keep_o]
        flips_all.append(flips.assign(run=run, precision=prec))
        rows.append({"run": run, "precision": prec, "score": v["score"], "t": v["t"], "tiles": len(d),
                     "max_score_diff": (d["onnx"] - d["torch"]).abs().max(),
                     "closest_to_t": (d["onnx"] - v["t"]).abs().min(),
                     "decision_flips": len(flips),
                     "recall_torch": (keep_t & useful).sum() / useful.sum(),
                     "recall_onnx": (keep_o & useful).sum() / useful.sum(),
                     "saved_torch": 1 - keep_t.mean(), "saved_onnx": 1 - keep_o.mean()})

parity = pd.DataFrame(rows)
parity.to_csv("results/day08_parity.csv", index=False)
display(parity.round(4))
display(pd.concat(flips_all)[["run", "precision", "pos", "u_true", "torch", "onnx"]])
```

> **What this code does:** scores every test tile with each ONNX file exactly as Day 6/7 did (same softmax, same valid pixels), applies the frozen rule, and counts the tiles whose decision differs from PyTorch. `closest_to_t` says how near the nearest tile sits to the threshold: the smaller it is, the easier a flip.
>
> **Expected:** 0 flips in all four rows, and recall/saved equal to Day 7: **R4 0.993 / 0.135, R5 0.932 / 0.230**. FP32 score differences should be around 1e-6, FP16 around 1e-3.
>
> **If a tile flips:** it will be one whose score sits within about 0.001 of t. Write down its pos, both scores and whether it is useful. Don’t change t (Rule 1): a flip under FP16 is a real deployment finding, and the fix, if needed, is to use FP32 on that hardware.

| **run** | **precision** | **score** | **t** | **tiles** | **max\_score\_diff** | **closest\_to\_t** | **decision\_flips** | **recall\_torch** | **recall\_onnx** | **saved\_torch** | **saved\_onnx** |  |
| --: | --: | --: | --: | --: | --: | --: | --: | --: | --: | --: | --: | --- |
| **0** | R4\_mnv3s\_4b | fp32 | hard | 0.045 | 200 | 0.000 | 0.0010 | 0 | 0.9932 | 0.9932 | 0.135 | 0.135 |
| **1** | R4\_mnv3s\_4b | fp16 | hard | 0.045 | 200 | 0.989 | 0.9550 | 27 | 0.9932 | 1.0000 | 0.135 | 0.000 |
| **2** | R5\_effl0\_13b | fp32 | soft | 0.130 | 200 | 0.000 | 0.0000 | 0 | 0.9315 | 0.9315 | 0.230 | 0.230 |
| **3** | R5\_effl0\_13b | fp16 | soft | 0.130 | 200 | 0.005 | 0.0016 | 1 | 0.9315 | 0.9315 | 0.230 | 0.235 |

| **run** | **precision** | **pos** | **u\_true** | **torch** | **onnx** |  |
| --: | --: | --: | --: | --: | --: | --- |
| **9** | R4\_mnv3s\_4b | fp16 | 329 | 0.056095 | 0.030636 | 1.000000 |
| **13** | R4\_mnv3s\_4b | fp16 | 598 | 0.063389 | 0.033794 | 1.000000 |
| **27** | R4\_mnv3s\_4b | fp16 | 1035 | 0.167267 | 0.041672 | 1.000000 |
| **37** | R4\_mnv3s\_4b | fp16 | 2099 | 0.011684 | 0.010960 | 1.000000 |
| **42** | R4\_mnv3s\_4b | fp16 | 2443 | 0.120010 | 0.035797 | 1.000000 |
| **44** | R4\_mnv3s\_4b | fp16 | 2566 | 0.011684 | 0.020592 | 1.000000 |
| **62** | R4\_mnv3s\_4b | fp16 | 3633 | 0.011684 | 0.011806 | 1.000000 |
| **66** | R4\_mnv3s\_4b | fp16 | 3654 | 0.107567 | 0.011486 | 1.000000 |
| **67** | R4\_mnv3s\_4b | fp16 | 3670 | 0.061886 | 0.011795 | 1.000000 |
| **68** | R4\_mnv3s\_4b | fp16 | 3672 | 0.014011 | 0.011868 | 1.000000 |
| **72** | R4\_mnv3s\_4b | fp16 | 3781 | 0.011684 | 0.011814 | 1.000000 |
| **74** | R4\_mnv3s\_4b | fp16 | 3812 | 0.011684 | 0.011105 | 1.000000 |
| **84** | R4\_mnv3s\_4b | fp16 | 4167 | 0.043541 | 0.012001 | 1.000000 |
| **85** | R4\_mnv3s\_4b | fp16 | 4188 | 0.011684 | 0.011597 | 1.000000 |
| **95** | R4\_mnv3s\_4b | fp16 | 4836 | 0.011684 | 0.025387 | 1.000000 |
| **96** | R4\_mnv3s\_4b | fp16 | 4839 | 0.039799 | 0.028164 | 1.000000 |
| **102** | R4\_mnv3s\_4b | fp16 | 5212 | 0.022842 | 0.012856 | 1.000000 |
| **103** | R4\_mnv3s\_4b | fp16 | 5213 | 0.029930 | 0.019150 | 1.000000 |
| **112** | R4\_mnv3s\_4b | fp16 | 5701 | 0.031651 | 0.023598 | 1.000000 |
| **132** | R4\_mnv3s\_4b | fp16 | 7033 | 0.063374 | 0.016529 | 1.000000 |
| **139** | R4\_mnv3s\_4b | fp16 | 11110 | 0.012997 | 0.011890 | 1.000000 |
| **140** | R4\_mnv3s\_4b | fp16 | 11113 | 0.014919 | 0.011936 | 1.000000 |
| **155** | R4\_mnv3s\_4b | fp16 | 19533 | 0.031567 | 0.039486 | 1.000000 |
| **159** | R4\_mnv3s\_4b | fp16 | 25425 | 0.011684 | 0.015053 | 1.000000 |
| **168** | R4\_mnv3s\_4b | fp16 | 33398 | 0.011684 | 0.012478 | 1.000000 |
| **176** | R4\_mnv3s\_4b | fp16 | 39813 | 0.441990 | 0.027153 | 1.000000 |
| **187** | R4\_mnv3s\_4b | fp16 | 45731 | 0.149273 | 0.019642 | 1.000000 |
| **61** | R5\_effl0\_13b | fp16 | 3631 | 0.200207 | 0.130045 | 0.128379 |

> **Result:**
>
> | Model | Flips (of 200) | Recall | Saved | Verdict |
> | --- | --- | --- | --- | --- |
> | R4 FP32 | **0** | 0.993 (= Day 7) | 0.135 (= Day 7) | ✓ the main deliverable |
> | R5 FP32 | **0** | 0.932 (= Day 7) | 0.230 (= Day 7) | ✓ |
> | R5 FP16 | 1 | 0.932 (unchanged) | 0.235 | ✓, one harmless flip |
> | R4 FP16 | 27 | 1.000 | 0.000 | ✗ NaN output (Step 4) |
>
> - **FP32 reproduces Day 7 exactly for both models.** The ONNX files on the CPU make the same 200 decisions as PyTorch, so the locked Phase 4 numbers hold for the exported models. That is the main result of the day.
> - **R5 FP16’s one flip is pos 3631:** 20% clear, so not useful. PyTorch scored it 0.13005, only 0.00005 above t = 0.13, and FP16 scored it 0.1284, so it is now dropped. That’s exactly the kind of tile Study point 5 predicted, and it flips in the harmless direction: one more cloudy tile dropped, no useful tile lost. In FP32 the same tile didn’t flip, because FP32 moved its score by about 1e-6.
> - **R4 FP16’s 27 flips are the NaN problem,** not real rounding. Every tile it scores is “100% clear” (onnx = 1.000), so it keeps all 200 tiles, saves nothing and gets a meaningless 100% recall. A filter that always keeps everything is a silent failure: without this parity check it would have looked safe.
> - **How close the nearest tiles sit:** R4’s nearest tile is 0.001 from t, R5’s 0.00005. FP32 rounding (\~1e-6) is far below both, so FP32 is safe. FP16 (\~1e-3) is not, for tiles that close.
>
> **Lesson for the write-up:** check exported models by their decisions, and check for NaN explicitly. A summary statistic like “max difference” can hide a model that is completely broken.

## Step 6 — Size and a first timing (20 min)

```python
rows = []
for run in CAND:
    x = MODELS[run][1][0][0][None].float().numpy()            # one test patch
    for prec, gpu in [("fp32", False), ("fp32", True), ("fp16", True)]:
        p = f"models/{run}_{prec}.onnx"
        sess = ort_session(p, gpu)
        for _ in range(3):                                     # warm-up: first runs set up memory and kernels
            sess.run(None, {"image": x})
        t0 = time.perf_counter()
        for _ in range(20):
            sess.run(None, {"image": x})
        rows.append({"run": run, "precision": prec, "provider": sess.get_providers()[0],
                     "MB": os.path.getsize(p) / 1e6,
                     "ms_per_tile": (time.perf_counter() - t0) / 20 * 1000})
speed = pd.DataFrame(rows)
speed.to_csv("results/day08_size_speed_kaggle.csv", index=False)
speed.round(2)
```

> **What this code does:** times 20 runs of one tile per model, precision and device, after a warm-up.
>
> **Read it carefully:** these are Kaggle numbers (a shared server CPU and a T4), not the satellite’s. They tell you the relative cost (R4 vs. R5, FP32 vs. FP16), not the real speed. Day 10 measures on the target device. Expect FP16 to be faster than FP32 on the T4, and R4 faster than R5 everywhere.

| **run** | **precision** | **provider** | **MB** | **ms\_per\_tile** |  |
| --: | --: | --: | --: | --: | --- |
| **0** | R4\_mnv3s\_4b | fp32 | CPUExecutionProvider | 14.37 | 125.30 |
| **1** | R4\_mnv3s\_4b | fp32 | CUDAExecutionProvider | 14.37 | 20.63 |
| **2** | R4\_mnv3s\_4b | fp16 | CUDAExecutionProvider | 7.22 | 7.42 |
| **3** | R5\_effl0\_13b | fp32 | CPUExecutionProvider | 20.77 | 154.66 |
| **4** | R5\_effl0\_13b | fp32 | CUDAExecutionProvider | 20.77 | 24.81 |
| **5** | R5\_effl0\_13b | fp16 | CUDAExecutionProvider | 10.41 | 11.11 |

> **Result (Kaggle, one tile of 512 × 512):**
>
> | Model | CPU FP32 | T4 FP32 | T4 FP16 | Size FP32 / FP16 |
> | --- | --- | --- | --- | --- |
> | R4 | 125 ms | 21 ms | 7 ms\* | 14.4 / 7.2 MB |
> | R5 | 155 ms | 25 ms | 11 ms | 20.8 / 10.4 MB |
>
> \* R4’s FP16 time is from the broken (NaN) file. The amount of work is the same, but re-time it after 4c: layers kept in FP32 and the added Casts will slow it a little.
>
> - **FP16 is 2.2–2.8× faster than FP32 on the T4,** as expected from its tensor cores.
> - **R4 is only about 20% faster than R5,** although it is the smaller model with 4 input bands. Most of the time goes into the U-Net decoder, which works at full 512 × 512 resolution and is the same size for both models. The encoder choice matters less than it seems. Keep this in mind for Day 10: a smaller decoder would speed things up more than a smaller encoder.
> - **For scale:** 200 tiles at 125 ms is 25 s on this CPU. The satellite’s CPU will be slower; Day 10 measures it.

## Step 7 — Save and commit (10 min)

- **Save Version → Save & Run All** so the `.onnx` files become notebook output. On Day 9 you attach that version as input; the files are not in git.
- From your laptop, commit `models/*.json`, `.gitignore` and `results/day08_*.csv`.

## End-of-day checks

- [ ] Four `.onnx` files (R4, R5 × FP32, FP16) and two `.json` sidecars
- [ ] FP32 vs. PyTorch: max logit difference < 1e-3, pixel agreement > 99.9%
- [ ] FP16: about half the size, max difference < \~0.05, agreement > 99.5%
- [ ] **0 decision flips on 200 test tiles**, or every flip listed and explained
- [ ] Recall and saving reproduce Day 7 exactly
- [ ] `.onnx` ignored by git; checks and parity tables committed
- [ ] No threshold or weight changed

## Lab log

| Field | Entry |
| --- | --- |
| Hours worked |  |
| File sizes: R4 FP32 / FP16, R5 FP32 / FP16 (MB) | R4 14.37 / 7.22; R5 20.77 / 10.41 |
| FP32 vs. PyTorch: max diff, pixel agreement | R4 9.3e-5, 100%; R5 1.9e-4, 100% (pass) |
| FP16 vs. PyTorch: max diff, pixel agreement | R5 0.29, 99.88% (pass on agreement). R4 NaN output (“0.000”, 49%): broken; fix in 4c |
| Decision flips on 200 test tiles (FP32, FP16) | FP32: 0 and 0. FP16: R5 1 (pos 3631, not useful, 0.00005 above t); R4 27 (NaN) |
| Recall / saved reproduced? (R4, R5) | FP32 yes, exactly: R4 0.993 / 0.135, R5 0.932 / 0.230. R5 FP16 0.932 / 0.235. R4 FP16 keeps everything (0.000 saved) |
| Closest tile to t (R4, R5) | R4 0.0010; R5 0.00005 (pos 3631) |
| Kaggle timing: ms per tile (R4, R5; CPU FP32, T4 FP16) | R4: CPU 125, T4 FP32 21, T4 FP16 7 (NaN file). R5: 155, 25, 11 |
| Problems and fixes | R4 FP16 outputs NaN; `compare` hid it because Python’s max() skips NaN. Fixed `compare` to count non-finite patches; added 4b (find the layer) and 4c (keep it in FP32) |
| First task tomorrow | Run 4b and 4c, re-check R4 FP16 (Steps 4–6); then Day 9 INT8 from the FP32 files |

## Self-test

- **1. Why is the input shape fixed at 1 × C × 512 × 512 instead of dynamic?**
  - Every tile on board has the same size, and a fixed shape lets the runtime plan memory and choose faster kernels. Dynamic shapes add flexibility nobody needs on the satellite.
- **2. FP32 ONNX differs from PyTorch by 2e-5. Is that a bug?**
  - No. Different kernels add numbers in a different order, so the last digits change. A bug shows up as differences near 1 or a visibly different mask.
- **3. FP16 changes 0.3% of pixels but no tile decision. Which result matters for the mission?**
  - The tile decisions: the filter only outputs keep or drop. Pixel changes matter only if they move a tile’s score across t.
- **4. Why keep the input and output in FP32 when converting to FP16?**
  - So the preprocessing and the tile-score code don’t change, and the softmax and averaging stay precise. Only the network’s inside runs in half precision.
- **5. Why not commit the `.onnx` files to git?**
  - They are large binaries that change with every re-export and bloat the repository’s history forever. The notebook output stores them; git stores the code and the sidecar that reproduces them.

**Tomorrow (Day 9):** INT8 static quantization with ONNX Runtime (QDQ format, per-channel weights), calibrated on 200 train patches (never test), then the same parity checks. INT8 is the first step where a few decisions may really flip.
