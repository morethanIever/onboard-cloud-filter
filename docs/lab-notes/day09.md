# Day 09 — INT8: a quarter of the size, the same decisions?

Dec 25, 2026

By tonight both candidates have INT8 versions made with ONNX Runtime static quantization, calibrated on 200 **train** patches. You have tried three calibration methods, **picked one per model on val**, and tested the pick on the 200 test tiles once. You know how many keep/drop decisions INT8 changes, whether recall stays at or above the plan’s 98% bar, and how much smaller and faster INT8 is on a CPU. **Checkpoint:** `models/R4_mnv3s_4b_int8.onnx`, `results/day09_val_calibration.csv` and `results/day09_test.csv`.

| Block | Time |
| --- | --- |
| Study | 40 min |
| Step 1 — Setup | 20 min |
| Step 2 — FP32 reference on val and test | 20 min |
| Step 3 — Quantize: 3 calibration methods × 2 models | 40 min |
| Step 4 — Choose the calibration on val | 30 min |
| Step 5 — Test the choice once | 20 min |
| Step 6 — Size and CPU speed | 15 min |
| Step 7 — Save and commit | 10 min |
| Checks and lab log | 20 min |

## Before you start

- **R4 FP16 (Day 8 4b/4c)** isn’t needed today: INT8 starts from the FP32 files, which passed every check. Finish it when you have time.
- **What INT8 is for:** the Raspberry Pi (CPU) path. It is the format most likely to fit a small on-board computer, and the one most likely to change decisions, so today’s checks are stricter than yesterday’s.

## Rules for today

1. **Calibrate on train, choose on val, report on test.** Calibration data comes from train; the choice between calibration methods is made on val; test is run once, on the chosen model only. Each set has one job.
2. **The selection rule is fixed before running** (Step 4). Don’t change it after seeing the numbers.
3. **Thresholds stay frozen.** If INT8 moves scores so much that recall drops below 98%, that is the finding. Re-tuning t for INT8 would be a new version that needs its own val choice and a fresh test.
4. **The reference is the FP32 ONNX model,** which Day 8 showed makes the same decisions as PyTorch. “Flips” today means INT8 vs. FP32.

## Study (40 min)

**1. What INT8 quantization does.** Each FP32 tensor is replaced by 8-bit integers plus two numbers: a *scale* and a *zero point*. A value v is stored as q = round(v / scale) + zero\_point, with q between −128 and 127, and read back as (q − zero\_point) × scale. So 256 evenly spaced levels cover the range the tensor uses. The model becomes 4× smaller, and integer maths is much cheaper on CPUs and accelerators.

**2. Weights vs. activations.** Weights are known in advance, so their range is exact. Activations (the values flowing between layers) depend on the input, so their range must be measured by running sample inputs through the model: that is **calibration**. *Static* quantization fixes activation ranges once, from calibration. *Dynamic* quantization measures them at run time; it’s simpler but slower and works poorly for conv nets.

**3. Per-channel weights.** With one scale for a whole weight tensor, a single channel with large weights forces a coarse scale on all the others. Per-channel gives each output channel its own scale. This matters most for depthwise convolutions, which MobileNet and EfficientNet are full of; without it, accuracy often collapses.

**4. Three ways to choose an activation range.**

- **MinMax:** the smallest and largest value seen. Simple, but one extreme value stretches the range and wastes most of the 256 levels.
- **Percentile:** ignores the most extreme values (here the top 0.001%), giving finer steps for the typical ones; the rare outliers get clipped.
- **Entropy:** picks the clipping range that keeps the distribution of values as close as possible to the original (KL divergence). It often works best for activations with long tails.

Which one is best depends on the model, so the plan says to try all three and keep the best, and “best” is judged on val (Rule 1).

**5. Why calibrate on train.** Calibration is a kind of fitting: it sets numbers from data. Using test patches would let test information into the model; using val would leave val nothing independent to choose with. Train is already “used”, so it costs nothing.

**6. QDQ format.** ONNX Runtime writes the quantized model as the original graph with QuantizeLinear/DequantizeLinear (Q/DQ) pairs around each layer. Runtimes that support INT8 fuse each Q–layer–DQ pattern into an integer kernel; TensorRT reads the same file for a Jetson. Today uses signed INT8 for weights and activations (S8S8), ONNX Runtime’s recommended default for CPUs.

**7. What to expect.** Pixel classes change mostly where two classes were nearly tied: cloud edges and thin cloud. A tile decision changes only if its score moves across t. Day 8 showed R5 has a tile 0.00005 from its t and R4 one 0.001 from its t, so expect a few flips, more than FP16 had. The plan’s bar: recall must stay at or above 98%; QAT (retraining with quantization in the loop) is needed only if INT8 loses more than 2 mIoU points.

## Step 1 — Setup (20 min)

**1a. Session.** Attach the cache dataset, the `cloud-grid` version (for `load_run` and the bands), and the **Day 8 output version** (for the `.onnx` files). Turn **GPU T4 on** anyway: `load_run` moves models to the GPU, and Kaggle’s CPU-only image has a PyTorch without CUDA, so it fails there. All of today’s ONNX work still runs on the CPU. Run the `!pip` cell from 1b first, then Day 5 Step 1b and 1d and the cell that defines `load_run`.

**1b. Bring in the FP32 models and set up.**

```python
!pip -q install onnx onnxruntime segmentation-models-pytorch timm   # smp and timm: needed by src/models.py in a new notebook
!find /kaggle/input -name "*_fp32.onnx"           # where the Day 8 files are
```

```python
import os, json, time, glob, shutil
import numpy as np, pandas as pd
import onnx, onnxruntime as ort
from onnxruntime.quantization import (quantize_static, quant_pre_process, CalibrationDataReader,
                                      QuantFormat, QuantType, CalibrationMethod)

os.makedirs("models", exist_ok=True)
for f in glob.glob("/kaggle/input/**/models/*_fp32.onnx", recursive=True):
    shutil.copy(f, "models/")                     # copy Day 8's FP32 files into the working folder
print(sorted(os.listdir("models")))

if not os.path.exists("results/day06_thresholds.json"):   # not in this clone? take it from an attached output
    os.makedirs("results", exist_ok=True)
    shutil.copy(glob.glob("/kaggle/input/**/day06_thresholds.json", recursive=True)[0], "results/")
print("onnxruntime", ort.__version__)

FROZEN = json.load(open("results/day06_thresholds.json"))
TAU = FROZEN["tau"]
CAND = ["R4_mnv3s_4b", "R5_effl0_13b"]
BANDS = {run: load_run(run)[1] for run in CAND}  # which input bands each model uses
DS = {(run, s): data.CloudDataset(ROOT, s, bands=BANDS[run]) for run in CAND for s in ("train", "val", "test")}
```

> **What this code does:** installs the CPU runtime, copies the two FP32 models from the Day 8 output, loads the frozen thresholds and builds the train, val and test datasets for each model. Expect `R4_mnv3s_4b_fp32.onnx` and `R5_effl0_13b_fp32.onnx` in the list.

&#91;'R4\_mnv3s\_4b\_fp32.onnx', 'R5\_effl0\_13b\_fp32.onnx'\]

onnxruntime 1.32.0

## Step 2 — FP32 reference on val and test (20 min)

One function scores a whole split with any ONNX file. It returns the tile scores (as Day 6–8) and a confusion matrix for mIoU.

```python
def softmax(z):                                    # z: (4, H, W)
    e = np.exp(z - z.max(0, keepdims=True))
    return e / e.sum(0, keepdims=True)

def run_split(run, path, split):
    ds = DS[(run, split)]
    sess = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
    cm = np.zeros((4, 4), np.int64)                # rows = true class, columns = predicted class
    rows = []
    for i in range(len(ds)):
        x, y = ds[i]
        y = y.numpy().astype(np.int64)
        z = sess.run(None, {"image": x[None].float().numpy()})[0][0].astype(np.float32)
        if not np.isfinite(z).all():                 # lesson from Day 8: fail loudly on NaN/inf
            raise ValueError(f"{path}: non-finite output on {split} tile {i}")
        prob = softmax(z)
        pred = prob.argmax(0)
        valid = y != 255
        n = max(valid.sum(), 1)
        cm += np.bincount(4 * y[valid] + pred[valid], minlength=16).reshape(4, 4)
        rows.append({"pos": ds.pos(i), "u_true": ((y == 0) & valid).sum() / n,
                     "hard": ((pred == 0) & valid).sum() / n,      # share of pixels called clear
                     "soft": (prob[0] * valid).sum() / n})         # mean clear probability
    return pd.DataFrame(rows), cm

def miou(cm):
    inter = np.diag(cm)
    union = cm.sum(0) + cm.sum(1) - inter
    return float((inter / np.maximum(union, 1)).mean())

REF = {}
for run in CAND:
    for split in ("val", "test"):
        REF[(run, split)] = run_split(run, f"models/{run}_fp32.onnx", split)
        print(run, split, "FP32 mIoU:", round(miou(REF[(run, split)][1]), 4))
```

> **What this code does:** runs the FP32 model over all val and test tiles on the CPU. It keeps each tile’s scores and adds every pixel to a 4 × 4 confusion matrix, from which mIoU is the mean over classes of correct ÷ (true + predicted − correct).
>
> **Expected:** about 1–2 minutes per model and split. The test mIoU should be close to Day 4’s grid values (R4 0.667, R5 0.678); small differences come from counting pixels over the whole set instead of averaging per batch.

```

R4_mnv3s_4b val FP32 mIoU: 0.6562
R4_mnv3s_4b test FP32 mIoU: 0.6675
R5_effl0_13b val FP32 mIoU: 0.6871
R5_effl0_13b test FP32 mIoU: 0.6778
```

## Step 3 — Quantize: 3 calibration methods × 2 models (40 min)

```python
class PatchReader(CalibrationDataReader):
    """Feeds calibration patches to ONNX Runtime one at a time, in chunks (see CalibStridedMinMax)."""
    def __init__(self, ds, idx):
        self.ds, self.idx = ds, list(idx)
        self.set_range(0, len(self.idx))
    def __len__(self):
        return len(self.idx)
    def set_range(self, start_index, end_index):    # ONNX Runtime calls this before each chunk
        self.i, self.end = start_index, end_index
    def get_next(self):
        if self.i >= self.end:
            return None                            # None ends the current chunk
        x, _ = self.ds[self.idx[self.i]]
        self.i += 1
        return {"image": x[None].float().numpy()}

rng = np.random.default_rng(0)
CAL_IDX = rng.choice(len(DS[(CAND[0], "train")]), 200, replace=False)   # 200 TRAIN patches, same for both models

METHODS = {"minmax": CalibrationMethod.MinMax,
           "entropy": CalibrationMethod.Entropy,
           "percentile": CalibrationMethod.Percentile}

for run in CAND:
    pre = f"models/{run}_fp32_pre.onnx"
    quant_pre_process(f"models/{run}_fp32.onnx", pre)   # shape inference + graph clean-up before quantizing
    for name, method in METHODS.items():
        t0 = time.time()
        out = f"models/{run}_int8_{name}.onnx"
        quantize_static(pre, out, PatchReader(DS[(run, "train")], CAL_IDX),
                        quant_format=QuantFormat.QDQ,
                        per_channel=True,                     # one scale per output channel
                        activation_type=QuantType.QInt8,
                        weight_type=QuantType.QInt8,
                        calibrate_method=method,
                        extra_options={"CalibStridedMinMax": 10,     # calibrate in chunks of 10 patches (all methods)
                                       "CalibPercentile": 99.999})
        print(f"{run} {name:10s} {os.path.getsize(out) / 1e6:5.2f} MB  {time.time() - t0:5.0f} s")
```

> **What this code does:** prepares each FP32 graph for quantization, then writes three INT8 versions, one per calibration method, all from the same 200 train patches. `CalibStridedMinMax: 10` makes ONNX Runtime calibrate in chunks of 10 patches and merge the results (despite its name it works for all three methods). Without it, Entropy and Percentile keep every patch’s full activations in memory, which at 512 × 512 needs tens of GB. The reader’s `__len__` and `set_range` are what make the chunking possible.
>
> **Expected:** files about a quarter of FP32 (R4 ≈ 3.7 MB, R5 ≈ 5.5 MB; a little more for the Q/DQ nodes). MinMax takes a few minutes; Entropy and Percentile take longer because they build histograms.
>
> **If it runs out of memory:** change the chunk to 5 (200 must divide evenly by it). **If Entropy takes more than \~20 minutes per model:** stop it and continue with the other two; note it in the log.
>
> **Why not `CalibMaxIntermediateOutputs`** (the first version of this cell): in ONNX Runtime 1.32 that option makes MinMax throw away its data every 10 patches without using it, so the run ends with “No data is collected”, and the Entropy/Percentile calibrators ignore it.

```
R4_mnv3s_4b minmax      3.96 MB     61 s
Number of tensors : 166
Number of histogram bins : 128 (The number may increase depends on the data it collects)
Number of quantized bins : 128
R4_mnv3s_4b entropy     3.96 MB    262 s
Number of tensors : 166
Number of histogram bins : 2048
Percentile : (0.0010000000000047748,99.999)
R4_mnv3s_4b percentile  3.96 MB    200 s
R5_effl0_13b minmax      5.65 MB     91 s
Number of tensors : 120
Number of histogram bins : 128 (The number may increase depends on the data it collects)
Number of quantized bins : 128
R5_effl0_13b entropy     5.65 MB    405 s
Number of tensors : 120
Number of histogram bins : 2048
Percentile : (0.0010000000000047748,99.999)
R5_effl0_13b percentile  5.65 MB    331 s
```

> **Result:** all six files were written. **R4: 3.96 MB, R5: 5.65 MB,** 3.6–3.7× smaller than FP32; the Q/DQ nodes and per-channel scales take the rest. MinMax took 1–1.5 min, Percentile 3–5.5 min and Entropy 4.5–7 min per model, all well inside the estimate. R4 has more quantized tensors (166 vs. 120) because MobileNetV3 has more, smaller layers.

## Step 4 — Choose the calibration on val (30 min)

**The selection rule, fixed before running (Rule 2).** For each model, among the three INT8 versions:

1. Discard any that loses more than 2 mIoU points against FP32 (this check was in the text from the start but missing from the code on the first run; see the result below), has non-finite outputs, or has val useful-tile recall below **0.98** (the plan’s bar).
2. Choose the one that **loses the fewest useful val tiles** compared with FP32.
3. Ties: fewest decision flips of any kind, then highest val mIoU.

If every version loses more than **2 mIoU points** against FP32 on val, INT8 PTQ has failed for that model, and the plan’s next step is QAT (a separate day).

```python
def compare_to_ref(run, name, df, cm, split):
    rule = FROZEN["methods"][run]
    ref_df, ref_cm = REF[(run, split)]
    keep, keep_ref = df[rule["score"]] >= rule["t"], ref_df[rule["score"]] >= rule["t"]
    useful = df["u_true"] >= TAU
    return {"run": run, "model": name, "split": split,
            "mIoU": miou(cm), "mIoU_drop_pts": 100 * (miou(ref_cm) - miou(cm)),
            "max_score_diff": (df[rule["score"]] - ref_df[rule["score"]]).abs().max(),
            "flips": int((keep != keep_ref).sum()),
            "useful_lost": int((useful & keep_ref & ~keep).sum()),     # FP32 kept it, INT8 drops it
            "useful_gained": int((useful & ~keep_ref & keep).sum()),   # FP32 dropped it, INT8 keeps it
            "recall": (keep & useful).sum() / useful.sum(), "saved": 1 - keep.mean()}

rows, VAL = [], {}
for run in CAND:
    rows.append(compare_to_ref(run, "fp32", *REF[(run, "val")], "val"))
    for name in METHODS:
        try:
            VAL[(run, name)] = run_split(run, f"models/{run}_int8_{name}.onnx", "val")
            rows.append(compare_to_ref(run, name, *VAL[(run, name)], "val"))
        except ValueError as e:                    # non-finite output: discarded by rule 1
            print("discarded:", e)
val_tab = pd.DataFrame(rows)
val_tab.to_csv("results/day09_val_calibration.csv", index=False)
display(val_tab.round(4))

# Apply the rule.
CHOSEN = {}
for run in CAND:
    c = val_tab[(val_tab.run == run) & (val_tab.model != "fp32") & (val_tab.recall >= 0.98) & (val_tab.mIoU_drop_pts <= 2)]
    c = c.sort_values(["useful_lost", "flips", "mIoU"], ascending=[True, True, False])
    CHOSEN[run] = c.iloc[0]["model"] if len(c) else None
    print(run, "->", CHOSEN[run])
```

> **What this code does:** scores all 200 val tiles with each INT8 version and compares every decision with the FP32 reference. `useful_lost` is the number that matters most: a tile FP32 would have downlinked and INT8 would throw away. `useful_gained` is the opposite and is harmless. The last part applies the rule mechanically, so you can’t be tempted to pick by eye.
>
> **Read it like this:** expect 0–3 flips per version and an mIoU drop well under 1 point. Look at which method wins for each model: MobileNetV3 often prefers Percentile or Entropy, because hard-swish layers produce a few large outliers that stretch MinMax ranges.

| **run** | **model** | **split** | **mIoU** | **mIoU\_drop\_pts** | **max\_score\_diff** | **flips** | **useful\_lost** | **useful\_gained** | **recall** | **saved** |  |
| --: | --: | --: | --: | --: | --: | --: | --: | --: | --: | --: | --- |
| **0** | R4\_mnv3s\_4b | fp32 | val | 0.6562 | 0.0000 | 0.0000 | 0 | 0 | 0 | 0.9929 | 0.105 |
| **1** | R4\_mnv3s\_4b | minmax | val | 0.1304 | 52.5852 | 0.9906 | 21 | 0 | 1 | 1.0000 | 0.000 |
| **2** | R4\_mnv3s\_4b | entropy | val | 0.1882 | 46.8007 | 0.9861 | 21 | 0 | 1 | 1.0000 | 0.000 |
| **3** | R4\_mnv3s\_4b | percentile | val | 0.4541 | 20.2153 | 0.9864 | 22 | 1 | 1 | 0.9929 | 0.015 |
| **4** | R5\_effl0\_13b | fp32 | val | 0.6871 | 0.0000 | 0.0000 | 0 | 0 | 0 | 0.9929 | 0.190 |
| **5** | R5\_effl0\_13b | minmax | val | 0.6749 | 1.2200 | 0.3589 | 6 | 0 | 0 | 0.9929 | 0.160 |
| **6** | R5\_effl0\_13b | entropy | val | 0.6829 | 0.4194 | 0.1776 | 6 | 0 | 0 | 0.9929 | 0.180 |
| **7** | R5\_effl0\_13b | percentile | val | 0.6802 | 0.6833 | 0.2916 | 5 | 0 | 0 | 0.9929 | 0.175 |

```
R4_mnv3s_4b -> entropy
R5_effl0_13b -> percentile
```

> **Result: R5 quantizes well; R4 collapses, and the selection code let it through.**
>
> | Val (200 tiles) | mIoU | Drop (pts) | Flips | Useful lost | Recall | Saved |
> | --- | --- | --- | --- | --- | --- | --- |
> | R4 FP32 | 0.656 | — | — | — | 0.993 | 0.105 |
> | R4 MinMax | 0.130 | **52.6** | 21 | 0 | 1.000 | **0.000** |
> | R4 Entropy | 0.188 | **46.8** | 21 | 0 | 1.000 | **0.000** |
> | R4 Percentile | 0.454 | **20.2** | 22 | 1 | 0.993 | 0.015 |
> | R5 FP32 | 0.687 | — | — | — | 0.993 | 0.190 |
> | R5 MinMax | 0.675 | 1.2 | 6 | 0 | 0.993 | 0.160 |
> | R5 Entropy | 0.683 | 0.4 | 6 | 0 | 0.993 | 0.180 |
> | **R5 Percentile** | 0.680 | 0.7 | **5** | 0 | 0.993 | 0.175 |
>
> - **R5:** all three methods work. mIoU drops by 0.4–1.2 points (under the 2-point bar), no useful val tile is lost, and 5–6 cloudy tiles move from “drop” to “keep”. Percentile has the fewest flips, so the rule picks it. Entropy would have been nearly identical.
> - **R4: every version is broken.** mIoU falls to 0.13–0.45; the masks are mostly wrong. MinMax and Entropy now call almost every pixel clear, so the filter keeps all 200 tiles (saved 0.000).
> - **That is why the code picked R4 Entropy.** A filter that keeps everything can’t lose a useful tile: recall 1.000 and “useful lost 0” look perfect. **This is the same silent failure as R4 FP16 on Day 8,** and my selection rule had the same blind spot: it checked recall but not whether the filter still filters. Step 4 had already said that a drop of more than 2 mIoU points means PTQ has failed; the code just didn’t apply it. **That check is now added to rule 1 and to the code above,** and with it R4 gets no INT8 version.
> - **Why R4 and not R5?** The same model overflowed FP16 (values above 65,504) on Day 8. That points to a few layers in R4 with extremely large activations. INT8 has only 256 levels per tensor; if one tensor’s range is enormous, almost all of its ordinary values round to the same level and the information is lost. R5 has no such layers. Step 5b checks this directly and tries a fix.
>
> **Lesson for the write-up:** both reduced-precision failures (FP16 NaN, INT8 collapse) looked *safe* by the recall metric, because a filter that keeps everything never loses a useful tile. Any check of a filter must also check that it still drops something.

## Step 5 — Test the chosen versions once (20 min)

```python
rows = []
for run in CAND:
    rows.append(compare_to_ref(run, "fp32", *REF[(run, "test")], "test"))
    if CHOSEN[run] is None:
        print(run, ": no INT8 version passed val; nothing to test")
        continue
    name = CHOSEN[run]
    shutil.copy(f"models/{run}_int8_{name}.onnx", f"models/{run}_int8.onnx")   # the deliverable
    df, cm = run_split(run, f"models/{run}_int8.onnx", "test")
    rows.append(compare_to_ref(run, f"int8 ({name})", df, cm, "test"))
    lost = df[(df["u_true"] >= TAU) & (REF[(run, "test")][0][FROZEN["methods"][run]["score"]] >= FROZEN["methods"][run]["t"])
              & (df[FROZEN["methods"][run]["score"]] < FROZEN["methods"][run]["t"])]
    if len(lost):
        print(run, "useful test tiles lost by INT8:", lost["pos"].tolist())
test_tab = pd.DataFrame(rows)
test_tab.to_csv("results/day09_test.csv", index=False)
test_tab.round(4)
```

> **What this code does:** runs only the chosen INT8 version on test, saves it under the final name `models/<run>_int8.onnx`, and compares it with FP32, whose test numbers equal Day 7 (R4 0.993 / 0.135, R5 0.932 / 0.230). It lists any useful tile that INT8 loses and FP32 didn’t.
>
> **Pass:** recall at or above **0.98**, mIoU drop under **2 points**. For R4 that means losing at most one more useful tile than FP32 (146 useful tiles: 2 lost = 98.6%, 3 lost = 97.9%). R5 is already below 0.98 in FP32, so for R5 report the change against FP32, not the bar.

| **run** | **model** | **split** | **mIoU** | **mIoU\_drop\_pts** | **max\_score\_diff** | **flips** | **useful\_lost** | **useful\_gained** | **recall** | **saved** |  |
| --: | --: | --: | --: | --: | --: | --: | --: | --: | --: | --: | --- |
| **0** | R4\_mnv3s\_4b | fp32 | test | 0.6675 | 0.0000 | 0.0000 | 0 | 0 | 0 | 0.9932 | 0.135 |
| **1** | R4\_mnv3s\_4b | int8 (entropy) | test | 0.1877 | 47.9875 | 0.9867 | 28 | 0 | 1 | 1.0000 | 0.005 |
| **2** | R5\_effl0\_13b | fp32 | test | 0.6778 | 0.0000 | 0.0000 | 0 | 0 | 0 | 0.9315 | 0.230 |
| **3** | R5\_effl0\_13b | int8 (percentile) | test | 0.6738 | 0.3971 | 0.1291 | 1 | 0 | 1 | 0.9384 | 0.225 |

> **Result:**
>
> | Test (200 tiles) | mIoU | Drop (pts) | Flips vs. FP32 | Recall | Saved |
> | --- | --- | --- | --- | --- | --- |
> | R4 FP32 | 0.668 | — | — | 0.993 | 0.135 |
> | R4 INT8 (Entropy) | 0.188 | 48.0 | 28 | 1.000 | 0.005 |
> | R5 FP32 | 0.678 | — | — | 0.932 | 0.230 |
> | **R5 INT8 (Percentile)** | 0.674 | **0.4** | **1** | 0.938 | 0.225 |
>
> - **FP32 matches earlier days** (R4 0.668, R5 0.678 mIoU; recall and saving equal Day 7), so the reference is right.
> - **R5 INT8 passes:** it loses 0.4 mIoU points and changes one tile decision out of 200. That tile is a useful one that FP32 dropped and INT8 keeps, so recall goes from 136 to 137 of 146. Treat that as noise, not an improvement. **R5 INT8 (5.65 MB) is a valid deliverable.**
> - **R4 INT8 fails on test exactly as on val:** it keeps 199 of 200 tiles. With the corrected rule it would not have been tested at all. Report it as a failure and don’t use it; `models/R4_mnv3s_4b_int8.onnx` from this step is the broken file and Step 5b replaces or removes it.

## Step 5b — Can R4 INT8 be rescued? (45 min)

R4 is the lead model, so it’s worth one targeted attempt. The idea: find the layers with extreme activation ranges and leave only those in FP32 (*mixed precision*), quantizing everything else. As before: measure on train patches, choose on val with the corrected rule, test once.

**5b-1. Find the extreme layers.**

```python
def activation_ranges(path, xs):
    """Largest |value| of every intermediate tensor over the inputs xs (FP32 model)."""
    model = onnx.load(path)
    known = {o.name for o in model.graph.output}
    producer = {}
    for node in model.graph.node:
        for name in node.output:
            producer[name] = node
            if name not in known:
                model.graph.output.extend([onnx.ValueInfoProto(name=name)])   # expose every tensor
    sess = ort.InferenceSession(model.SerializeToString(), providers=["CPUExecutionProvider"])
    names = [o.name for o in sess.get_outputs()]
    big = {}
    for x in xs:
        for name, v in zip(names, sess.run(None, {"image": x})):
            v = np.asarray(v)
            if name in producer and np.issubdtype(v.dtype, np.floating) and v.size:
                big[name] = max(big.get(name, 0.0), float(np.abs(v).max()))
    return pd.DataFrame([{"tensor": n, "node": producer[n].name, "op": producer[n].op_type, "max_abs": m}
                         for n, m in big.items()]).sort_values("max_abs", ascending=False)

def train_x(run, k=4):                              # the first k calibration patches (TRAIN)
    return [DS[(run, "train")][int(i)][0][None].float().numpy() for i in CAL_IDX[:k]]

rng_r4 = activation_ranges("models/R4_mnv3s_4b_fp32_pre.onnx", train_x("R4_mnv3s_4b"))
rng_r5 = activation_ranges("models/R5_effl0_13b_fp32_pre.onnx", train_x("R5_effl0_13b"))
print("typical (median) max |activation|: R4", round(rng_r4.max_abs.median(), 1),
      "| R5", round(rng_r5.max_abs.median(), 1))
print("largest: R4", f"{rng_r4.max_abs.max():.3g}", "| R5", f"{rng_r5.max_abs.max():.3g}")
display(rng_r4.head(15))
```

> **What this code does:** runs the FP32 model (the pre-processed version, so node names match what the quantizer sees) on 4 train patches with every intermediate tensor exposed, and records each tensor’s largest absolute value. It compares R4 with R5.
>
> **What to look for:** if R4’s largest values are thousands of times its median, and R5 has nothing like it, that confirms the cause. Note which layer types appear at the top: in MobileNetV3, typical suspects are the squeeze-and-excitation blocks, the hard-swish activations, or the first decoder layers.

```
typical (median) max |activation|: R4 8.9 | R5 12.3
largest: R4 381 | R5 156

```

|  | **tensor** | **node** | **op** | **max\_abs** |
| --: | --: | --: | --: | --: |
| **54** | /encoder/model/blocks.2/blocks.2.2/conv\_dw/Con... | /encoder/model/blocks.2/blocks.2.2/conv\_dw/Conv | Conv | 380.608368 |
| **13** | /encoder/model/blocks.1/blocks.1.0/conv\_pw/Con... | /encoder/model/blocks.1/blocks.1.0/conv\_pw/Conv | Conv | 219.885315 |
| **56** | /encoder/model/blocks.2/blocks.2.2/bn2/act/Har... |  | Mul | 209.963120 |
| **64** | /encoder/model/blocks.2/blocks.2.2/Add\_output\_0 | /encoder/model/blocks.2/blocks.2.2/Add | Add | 89.659576 |
| **14** | /encoder/model/blocks.1/blocks.1.0/bn1/act/Rel... | /encoder/model/blocks.1/blocks.1.0/bn1/act/Relu | Relu | 85.853012 |
| **133** | /encoder/model/blocks.5/blocks.5.0/conv/Conv\_o... | /encoder/model/blocks.5/blocks.5.0/conv/Conv | Conv | 81.420090 |
| **50** | /encoder/model/blocks.2/blocks.2.1/Add\_output\_0 | /encoder/model/blocks.2/blocks.2.1/Add | Add | 74.581398 |
| **49** | /encoder/model/blocks.2/blocks.2.1/conv\_pwl/Co... | /encoder/model/blocks.2/blocks.2.1/conv\_pwl/Conv | Conv | 74.344269 |
| **42** | /encoder/model/blocks.2/blocks.2.1/bn2/act/Har... |  | Mul | 64.619972 |
| **40** | /encoder/model/blocks.2/blocks.2.1/conv\_dw/Con... | /encoder/model/blocks.2/blocks.2.1/conv\_dw/Conv | Conv | 64.619972 |
| **12** | /encoder/model/blocks.0/blocks.0.0/conv\_pw/Con... | /encoder/model/blocks.0/blocks.0.0/conv\_pw/Conv | Conv | 62.627769 |
| **149** | /decoder/blocks.2/Concat\_1\_output\_0 | /decoder/blocks.2/Concat\_1 | Concat | 62.627769 |
| **51** | /encoder/model/blocks.2/blocks.2.2/conv\_pw/Con... | /encoder/model/blocks.2/blocks.2.2/conv\_pw/Conv | Conv | 56.694881 |
| **65** | /encoder/model/blocks.3/blocks.3.0/conv\_pw/Con... | /encoder/model/blocks.3/blocks.3.0/conv\_pw/Conv | Conv | 56.614468 |
| **68** | /encoder/model/blocks.3/blocks.3.0/conv\_dw/Con... | /encoder/model/blocks.3/blocks.3.0/conv\_dw/Conv | Conv | 55.231564 |

> **Result: my overflow explanation was wrong.**
>
> - **R4’s activations are not extreme.** The typical tensor peaks at 8.9 and the largest at 381. R5: 12.3 and 156. FP16 tops out at 65,504, so **nothing in R4 comes near overflowing.** The FP16 NaN and the INT8 collapse have some other cause.
> - **R4 is somewhat “spikier” than R5:** its largest tensor is 43× its median, against 13× for R5. The top tensors are all in encoder stage 2 (`blocks.2.x`): a depthwise conv (381), hard-swish outputs (210) and residual Adds (90). That costs INT8 some resolution there: with 256 levels over ±381, one step is about 3. But it isn’t the 1,000× outlier that would explain a total collapse, especially since Percentile, which clips outliers, also fails.
> - **Notice the empty `node` cells:** the hard-swish `Mul` nodes have no name. They can’t be put on an exclusion list by name, which matters for any fix that excludes layers.

**5b-2. Re-quantize with those layers kept in FP32, and evaluate on val.**

```python
m = onnx.load("models/R4_mnv3s_4b_fp32_pre.onnx")
cut = 100 * rng_r4.max_abs.median()                   # "extreme" = more than 100x the typical range
hot = set(rng_r4.loc[rng_r4.max_abs > cut, "tensor"])
# Exclude the nodes that produce a hot tensor AND the nodes that read it,
# otherwise the reader would quantize it again at its input.
exclude = sorted({n.name for n in m.graph.node if set(n.output) & hot or set(n.input) & hot})
print(f"cut-off {cut:.0f}: {len(hot)} hot tensors, {len(exclude)} of {len(m.graph.node)} nodes kept in FP32")

rows = [r for r in val_tab.to_dict("records") if r["run"] == "R4_mnv3s_4b" and r["model"] == "fp32"]
for name, method in METHODS.items():
    out = f"models/R4_mnv3s_4b_int8x_{name}.onnx"
    quantize_static("models/R4_mnv3s_4b_fp32_pre.onnx", out,
                    PatchReader(DS[("R4_mnv3s_4b", "train")], CAL_IDX),
                    quant_format=QuantFormat.QDQ, per_channel=True,
                    activation_type=QuantType.QInt8, weight_type=QuantType.QInt8,
                    calibrate_method=method, nodes_to_exclude=exclude,
                    extra_options={"CalibStridedMinMax": 10, "CalibPercentile": 99.999})
    df, cm = run_split("R4_mnv3s_4b", out, "val")
    rows.append(compare_to_ref("R4_mnv3s_4b", f"int8x ({name})", df, cm, "val"))
x_tab = pd.DataFrame(rows)
x_tab.to_csv("results/day09_r4_rescue_val.csv", index=False)
x_tab.round(4)
```

> **What this code does:** marks as “hot” every tensor whose range is over 100× the typical one, keeps the layers that write or read them in FP32, and quantizes the rest with each calibration method. Then it scores val exactly as in Step 4.
>
> **If `hot` is empty or tiny and val is still broken:** the problem isn’t a few extreme layers. Try `cut = 20 * ...`; if a large part of the network must stay in FP32 to work, INT8 PTQ has failed for R4, which is a finding.

**5b-3. Apply the corrected rule; test once if something passes.**

```python
ok = x_tab[(x_tab.model != "fp32") & (x_tab.recall >= 0.98) & (x_tab.mIoU_drop_pts <= 2)]
ok = ok.sort_values(["useful_lost", "flips", "mIoU"], ascending=[True, True, False])
if len(ok):
    name = ok.iloc[0]["model"].split("(")[1].rstrip(")")
    shutil.copy(f"models/R4_mnv3s_4b_int8x_{name}.onnx", "models/R4_mnv3s_4b_int8.onnx")   # replaces the broken file
    df, cm = run_split("R4_mnv3s_4b", "models/R4_mnv3s_4b_int8.onnx", "test")
    r = compare_to_ref("R4_mnv3s_4b", f"int8x ({name})", df, cm, "test")
    pd.DataFrame([r]).to_csv("results/day09_r4_rescue_test.csv", index=False)
    print("chosen on val:", name); print(pd.Series(r).round(4))
    json.dump({"fp32_nodes": exclude, "cutoff": cut}, open("models/R4_mnv3s_4b_int8_exclude.json", "w"), indent=1)
else:
    if os.path.exists("models/R4_mnv3s_4b_int8.onnx"):
        os.remove("models/R4_mnv3s_4b_int8.onnx")     # don't leave a broken file under the deliverable name
    print("No mixed-precision version passes on val: INT8 PTQ fails for R4.")
```

> **What this code does:** applies the same rule as Step 4 (now with the mIoU check) to the rescued versions, and tests the winner once on test. If nothing passes, it deletes the broken R4 INT8 file so it can’t be used by mistake.
>
> **Honesty note for the log:** R4 INT8 now touches test twice: once in Step 5 (the broken version, which the corrected rule would have rejected on val) and once here. Nothing from the first test run was used to design the rescue; it is based on val and on the Day 8 FP16 overflow. Write that down.
>
> **If it fails:** the plan’s next step is QAT (fine-tuning with quantization in the loop). For the project timeline, the simpler option is to deploy **R5 INT8** (5.65 MB, passes) or **R4 FP32** (14.4 MB, passes) and report that R4 doesn’t survive post-training INT8.
>
> ```
> cut-off 890: 0 hot tensors, 0 of 165 nodes kept in FP32
> Number of tensors : 166
> Number of histogram bins : 128 (The number may increase depends on the data it collects)
> Number of quantized bins : 128
> Number of tensors : 166
> Number of histogram bins : 2048
> Percentile : (0.0010000000000047748,99.999)
> 
> 
> ```

|  | **run** | **model** | **split** | **mIoU** | **mIoU\_drop\_pts** | **max\_score\_diff** | **flips** | **useful\_lost** | **useful\_gained** | **recall** | **saved** |
| --: | --: | --: | --: | --: | --: | --: | --: | --: | --: | --: | --: |
| **0** | R4\_mnv3s\_4b | fp32 | val | 0.6562 | 0.0000 | 0.0000 | 0 | 0 | 0 | 0.9929 | 0.105 |
| **1** | R4\_mnv3s\_4b | int8x (minmax) | val | 0.1304 | 52.5852 | 0.9906 | 21 | 0 | 1 | 1.0000 | 0.000 |
| **2** | R4\_mnv3s\_4b | int8x (entropy) | val | 0.1882 | 46.8007 | 0.9861 | 21 | 0 | 1 | 1.0000 | 0.000 |
| **3** | R4\_mnv3s\_4b | int8x (percentile) | val | 0.4541 | 20.2153 | 0.9864 | 22 | 1 | 1 | 0.9929 | 0.015 |

> **Result: nothing was rescued, because nothing was excluded.** The cut-off (100 × 8.9 = 890) is above R4’s largest tensor (381), so 0 tensors were “hot” and 0 nodes were kept in FP32. The three “rescued” files are the same as Step 3’s, and the val numbers are identical (mIoU 0.130 / 0.188 / 0.454). With no version passing, 5b-3 removes `models/R4_mnv3s_4b_int8.onnx`. Check that `!ls models` no longer lists it.
>
> This was still worth running: it rules out the obvious cause. Step 5c looks for the real one.

## Step 5c — Where does R4 INT8 go wrong? (40 min)

Instead of guessing, compare FP32 and INT8 **layer by layer** with ONNX Runtime’s quantization debugger. It reports a signal-to-quantization-noise ratio (SQNR, in dB) for every weight and activation: how big the signal is compared with the error INT8 adds. Roughly: above 20 dB is fine, 10–20 dB is lossy, below 10 dB means the layer is mostly noise.

**5c-1. Weights and activations, layer by layer.**

```python
from onnxruntime.quantization.qdq_loss_debug import (
    modify_model_output_intermediate_tensors, collect_activations, create_activation_matching,
    compute_activation_error, create_weight_matching, compute_weight_error)

run = "R4_mnv3s_4b"
fp32 = f"models/{run}_fp32_pre.onnx"
q = f"models/{run}_int8_percentile.onnx"        # the least-bad R4 version

# Weights: SQNR of every quantized weight tensor, worst first.
w_tab = pd.Series(compute_weight_error(create_weight_matching(fp32, q))).sort_values()
print("worst weights (dB):"); display(w_tab.head(10).round(1))

# Activations: save every intermediate tensor in both models, run 2 train patches, compare.
modify_model_output_intermediate_tensors(fp32, "/tmp/r4_fp32_aug.onnx")
modify_model_output_intermediate_tensors(q, "/tmp/r4_int8_aug.onnx")
reader = lambda: PatchReader(DS[(run, "train")], CAL_IDX[:2])
f_act = collect_activations("/tmp/r4_fp32_aug.onnx", reader(), execution_providers=["CPUExecutionProvider"])
q_act = collect_activations("/tmp/r4_int8_aug.onnx", reader(), execution_providers=["CPUExecutionProvider"])
err = compute_activation_error(create_activation_matching(q_act, f_act))

order = {o: i for i, n in enumerate(onnx.load(fp32).graph.node) for o in n.output}   # execution order
a_tab = pd.DataFrame([{"pos": order.get(k, -1), "tensor": k,
                       "vs_fp32_dB": v.get("xmodel_err"),    # INT8 model vs. FP32 model at this point
                       "own_dB": v["qdq_err"]}               # error added by quantizing this tensor alone
                      for k, v in err.items()]).sort_values("pos")
a_tab.to_csv("results/day09_r4_layer_sqnr.csv", index=False)
pd.set_option("display.max_colwidth", 70)
display(a_tab.round(1).head(60))
```

> **What this code does:** for weights, it compares each FP32 weight with its INT8 version. For activations, it saves every intermediate tensor of both models on 2 train patches and computes two numbers per tensor. `own_dB` is how much quantizing *that tensor alone* hurts. `vs_fp32_dB` is how far the INT8 model has drifted from FP32 *by that point*, counting all earlier layers.
>
> **How to read it:**
>
> - Scan `vs_fp32_dB` from the top (input) down. It usually starts high (30+) and slowly falls. **Find the first tensor where it drops sharply,** for example from 25 to below 10. That layer is where INT8 breaks R4.
> - If `own_dB` is also low there, that tensor’s own range is the problem. If `own_dB` is fine but `vs_fp32_dB` drops, the layer *amplifies* earlier small errors: squeeze-and-excitation gates and hard-sigmoid/hard-swish are typical, and R5 has neither.
> - A weight below \~15 dB in the first table is a problem by itself: note which layer it belongs to.
> - Write the first bad tensor and both numbers in the log.

**5c-2. A targeted fix: quantize only the convolutions.** MobileNetV3’s extra pieces (the hard-swish `Mul`s, the squeeze-and-excitation gates, the residual `Add`s) can all be left in FP32 at once by telling the quantizer to touch Conv layers only. This also gets round the unnamed `Mul` nodes. Most of the compute (and almost all the weights) is in the convolutions, so the file stays small.

```python
rows = [r for r in val_tab.to_dict("records") if r["run"] == run and r["model"] == "fp32"]
for name, method in METHODS.items():
    out = f"models/{run}_int8c_{name}.onnx"
    quantize_static(fp32, out, PatchReader(DS[(run, "train")], CAL_IDX),
                    quant_format=QuantFormat.QDQ, per_channel=True,
                    activation_type=QuantType.QInt8, weight_type=QuantType.QInt8,
                    calibrate_method=method,
                    op_types_to_quantize=["Conv"],          # only Conv layers get Q/DQ; everything else stays FP32
                    extra_options={"CalibStridedMinMax": 10, "CalibPercentile": 99.999})
    df, cm = run_split(run, out, "val")
    rows.append(compare_to_ref(run, f"int8c ({name})", df, cm, "val"))
    print(f"{name}: {os.path.getsize(out) / 1e6:.2f} MB")
c_tab = pd.DataFrame(rows)
c_tab.to_csv("results/day09_r4_convonly_val.csv", index=False)
display(c_tab.round(4))

ok = c_tab[(c_tab.model != "fp32") & (c_tab.recall >= 0.98) & (c_tab.mIoU_drop_pts <= 2)]
ok = ok.sort_values(["useful_lost", "flips", "mIoU"], ascending=[True, True, False])
if len(ok):
    name = ok.iloc[0]["model"].split("(")[1].rstrip(")")
    shutil.copy(f"models/{run}_int8c_{name}.onnx", f"models/{run}_int8.onnx")
    df, cm = run_split(run, f"models/{run}_int8.onnx", "test")          # test once
    r = compare_to_ref(run, f"int8c ({name})", df, cm, "test")
    pd.DataFrame([r]).to_csv("results/day09_r4_convonly_test.csv", index=False)
    print("chosen on val:", name); print(pd.Series(r).round(4))
else:
    print("Conv-only INT8 also fails on val for R4.")
```

> **What this code does:** re-quantizes R4 with only the Conv layers in INT8, scores val, applies the same corrected rule, and tests the winner once.
>
> **How to read it:**
>
> - **If it passes:** the damage came from quantizing the non-Conv parts of MobileNetV3. That’s a clear, explainable result. Compare its size and speed with Step 6.
> - **If it still fails:** the problem is inside the Conv layers themselves; use 5c-1 to say which. For this project, stop there and deploy **R4 FP32** (14.4 MB, exact) and **R5 INT8** (5.65 MB, passes). Report that R4 needs quantization-aware training, which is beyond this timeline.
>
> **Test-use note:** if this passes, R4 INT8 has touched test twice (Step 5’s broken version, and this one). Each fix was chosen on val only; say so in the log.

|  | **run** | **model** | **split** | **mIoU** | **mIoU\_drop\_pts** | **max\_score\_diff** | **flips** | **useful\_lost** | **useful\_gained** | **recall** | **saved** |
| --: | --: | --: | --: | --: | --: | --: | --: | --: | --: | --: | --: |
| **0** | R4\_mnv3s\_4b | fp32 | val | 0.6562 | 0.0000 | 0.0000 | 0 | 0 | 0 | 0.9929 | 0.105 |
| **1** | R4\_mnv3s\_4b | int8c (minmax) | val | 0.1302 | 52.6073 | 0.9906 | 21 | 0 | 1 | 1.0000 | 0.000 |
| **2** | R4\_mnv3s\_4b | int8c (entropy) | val | 0.1314 | 52.4861 | 0.9906 | 21 | 0 | 1 | 1.0000 | 0.000 |
| **3** | R4\_mnv3s\_4b | int8c (percentile) | val | 0.4294 | 22.6781 | 0.9255 | 24 | 4 | 1 | 0.9716 | 0.045 |

> **Result: Conv-only INT8 fails the same way, so R4 INT8 post-training quantization has failed.**
>
> | Val | mIoU | Drop (pts) | Useful lost | Recall | Saved |
> | --- | --- | --- | --- | --- | --- |
> | Conv-only MinMax | 0.130 | 52.6 | 0 | 1.000 | 0.000 |
> | Conv-only Entropy | 0.131 | 52.5 | 0 | 1.000 | 0.000 |
> | Conv-only Percentile | 0.429 | 22.7 | 4 | 0.972 | 0.045 |
>
> - **The numbers barely move compared with full quantization** (0.130 / 0.188 / 0.454). Leaving hard-swish, the squeeze-and-excitation gates and the residual Adds in FP32 changed almost nothing. **So the damage happens inside the Conv layers:** in their weights or in the activations entering them.
> - **No version passes,** so nothing was tested and `models/R4_mnv3s_4b_int8.onnx` stays deleted.
> - **Decision (by the plan):** deploy **R4 in FP32** (14.4 MB, decisions identical to PyTorch) and **R5 in INT8** (5.65 MB, passes). R4 INT8 would need quantization-aware training, which is beyond this timeline. That’s an honest, explainable outcome.
> - **For the write-up, keep 5c-1’s answer:** the first tensor where `vs_fp32_dB` collapses names the layer that breaks. One untested suspect: the activation-range table in 5b-1 only covered layer *outputs*, not the model *input*. If the very first conv already shows a low score in 5c-1, check the input itself:
>
> ```python
> for run in CAND:
>     xs = np.stack([DS[(run, "train")][int(i)][0].numpy() for i in CAL_IDX[:50]])
>     print(run, "| input max |x| per band:", np.abs(xs).max((0, 2, 3)).round(1),
>           "| 99.9th pct:", np.percentile(np.abs(xs), 99.9).round(1))
> ```
>
> If R4’s input has rare values far beyond the 99.9th percentile, for example from saturated or no-data pixels, that alone can wreck its first layer. Note it as the likely cause; fixing it would be a new version.

## Step 6 — Size and CPU speed (15 min)

```python
rows = []
for run in CAND:
    x = DS[(run, "test")][0][0][None].float().numpy()
    for tag in ["fp32", "int8"]:
        p = f"models/{run}_{tag}.onnx"
        if not os.path.exists(p):
            continue
        sess = ort.InferenceSession(p, providers=["CPUExecutionProvider"])
        for _ in range(3):
            sess.run(None, {"image": x})           # warm-up
        t0 = time.perf_counter()
        for _ in range(20):
            sess.run(None, {"image": x})
        rows.append({"run": run, "precision": tag, "MB": os.path.getsize(p) / 1e6,
                     "ms_per_tile_cpu": (time.perf_counter() - t0) / 20 * 1000})
speed = pd.DataFrame(rows)
speed.to_csv("results/day09_size_speed_kaggle.csv", index=False)
print("CPU threads:", os.cpu_count())
speed.round(2)
```

> **What this code does:** times FP32 and the chosen INT8 file on the Kaggle CPU.
>
> **Read it carefully:** INT8 is always about 4× smaller, but its speed-up depends on the processor. CPUs with fast 8-bit instructions (VNNI on recent Intel/AMD, dot-product instructions on ARM such as the Raspberry Pi 5’s Cortex-A76) often run INT8 2–3× faster. Older CPUs may gain little. That’s why Day 10 measures on the target device; today’s number is only a first sign.

```
CPU threads: 4

```

|  | **run** | **precision** | **MB** | **ms\_per\_tile\_cpu** |
| --: | --: | --: | --: | --: |
| **0** | R4\_mnv3s\_4b | fp32 | 14.37 | 116.22 |
| **1** | R4\_mnv3s\_4b | int8 | 3.96 | 175.19 |
| **2** | R5\_effl0\_13b | fp32 | 20.77 | 142.01 |
| **3** | R5\_effl0\_13b | int8 | 5.65 | 197.35 |

> **Result: INT8 is 3.6× smaller but *slower* on this CPU.** R4 116 → 175 ms per tile, R5 142 → 197 ms (about 1.4–1.5× slower).
>
> - **Likely cause:** the Kaggle CPU (4 threads, a shared server) probably lacks fast 8-bit dot-product instructions (VNNI). Without them, ONNX Runtime’s signed-INT8 (S8S8) kernels take a slow path, and the many Quantize/Dequantize steps add work. Check with `!lscpu | grep -o -E 'avx512_vnni|avx_vnni' | sort -u`; no output means no VNNI.
> - **This isn’t the target.** The Raspberry Pi 5’s Cortex-A76 has 8-bit dot-product instructions, where INT8 usually *is* faster. Day 10 measures there. If it is slower there too, the next thing to try is unsigned activations (`activation_type=QuantType.QUInt8`, called U8S8), which ONNX Runtime recommends for CPUs without VNNI.
> - **Size is what holds everywhere:** 5.65 MB for R5 INT8, against 20.8 MB in FP32.
> - R4’s INT8 time is for the broken file; re-time it if 5b produces a working one.

## Step 7 — Save and commit (10 min)

```python
for run in CAND:
    meta = json.load(open(f"models/{run}.json")) if os.path.exists(f"models/{run}.json") else {"run": run}
    meta["int8"] = {"file": f"{run}_int8.onnx", "calibration": CHOSEN[run], "format": "QDQ, S8S8, per-channel",
                    "calibration_data": "200 train patches, rng seed 0"}
    json.dump(meta, open(f"models/{run}.json", "w"), indent=1)
```

- **Save Version → Save & Run All** so the INT8 files are in the notebook output (Day 10 attaches it).
- Commit `models/*.json` and `results/day09_*.csv` from your laptop. The `.onnx` files stay out of git.

> **For a Jetson later:** TensorRT needs symmetric activation ranges. Re-quantize with `extra_options={"ActivationSymmetric": True, "WeightSymmetric": True}` and build with `trtexec --int8`. Not needed for the Raspberry Pi path.

## End-of-day checks

- [ ] Calibration used train patches only; the method was chosen by the fixed rule on val
- [ ] Test run once, on the chosen INT8 version only
- [ ] No NaN/inf in any INT8 output
- [ ] R4 INT8 test recall ≥ 0.98, mIoU drop < 2 points (or the failure recorded)
- [ ] Every useful tile lost by INT8 listed
- [ ] Size and CPU speed table saved
- [ ] No threshold changed

## Lab log

| Field | Entry |
| --- | --- |
| Hours worked |  |
| FP32 mIoU on val / test (R4, R5) | R4 0.656 / 0.668; R5 0.687 / 0.678 |
| Val: flips and useful lost per method (R4) | All broken: MinMax 21 / 0 (mIoU −52.6), Entropy 21 / 0 (−46.8), Percentile 22 / 1 (−20.2); MinMax and Entropy keep every tile |
| Val: flips and useful lost per method (R5) | MinMax 6 / 0 (−1.2), Entropy 6 / 0 (−0.4), Percentile 5 / 0 (−0.7) |
| Chosen calibration (R4, R5) and why | R5: Percentile (fewest flips). R4: code chose Entropy because a keep-everything filter has recall 1.0; with the 2-point mIoU check (now added) R4 has no valid INT8 |
| Test: INT8 recall, saved, flips (R4, R5) | R5: 0.938, 0.225, 1 flip (a useful tile gained). R4 (broken): 1.000, 0.005, 28 flips |
| Test: mIoU drop vs. FP32 (points) | R5 0.4; R4 48.0 |
| Useful test tiles lost by INT8 | R5: none. R4: none, but only because it keeps everything |
| Size FP32 → INT8 (MB) | R4 14.37 → 3.96; R5 20.77 → 5.65 |
| CPU ms per tile FP32 → INT8 | R4 116 → 175; R5 142 → 197 (INT8 slower on Kaggle CPU; check VNNI) |
| QAT needed? | R5: no. R4: yes. Full INT8, 5b (exclusion) and 5c-2 (Conv-only) all fail on val (best mIoU 0.45 vs. 0.66). Damage is inside the Conv layers. Deploy R4 FP32 + R5 INT8; QAT is out of scope |
| Problems and fixes | New notebook: missing packages, thresholds file and CUDA (fixed in Step 1). CalibMaxIntermediateOutputs → “No data is collected” (now CalibStridedMinMax). Selection rule missed the 2-point mIoU check, so a broken R4 passed (fixed) |
| First task tomorrow | Day 10: build the benchmark pack (R4 FP32, R5 FP32, R5 INT8) and measure on the device |

## Self-test

- **1. Why can weights be quantized exactly but activations need calibration?**
  - Weights are fixed numbers known before deployment. Activations depend on the input image, so their range has to be estimated from sample inputs.
- **2. Why is per-channel quantization important for MobileNet and EfficientNet?**
  - They use many depthwise convolutions whose channels have very different weight ranges. One shared scale would make the small-range channels almost all zeros.
- **3. Why choose the calibration method on val and not test?**
  - Choosing is fitting. If test picks the method, test is no longer an independent estimate, and the reported numbers would be optimistic.
- **4. MinMax loses 3 useful val tiles, Percentile loses 0. What probably happened?**
  - A few extreme activations stretched the MinMax ranges, so typical values got coarse steps and some tile scores near t moved. Percentile clipped those outliers and kept fine steps for the rest.
- **5. INT8 is 4× smaller but only 1.2× faster on Kaggle. Is INT8 useless?**
  - Not necessarily. The speed-up depends on the CPU’s 8-bit instructions; the target device may gain much more. The memory and storage saving holds everywhere.

**Tomorrow (Day 10):** run FP32 and INT8 on the target hardware (or the closest stand-in), measure latency, memory and power per tile, and work out how many tiles per orbit the filter can process.
