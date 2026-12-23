# Day 13 — Write it up: summary charts, the README and a technical-note draft

Dec 29, 2026

Twelve days of results now live in lab notes, CSVs and a Jetson. Today they become something a stranger can read in five minutes: three summary charts, a **README** that leads with the result, and a first **technical-note draft** (2–3 pages) you can attach to the STAR.VISION application. **Checkpoint:** `results/charts/` with 3 PNGs, a README on GitHub that renders with figures, `docs/technical_note.md` with every section drafted, and a clean `git status`.

| Block | Time |
| --- | --- |
| Study | 15 min |
| Step 1 — Close Day 12’s loose ends | 15 min |
| Step 2 — Three summary charts | 20 min |
| Step 3 — The README | 90 min |
| Step 4 — Technical-note draft | 90 min |
| Step 5 — Tidy the repo and push | 30 min |
| Checks and lab log | 15 min |

## Rules for today

1. **No new numbers.** Every figure in the README and note comes from a lab-note result, with the day it came from. If a number isn’t in the notes, it doesn’t go in.
2. **Lead with the result, not the journey.** The README’s first screen says what the filter does, how well, and on what hardware. The Day 9 INT8 story goes in the note’s “what didn’t work”, not the opening.
3. **Every claim carries its condition.** “0.993 recall” means *on the CloudSEN12+ test split, threshold frozen on validation, useful = ≥ 30% clear*. “14.6 ms” means *Jetson Orin Nano, TensorRT FP16, full step*.

## Study (15 min)

**1. Who reads what.** A recruiter or engineer opens the GitHub link and reads the README’s first screen, often on a phone. If they’re interested, they open the technical note. Nobody reads lab notes except you. So the README is a summary with figures, the note is the argument, and the lab notes are the evidence they can check.

**2. What the note argues.** One sentence: *a 4-band model small enough for a Jetson-class on-board computer can decide which tiles to downlink, losing almost no useful data, and it pays off most exactly when downlink is tight.* Every section either supports that sentence or states its limits.

**3. Honest limits are a strength.** An engineer at a satellite company will look for what you didn’t test. Naming it first (no radiation testing, no flight hardware, CloudScore+ as a reference rather than ground truth, three scenes, R4 INT8 failed) shows you know the gap between a bench demo and a payload.

## Step 1 — Close Day 12’s loose ends (15 min)

On the Jetson:

```bash
source ~/cloudfilter/bin/activate && cd ~/onboard-cloud-filter
python src/downlink_budget.py --budget 500 && cat results/demo/downlink_budget.csv
```

> **What this does:** reruns only the budget arithmetic (no model) and prints the exact 500 MB row that Day 12 read off the sweep. Paste the table into Day 12’s Step 4 result, replacing the ≈ values. Then open `results/demo/caspian_tiles.png` and fill the Caspian row of Day 12’s verdict table. Both are bookkeeping, not re-runs.

```
pass: 240 tiles from caspian,alps_snow,home; 125 useful (CloudScore+ reference); budget 500 MB
                   strategy  tiles_sent  MB_used  useful_delivered  useful_share_of_sent  useful_left_on_board
        no filter, 13 bands          73    497.5                43                  0.59                    82
         no filter, 4 bands         238    499.1               123                  0.52                     2
           filter, 13 bands          73    497.5                67                  0.92                    58
filter, 4 bands (R4 design)         167    350.2               125                  0.75                     0
wrote results/demo/downlink_budget.csv, downlink_budget.png and downlink_budget_sweep.png
strategy,tiles_sent,MB_used,useful_delivered,useful_share_of_sent,useful_left_on_board
"no filter, 13 bands",73,497.5,43,0.59,82
"no filter, 4 bands",238,499.1,123,0.52,2
"filter, 13 bands",73,497.5,67,0.92,58
```

> **Result — exact 500 MB row:** done. Day 12’s Step 4 table now has the exact values in place of the ≈ ones.
>
> | Strategy | Useful / sent | MB used | Useful share | Useful left on board |
> | --- | --- | --- | --- | --- |
> | No filter, 13 bands | 43 / 73 | 497.5 | 0.59 | 82 |
> | No filter, 4 bands | 123 / 238 | 499.1 | 0.52 | 2 |
> | Filter, 13 bands | 67 / 73 | 497.5 | 0.92 | 58 |
> | **Filter, 4 bands (R4)** | **125 / 167** | **350.2** | 0.75 | **0** |
>
> - Only one value differed from the sweep reading: no filter with 4 bands is **123**, not ≈ 122.
> - **For the README:** at 500 MB, R4 delivers every useful tile with 150 MB of the pass left over. With 4 bands and no filter, 2 useful tiles still stay on board after the whole budget is spent, and half of what goes down is cloud.
> - **With 13 bands the filter adds +56%** (67 vs. 43 useful tiles): the same budget, but 92% of what’s sent is useful.
> - Your CSV paste ends after three rows; the R4 row is in the printed table above it, so nothing is missing.
> - **Done too:** the Caspian verdicts `(see Day 12, Step 3)`.

## Step 2 — Three summary charts (20 min)

Create **`src/make_charts.py`**:

```python
"""Day 13: the three summary charts for the README, from numbers already locked in the lab notes.

Usage (repo root):  python src/make_charts.py
Writes results/charts/test_recall.png, edge_latency.png and scene_downlink.png.
Every number below is copied from a lab-note result (day given in the comment). Nothing is re-measured.
"""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

os.makedirs("results/charts", exist_ok=True)
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
LEAD, OTHER, REF = "#2a7", "#999", "#7aa"

# ---------- 1. Test set (Day 7): useful-tile recall with frozen thresholds, 146 useful tiles ----------
models = ["R4 MobileNetV3-S\n4 bands (ours)", "UNetMobV2\n(CloudSEN12 baseline)", "CloudScore+\n(Google)", "R5 EffNet-Lite0\n13 bands (ours)"]
recall = [0.993, 0.986, 0.952, 0.932]
lost = [round((1 - r) * 146) for r in recall]
fig, ax = plt.subplots(figsize=(7, 3.4))
bars = ax.barh(models, recall, color=[LEAD, REF, REF, OTHER])
for b, r, n in zip(bars, recall, lost):
    ax.text(r + 0.002, b.get_y() + b.get_height() / 2, f"{r:.3f}  ({n} of 146 useful tiles lost)", va="center", fontsize=9)
ax.set_xlim(0.9, 1.04); ax.invert_yaxis()
ax.set_xlabel("Useful-tile recall on the held-out test set (higher = fewer good tiles thrown away)")
ax.set_title("Which filter loses the fewest useful tiles?", loc="left")
fig.savefig("results/charts/test_recall.png", dpi=150, bbox_inches="tight"); plt.close(fig)

# ---------- 2. Jetson Orin Nano (Day 10): R4 full step per 512x512 tile vs. the real-time budget ----------
runs = ["CPU, 6 threads", "GPU, CUDA", "GPU, TensorRT FP16"]
ms = [211, 34.5, 14.6]
fig, ax = plt.subplots(figsize=(7, 2.8))
bars = ax.barh(runs, ms, color=[OTHER, REF, LEAD])
ax.axvline(39, color="k", ls="--", lw=1)
ax.text(60, 2, "<- real-time budget: 39 ms/tile", fontsize=9, va="center")
for b, v in zip(bars, ms):
    ax.text(v + (6 if v > 30 else 3), b.get_y() + b.get_height() / 2, f"{v:g} ms", va="center", fontsize=9)
ax.set_xlabel("Full step per tile (read + preprocess + model + decision), ms")
ax.set_title("R4 on a Jetson Orin Nano: TensorRT keeps up with a 10 m imager", loc="left")
ax.invert_yaxis()
fig.savefig("results/charts/edge_latency.png", dpi=150, bbox_inches="tight"); plt.close(fig)

# ---------- 3. Real Sentinel-2 scenes (Day 11): MB downlinked vs. sending everything ----------
scenes = ["Caspian coast", "Alps (snow)", "Seoul"]
raw13 = [409, 546, 682]          # every tile, 13 bands
sent = [75, 168, 107]            # kept tiles, 4 bands (R4 design)
x = range(len(scenes))
fig, ax = plt.subplots(figsize=(7, 3.4))
ax.bar([i - 0.2 for i in x], raw13, 0.4, color=OTHER, label="no filter, 13 bands")
ax.bar([i + 0.2 for i in x], sent, 0.4, color=LEAD, label="R4 filter, 4 bands")
for i, (r, s) in enumerate(zip(raw13, sent)):
    ax.text(i + 0.2, s + 10, f"{s} MB\n(-{1 - s / r:.0%})", ha="center", fontsize=9)
ax.set_xticks(list(x), scenes); ax.set_ylabel("MB to downlink per scene")
ax.set_title("Three real scenes (51 km each): data the satellite has to send", loc="left")
ax.legend(frameon=False)
fig.savefig("results/charts/scene_downlink.png", dpi=150, bbox_inches="tight"); plt.close(fig)
print("wrote results/charts/test_recall.png, edge_latency.png, scene_downlink.png")
```

```bash
python src/make_charts.py
```

> **What this script does:** draws three charts from numbers copied out of the lab notes. It runs anywhere (Jetson, laptop or Kaggle) because it reads no data files.
>
> 1. **`test_recall.png`** (Day 7): useful-tile recall of R4, R5 and the two reference methods on the test split, with “n of 146 useful tiles lost” written on each bar. R4 is highlighted.
> 2. **`edge_latency.png`** (Day 10): R4’s full per-tile step on the Jetson for CPU, CUDA and TensorRT FP16, with the 39 ms real-time line. Only TensorRT and CUDA are under it.
> 3. **`scene_downlink.png`** (Day 11): MB per scene, all tiles at 13 bands vs. kept tiles at 4 bands, with the percentage saved.
>
> I tested it and checked all three images. **Caption warning for chart 3:** the green bars combine the 4-band design and the filter. In the Alps the filter dropped nothing, so that −69% is entirely the band choice. The caption must say so; the budget sweep from Day 12 is the chart that isolates the filter.

![Test recall](../results/charts/test_recall.png)

![Jetson latency](../results/charts/edge_latency.png)

![Scene downlink](../results/charts/scene_downlink.png)

## Step 3 — The README (90 min)

Replace `README.md` in the repo root with this template, then fill every `<…>`. Keep the first screen (down to the figure) under \~15 lines.

````markdown
# On-board cloud filter for Earth-observation satellites

A small segmentation model that runs on the satellite and decides, tile by tile, which Sentinel-2
images are worth downlinking. Cloudy tiles stay on board; useful ones go down first.

- **Loses 1 of 146 useful test tiles** (recall 0.993), better than CloudScore+ (0.952) and the
  CloudSEN12 UNetMobV2 baseline (0.986), with thresholds frozen on validation data.
- **14.6 ms per 512 × 512 tile on a Jetson Orin Nano** (TensorRT FP16, 63 mJ/tile), well inside the
  39 ms real-time budget of a 10 m imager.
- **On a 200 MB downlink pass it delivers 89 useful tiles vs. 65 without filtering**, and all 125
  useful tiles with ~375 MB instead of ~525 MB (three real Sentinel-2 scenes).

![Seoul scene: green = kept, red = dropped](results/demo/home_quicklook.png)

## How it works

1. The imager produces 512 × 512-pixel tiles (5.1 km at 10 m) row by row.
2. A U-Net with a MobileNetV3-Small encoder (4 bands: B2, B3, B4, B8) predicts clear / thick cloud /
   thin cloud / shadow per pixel.
3. The tile's clear-pixel share is compared with a threshold (t = 0.045) chosen on validation data
   so that almost no useful tile (≥ 30% clear) is dropped.
4. Kept tiles are queued for downlink with 4 bands; dropped tiles stay on board.

## Results

| | R4 (ours, 4 bands) | R5 (ours, 13 bands) | UNetMobV2 | CloudScore+ |
| --- | --- | --- | --- | --- |
| Useful-tile recall (test) | **0.993** | 0.932 | 0.986 | 0.952 |
| Tiles dropped (test) | 13.5% | 23.0% | <fill> | <fill> |

![Useful-tile recall](results/charts/test_recall.png)
![Jetson latency](results/charts/edge_latency.png)
![Downlink budget sweep](results/demo/downlink_budget_sweep.png)

*Budget sweep: pass order Caspian → Alps → Seoul; “useful” = CloudScore+ ≥ 30% clear.*

## Reproduce

```bash
pip install -r requirements.txt
python src/run_scene.py --scene scenes/caspian.tif ...        # Day 11
python src/demo_scene.py --scene scenes/caspian.tif --log ...  # Day 12
python src/downlink_budget.py --budget 200
python src/make_charts.py
```

Training and export ran on Kaggle (notebooks in `<folder>`); edge benchmarks on a Jetson Orin Nano
(JetPack 6, ONNX Runtime 1.24 GPU build). Day-by-day lab notes: `lab-notes/`.

## Limitations

- Bench demo on a Jetson, not flight hardware: no radiation, thermal-vacuum or power-cycling tests.
- “Useful” on real scenes is judged against CloudScore+, a reference rather than ground truth.
- Three scenes, one date each. Hazy tiles are where the filter and CloudScore+ disagree most.
- R4 did not survive INT8 post-training quantization (FP32/FP16 only); quantization-aware training
  was out of scope.

## Data and credits

CloudSEN12+ (training and test labels), Sentinel-2 L1C via Google Earth Engine (Copernicus data),
CloudScore+ (reference), segmentation_models_pytorch, ONNX Runtime, TensorRT.
````

> **What to fill and check:**
>
> - **Tiles dropped for UNetMobV2 and CloudScore+:** take them from your Day 7 results table. If they aren’t there, delete the row’s cells rather than guess.
> - **Model size and parameters:** add a line under “How it works” with R4’s ONNX size from Day 8 (`ls -lh` on the FP32 file) if you want it.
> - **Paths:** every image path must exist in the repo. Check with `ls results/charts results/demo`.
> - **Reproduce block:** copy the full commands from Days 11–12 in place of the `...`.
> - **Render check:** push, then open the repo on GitHub on your phone. Do the figures show? Does the first screen make sense without scrolling?

## Step 4 — Technical-note draft (90 min)

Create `docs/technical_note.md`. Aim for 2–3 pages and about 1,200–1,600 words. Draft every section today, even badly; Day 14 is for polishing.

| Section | Length | What it must say | Evidence |
| --- | --- | --- | --- |
| 1. Problem | \~150 words | Downlink, not imaging, limits how much an EO satellite delivers; roughly two thirds of Earth is cloudy at any time; on-board filtering spends compute to save bandwidth. | Plan; Day 11 scenes |
| 2. Design choices | \~250 words | Segmentation and a tile rule (not a tile classifier), so the threshold can be retuned on the ground. 4 bands vs. 13. MobileNetV3-S for Jetson-class hardware. Useful = ≥ 30% clear. | Days 3–5 |
| 3. Choosing the threshold | \~200 words | Freeze on validation, test once; aim for recall, not accuracy. The winner’s curse shown by R5 (t = 0.05 → 0.966). | Days 6–7 |
| 4. Results on the test set | \~200 words + chart 1 | Recall and tiles dropped for all four methods; 363 vs. 1,363 MB. | Day 7 |
| 5. On the edge | \~250 words + chart 2 | ONNX parity, the FP16 NaN bug, INT8 (R5 passes, R4 collapses), Jetson latency and energy, orbit budget. | Days 8–10 |
| 6. Real scenes and downlink | \~250 words + quicklook + sweep | Three scenes, agreement with CS+, the gallery verdicts, the 200 MB pass. | Days 11–12 |
| 7. Limits and next steps | \~200 words | The limits from the README, plus next steps: QAT for R4, testing on STRING-class hardware, hyperspectral (22-band) input, on-board retuning of t. | All |

**Abstract** (a starting draft; rewrite it in your own voice):

> Earth-observation satellites collect more imagery than they can downlink, and much of it is cloud. We trained a 4-band U-Net with a MobileNetV3-Small encoder to decide on board which 512 × 512 Sentinel-2 tiles are worth sending. With a decision threshold frozen on validation data, it lost 1 of 146 useful tiles on the held-out CloudSEN12+ test split (recall 0.993) while dropping 13.5% of tiles. Together with sending 4 bands instead of 13, test-set downlink fell from 1,363 MB to 363 MB. On a Jetson Orin Nano with TensorRT FP16, the full per-tile step took 14.6 ms and 63 mJ, inside the 39 ms real-time budget of a 10 m imager. On three unseen Sentinel-2 scenes the filter never dropped a tile that CloudScore+ judged useful. In a 200 MB downlink pass it delivered 89 useful tiles against 65 without filtering. The main open problems are INT8 quantization of the 4-band model and validation on flight-qualified hardware.

> **How to write each section:**
>
> - Start each with its claim in one sentence, then the evidence, then the condition.
> - Use the Day 12 verdicts for section 6: “the extra keeps are partly clear or hazy tiles, never solid cloud” is a stronger and more honest sentence than “64% agreement”.
> - In section 5, the FP16 NaN and the R4 INT8 collapse are worth a paragraph each. They show you test outputs, not only speed.
> - Section 7 is where STAR.VISION’s products fit naturally: the STRING unit and the 22-band payload. Mention them as next steps, without claiming results on them.

## Step 5 — Tidy the repo and push (30 min)

```bash
cd ~/onboard-cloud-filter
sudo apt install -y tree 2>/dev/null; tree -L 2 -I "trt_cache|bench_pack|scenes|__pycache__"
python -m pip freeze | grep -iE "^(numpy|pandas|matplotlib|pillow|tifffile|imagecodecs|onnx|onnxruntime)" > requirements.txt
cat requirements.txt
mkdir -p docs lab-notes
git status --short
```

> **What this does:** prints the repo layout without the large ignored folders, writes a short `requirements.txt` of the packages the scripts import, and makes the `docs/` and `lab-notes/` folders.
>
> - **`requirements.txt` on the Jetson** lists the Jetson GPU build of onnxruntime. Add a comment line: `# on a PC: pip install onnxruntime (CPU) or onnxruntime-gpu`. Training needs torch, segmentation-models-pytorch and timm on Kaggle; list those in the README rather than here.
> - **Lab notes:** copy `day01.md` … `day07.md` (from earlier) into `lab-notes/`. Ask me to export Days 8–13 to Markdown the same way.
> - **Large files:** `git status` should show no `.tif`, `.onnx` over \~50 MB, or `trt_cache` entries. Check the GIF sizes before adding them.

```bash
git add README.md requirements.txt src/make_charts.py results/charts docs lab-notes
git commit -m "Day 13: README, summary charts, technical-note draft"
git push
```

## End-of-day checks

- [ ] Day 12’s 500 MB row and Caspian verdicts filled
- [ ] 3 charts in `results/charts/`, and chart 3’s caption explains the band effect
- [ ] README first screen: what, how well, on what hardware, one figure
- [ ] Every number in the README traceable to a lab note
- [ ] Technical note: all 7 sections drafted, plus the abstract
- [ ] README renders on GitHub (phone check); `git status` clean

## Lab log

| Field | Entry |
| --- | --- |
| Hours worked |  |
| Day 12 500 MB row (exact) | 43 / 123 / 67 / 125 useful (sent 73 / 238 / 73 / 167); R4 uses 350 of 500 MB |
| Caspian gallery verdicts | 5 reference right, 1 borderline (4,2), 0 filter right. R4 and CS+ agree within \~0.06 on every tile, so these keeps come from the low threshold, not a measurement error. Filled in Day 12. |
| README: numbers that needed a source I couldn’t find |  |
| Technical note word count |  |
| Weakest section of the note |  |
| Problems and fixes |  |
| First task tomorrow |  |

## Self-test

- **1. Why does chart 3 not show the filter’s value on its own?**
  - It compares 13-band everything with 4-band kept tiles, so it mixes two decisions. In the Alps all the saving is from the band choice. The budget sweep keeps bands fixed and isolates the filter.
- **2. Why put the R4 INT8 failure in the note?**
  - It’s a real deployment constraint (R4 stays FP16/FP32), it shows that you check accuracy after quantization, and it sets up the next step (QAT).
- **3. What condition must travel with “0.993 recall”?**
  - Test split of CloudSEN12+, threshold frozen on validation, useful = ≥ 30% clear pixels, 146 useful tiles.
- **4. A reviewer asks “does it run on our hardware?” What’s the honest answer?**
  - It runs in 14.6 ms per tile on a Jetson Orin Nano with TensorRT; it hasn’t been tested on STRING or flight hardware. The ONNX export makes porting straightforward, and the INT8 path is open for R5 but not yet for R4.

**Tomorrow (Day 14):** polish the note, final review of the repo as a stranger would see it, and prepare the application materials.
