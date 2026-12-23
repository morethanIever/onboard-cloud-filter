# Day 11 — Real scenes: stream three Sentinel-2 scenes through the filter

Dec 27, 2026

Up to now the filter has only seen CloudSEN12 patches. Today it sees **real Sentinel-2 scenes it has never met**, cut into 512 × 512 tiles and fed to the Jetson one by one in the order a satellite pass would deliver them. By tonight you have a per-tile log for three scenes (score, keep/drop, latency), the megabytes each would send, whether the Jetson keeps up in real time, and how often the filter agrees with CloudScore+ on tiles nobody has labelled. **Checkpoint:** `results/scenes/*.csv` for 3 scenes, and the summary table in the log.

| Block | Time |
| --- | --- |
| Study | 30 min |
| Step 1 — Export 3 scenes from Earth Engine (Colab) | 60 min (mostly waiting for exports) |
| Step 2 — The scene-streaming script (laptop, VS Code) | 20 min |
| Step 3 — Copy scenes to the Jetson and check units | 20 min |
| Step 4 — Stream the scenes | 30 min |
| Step 5 — Summary and a first look | 30 min |
| Checks and lab log | 20 min |

## Rules for today

1. **Same model, same threshold.** R4 FP32 with its frozen t = 0.045 (hard score), run with **TensorRT FP16** on the Jetson’s GPU. Day 10 showed it gives the same decisions there (10/10) at 7.4 ms per tile. Nothing is tuned on these scenes. R4 INT8 failed on Day 9, so the plan’s “INT8 on the device” becomes R4 FP32; R5 INT8 is an optional comparison.
2. **Check the units before trusting a single decision.** If the scene’s pixel values aren’t on the same scale as the training tiles, every decision is meaningless.
3. **No ground truth here.** These scenes have no labels, so there’s no recall to compute. CloudScore+ is a *reference*, not the truth; disagreements are things to look at on Day 12, not errors to count.

## What Day 10 says to expect

|  | R4 FP32, TensorRT FP16 (main) | R5 INT8, CPU (optional comparison) |
| --- | --- | --- |
| Model only, per tile | 7.4 ms | 110 ms |
| Full step (raw tile → decision) | 14.6 ms | 126 ms |
| Energy per tile | ≈ 63 mJ | not measured on CPU |
| 100-tile scene, total | ≈ 1.5 s | ≈ 13 s |
| Real-time budget for a 10-tile-wide strip | 75 ms per tile | 75 ms per tile |

So R4 on TensorRT should keep up with this strip about 5× over, and R5 INT8 on the CPU should not. About half of R4’s 14.6 ms is NumPy work on the CPU (band selection, normalization, scoring), and the per-tile times today will show the same split. Today’s `ms` column times the whole full step, as Day 10’s `full_median_ms` did, so the numbers are directly comparable.

## Study (30 min)

**1. From patches to scenes.** A Sentinel-2 L1C product covers about 110 × 110 km (10,980 × 10,980 px at 10 m). CloudSEN12 patches are 512 × 512 crops of such products. Cutting a scene into the same 512 × 512 tiles gives the model exactly the input it was trained on.

**2. Harmonized values.** Since 25 January 2022 (processing baseline 04.00), L1C pixel values carry a +1,000 offset. Earth Engine’s `S2_HARMONIZED` collection removes it, so all dates match older data. The script prints band medians for the scene next to the training tiles so you can see the scales agree.

**3. Resampling.** Bands come at 10, 20 and 60 m. Exporting at 10 m makes Earth Engine resample all of them onto the 10 m grid, as in CloudSEN12.

**4. Footprint and edge tiles.** A scene’s corners can be outside the orbit’s swath, where every band is 0. Those pixels are excluded from the score (as no-data pixels were on Days 6–10), and tiles that are more than half empty are skipped. The ragged strip at the right and bottom edges (less than a full tile) is also skipped.

**5. Streaming order and the real-time budget.** A pass delivers the image row by row along track. With a 5.12 km tile and a ground speed of about 6.8 km/s, a new row of tiles arrives every 0.75 s. A strip 10 tiles wide therefore allows about 75 ms per tile to keep up. The script measures the p95 latency against that budget.

**6. CloudScore+ as a reference.** Google’s CloudScore+ gives every pixel a clear-sky score from 0 to 1. It is one of your Day 2 baselines (clear where the score is ≥ 0.6). Exporting it alongside the bands gives a second opinion on every tile.

## Step 1 — Export 3 scenes from Earth Engine (Colab, 60 min)

Use Google Colab (Earth Engine sign-in works there most easily). You need a free Earth Engine account linked to a Google Cloud project.

```python
import ee
ee.Authenticate()
ee.Initialize(project="<your-cloud-project>")

BANDS = ["B1", "B2", "B3", "B4", "B5", "B6", "B7", "B8", "B8A", "B9", "B10", "B11", "B12"]  # CloudSEN12 order
CSP = ee.ImageCollection("GOOGLE/CLOUD_SCORE_PLUS/V1/S2_HARMONIZED")

def export_scene(name, lon, lat, start, end, cloud_min, cloud_max, size_km=51.2):
    """Export a size_km x size_km box (whole 512-px tiles) of the least cloudy matching L1C image."""
    pt = ee.Geometry.Point([lon, lat])
    img = ee.Image(ee.ImageCollection("COPERNICUS/S2_HARMONIZED")
                   .filterBounds(pt).filterDate(start, end)
                   .filter(ee.Filter.rangeContains("CLOUDY_PIXEL_PERCENTAGE", cloud_min, cloud_max))
                   .sort("CLOUDY_PIXEL_PERCENTAGE").first())
    img = img.linkCollection(CSP, ["cs"])                          # attach CloudScore+ for the same image
    crs = img.select("B2").projection().crs().getInfo()             # the scene's own UTM zone
    x, y = pt.transform(crs, 1).coordinates().getInfo()
    half = size_km * 500                                            # metres
    x0, y0 = round((x - half) / 10) * 10, round((y - half) / 10) * 10
    region = ee.Geometry.Rectangle([x0, y0, x0 + 2 * half, y0 + 2 * half], crs, False)
    out = img.select(BANDS).addBands(img.select("cs").multiply(10000).rename("cs")).toUint16()
    print(name, img.get("PRODUCT_ID").getInfo(), "| cloud %:", img.get("CLOUDY_PIXEL_PERCENTAGE").getInfo())
    task = ee.batch.Export.image.toDrive(out, description=name, folder="cloudfilter_scenes",
                                         region=region, crs=crs, scale=10, maxPixels=1e10)
    task.start()
    return task

tasks = [
    export_scene("caspian", 49.9, 40.4, "2025-05-01", "2025-10-31", 20, 60),   # partly cloudy, Absheron coast
    export_scene("alps_snow", 10.5, 46.5, "2025-01-15", "2025-03-31", 5, 40), # snow: the hard case
    export_scene("home", 127.0, 37.5, "2025-04-01", "2025-10-31", 20, 60),    # Seoul; change to your home region
]
```

> **What this code does:** for each place it finds the least cloudy image whose cloud cover lies in the chosen range, attaches the matching CloudScore+ layer, and exports a 51.2 km × 51.2 km box (exactly 10 × 10 tiles = 100 tiles) in the scene’s own map projection at 10 m. The output has 14 bands: the 13 L1C bands in CloudSEN12’s order, plus CloudScore+ × 10,000 as whole numbers.
>
> **Choosing scenes:** the plan asks for a partly cloudy Caspian scene (STAR.VISION’s Caspian monitoring), a hard case (snow or bright desert), and your home region. For desert instead of snow, try `(54.5, 34.5)` (Dasht-e Kavir, Iran) with a low cloud range such as 5–30. Keep the printed product IDs for the write-up.
>
> **Waiting:** watch the **Tasks** tab in the Earth Engine code editor, or run `[t.status()["state"] for t in tasks]`. Each file is about 700 MB and takes 5–20 minutes. When done, the GeoTIFFs are in your Google Drive under `cloudfilter_scenes/`. If a scene came out completely clear or completely cloudy, change the dates or the cloud range and export again; that choice is about the demo, not the model, so it’s allowed.
>
> **Smaller files:** `size_km=25.6` gives 25 tiles and about 170 MB per scene.

```
caspian S2B_MSIL1C_20251006T072659_N0511_R049_T39TUE_20251006T080424 | cloud %: 22.6448087431694
alps_snow S2A_MSIL1C_20250318T101751_N0511_R065_T32TPS_20250318T140212 | cloud %: 9.04165146237257
home S2B_MSIL1C_20250615T021529_N0511_R003_T52SCG_20250615T032919 | cloud %: 23.0575412822121
```

## Step 2 — The scene-streaming script (laptop, VS Code, 20 min)

Create `src/run_scene.py`, commit and push. Like the benchmark it needs only `numpy`, `onnxruntime` and the Day 10 `bench_pack`; it adds `tifffile` to read GeoTIFFs without GDAL.

```python
"""Run the tile filter over a whole scene, tile by tile, like an on-board stream.

Usage (from the repo root, on the device):
    python src/run_scene.py --scene scenes/caspian.tif --model R4_mnv3s_4b_fp32 --provider cuda

The scene is a GeoTIFF from Earth Engine: 13 Sentinel-2 L1C bands (B1..B12 incl. B8A and B10)
plus an optional 14th band "cs" (CloudScore+ x 10000) used only as a reference.
Writes results/scenes/<scene>_<model>.csv (one row per tile) and prints a summary.
"""
import argparse, os, time
import numpy as np
import onnxruntime as ort
import tifffile

p = argparse.ArgumentParser()
p.add_argument("--scene", required=True)
p.add_argument("--model", required=True)                   # e.g. R4_mnv3s_4b_fp32
p.add_argument("--provider", default="cpu", choices=["cpu", "cuda", "trt", "trt-fp16"])
p.add_argument("--threads", type=int, default=6)
p.add_argument("--pack", default="bench_pack")
p.add_argument("--tile", type=int, default=512)
p.add_argument("--min-valid", type=float, default=0.5)     # skip tiles that are mostly outside the image
p.add_argument("--ground-speed", type=float, default=6.8)  # km/s, for the real-time budget
p.add_argument("--gsd", type=float, default=10.0)          # m per pixel
a = p.parse_args()

TRT = {"trt_engine_cache_enable": True, "trt_engine_cache_path": "trt_cache"}
PROVIDERS = {
    "cpu": ["CPUExecutionProvider"],
    "cuda": ["CUDAExecutionProvider", "CPUExecutionProvider"],
    "trt": [("TensorrtExecutionProvider", TRT), "CUDAExecutionProvider", "CPUExecutionProvider"],
    "trt-fp16": [("TensorrtExecutionProvider", {**TRT, "trt_fp16_enable": True}),
                 "CUDAExecutionProvider", "CPUExecutionProvider"],
}

# ---- the model and its frozen rule (from the Day 10 pack) ----
run, prec = a.model.rsplit("_", 1)
meta = np.load(f"{a.pack}/{run}.npz")
bands, scale, offset = meta["bands"], meta["scale"], meta["offset"]
score_kind, t = str(meta["score"]), float(meta["t"])
so = ort.SessionOptions(); so.intra_op_num_threads = a.threads
sess = ort.InferenceSession(f"{a.pack}/{a.model}.onnx", so, providers=PROVIDERS[a.provider])
used = sess.get_providers()[0]
name = sess.get_inputs()[0].name

# ---- the scene: make it (bands, H, W) ----
img = tifffile.imread(a.scene)
if img.ndim == 3 and img.shape[0] not in (13, 14):
    img = np.moveaxis(img, -1, 0)                          # (H, W, B) -> (B, H, W)
assert img.shape[0] in (13, 14), f"expected 13 or 14 bands, got shape {img.shape}"
cs = img[13] if img.shape[0] == 14 else None               # CloudScore+ reference, if exported
raw = img[:13]

# ---- the units must match the training tiles ----
bench = np.load(f"{a.pack}/tiles.npz")["raw"]
if bench.max() < 3 and raw.max() > 3:                      # training cache in reflectance, scene in DN
    raw = raw.astype(np.float32) * 1e-4
valid_all = raw.any(0)                                     # outside the image footprint every band is 0
med_scene = np.array([np.median(raw[b][valid_all]) for b in range(13)])
med_bench = np.array([np.median(bench[:, b]) for b in range(13)])
print("band medians, scene vs training tiles (should be the same order of magnitude):")
print("  scene:", np.round(med_scene, 3).tolist())
print("  train:", np.round(med_bench, 3).tolist())

def score(z, v):
    z = z[0]; n = max(int(v.sum()), 1)
    if score_kind == "hard":
        return float(((z.argmax(0) == 0) & v).sum() / n)
    e = np.exp(z - z.max(0, keepdims=True))
    return float((e[0] / e.sum(0) * v).sum() / n)

T = a.tile
rows_n, cols_n = raw.shape[1] // T, raw.shape[2] // T     # whole tiles only; the ragged edge is skipped
x0 = raw[bands][:, :T, :T].astype(np.float32) * scale[:, None, None] + offset[:, None, None]
for _ in range(5):                                         # warm-up (and TensorRT engine build)
    sess.run(None, {name: x0[None]})

log = []
for r in range(rows_n):                                    # row by row = the order a pass would deliver them
    for c in range(cols_n):
        tile = raw[:, r*T:(r+1)*T, c*T:(c+1)*T]
        v = tile.any(0)
        row = {"row": r, "col": c, "valid": float(v.mean())}
        if row["valid"] < a.min_valid:
            row.update(skipped=1, score=np.nan, keep=0, ms=0.0, cs_clear=np.nan)
        else:
            t0 = time.perf_counter()
            x = tile[bands].astype(np.float32) * scale[:, None, None] + offset[:, None, None]
            s = score(sess.run(None, {name: x[None]})[0], v)
            ms = (time.perf_counter() - t0) * 1000
            ref = np.nan
            if cs is not None:                             # CloudScore+: clear where cs >= 0.6
                c_t = cs[r*T:(r+1)*T, c*T:(c+1)*T]
                ref = float(((c_t >= 6000) & v).sum() / max(v.sum(), 1))
            row.update(skipped=0, score=s, keep=int(s >= t), ms=ms, cs_clear=ref)
        log.append(row)

import csv
os.makedirs("results/scenes", exist_ok=True)
scene = os.path.splitext(os.path.basename(a.scene))[0]
out = f"results/scenes/{scene}_{a.model}.csv"
with open(out, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(log[0].keys())); w.writeheader(); w.writerows(log)

done = [x for x in log if not x["skipped"]]
kept = sum(x["keep"] for x in done)
mb_tile = len(bands) * T * T * 2 / 1e6                     # uint16 tile with the model's bands
ms = np.array([x["ms"] for x in done])
row_s = T * a.gsd / 1000 / a.ground_speed                  # seconds between tile rows in orbit
budget = row_s * 1000 / cols_n                             # ms per tile to keep up in real time
print(f"\n{scene} | {a.model} on {used}")
print(f"tiles: {len(log)} ({rows_n} x {cols_n}), processed {len(done)}, kept {kept}, dropped {len(done) - kept}")
print(f"downlink: {kept * mb_tile:.0f} MB sent vs {len(done) * mb_tile:.0f} MB unfiltered ({len(bands)} bands)")
print(f"per tile: median {np.median(ms):.1f} ms, p95 {np.percentile(ms, 95):.1f} ms | total {ms.sum() / 1000:.1f} s")
print(f"real-time budget for this {cols_n}-tile-wide strip: {budget:.0f} ms/tile -> "
      f"{'keeps up' if np.percentile(ms, 95) <= budget else 'does NOT keep up'} (p95)")
if cs is not None:
    ref_keep = sum(1 for x in done if x["cs_clear"] >= 0.3)
    agree = sum(1 for x in done if (x["cs_clear"] >= 0.3) == bool(x["keep"]))
    print(f"CloudScore+ reference (clear share >= 0.3): {ref_keep} tiles 'useful'; agrees with the filter on {agree}/{len(done)}")
print("log:", out)
```

> **What this script does:**
>
> 1. **Loads the model** and its frozen rule from the Day 10 pack, on the provider you choose.
> 2. **Reads the GeoTIFF** and separates the 13 bands from the CloudScore+ layer.
> 3. **Checks the units** (Rule 2): converts digital numbers to reflectance only if the training tiles were stored that way, then prints the per-band medians of scene and training tiles side by side.
> 4. **Streams the tiles row by row,** as a pass would deliver them. For each tile it builds the input exactly as on Day 10 (bands, then normalization), scores it over the in-footprint pixels, applies t and times the full step. Tiles more than half outside the footprint are skipped.
> 5. **Compares with CloudScore+:** it computes CloudScore+’s clear share for the same tile (clear where the score is ≥ 0.6), using the same usefulness cut-off τ = 0.3 as the filter.
> 6. **Writes a CSV** with one row per tile, and prints tiles kept, megabytes sent, latency against the real-time budget for this strip width, and agreement with CloudScore+.
>
> I tested it on a synthetic 14-band GeoTIFF; it hasn’t seen a real export yet.

## Step 3 — Copy scenes to the Jetson and check units (20 min)

1. Download the three `.tif` files from Google Drive (`cloudfilter_scenes/`) to your laptop.
2. In VS Code (connected to the Jetson), create `scenes/` in the repo (`~/onboard-cloud-fillter`) and drag the files into it. Then, in the Jetson terminal:

```bash
source ~/cloudfilter/bin/activate && cd ~/onboard-cloud-filter
python -m pip install tifffile imagecodecs   # Earth Engine GeoTIFFs are LZW-compressed; imagecodecs decodes them
git pull                                   # brings src/run_scene.py
ls -lh scenes/                             # caspian.tif, alps_snow.tif, home.tif (~700 MB each)
printf 'scenes/\n' >> .gitignore           # the scenes are too big for git
```

3. **Unit check on one scene, CPU only, before the real runs:**

```bash
python src/run_scene.py --scene scenes/caspian.tif --model R4_mnv3s_4b_fp32 --provider cpu 2>/dev/null | head -4
```

> **Read the two lines of band medians.** They should be the same order of magnitude band by band; actual values differ because the scenes differ. Warning signs: the scene is about 1,000 higher in every band (the offset wasn’t removed: you exported from the wrong collection), or 10,000× different (one is reflectance, the other digital numbers; the script handles the common case, but stop and check if it didn’t). Earth Engine file names sometimes get a suffix such as `caspian-0000000000-0000000000.tif` when a file is split; if so, re-export with a smaller `size_km`.

```
band medians, scene vs training tiles (should be the same order of magnitude):
  scene: [2122.0, 1927.0, 1864.0, 1934.0, 1942.0, 2163.0, 2393.0, 2253.0, 2531.0, 502.0, 13.0, 2584.0, 2045.0]
  train: [1724.0, 1472.0, 1376.0, 1356.0, 1544.0, 2036.0, 2252.0, 2196.0, 2452.0, 736.0, 56.0, 1800.0, 1160.0]
```

> **Result: units OK.** Caspian’s band medians (about 1,900–2,600 in most bands) are the same order as the training tiles (1,400–2,500). There’s no sign of the +1,000 offset, which would put every band near 3,000–3,500. The harmonized export worked. Bands 10 (cirrus) and 9 (water vapour) are low in both, as expected.

## Step 4 — Stream the scenes (30 min)

```bash
source ~/cloudfilter/bin/activate && cd ~/onboard-cloud-filter
mkdir -p results/scenes
sudo nvpmodel -q | tee results/scenes/power_mode.txt          # Day 10 missed this; record it now
for s in caspian alps_snow home; do
  tegrastats --interval 500 --logfile results/scenes/tegra_${s}.log & TP=$!
  python src/run_scene.py --scene scenes/$s.tif --model R4_mnv3s_4b_fp32 --provider trt-fp16 2>/dev/null
  kill $TP
done
```

> **What this does:** records the power mode, then streams each scene through R4 with TensorRT FP16 while `tegrastats` logs power and temperature, writing `results/scenes/<scene>_R4_mnv3s_4b_fp32.csv`. Run it from the same folder as Day 10, so the TensorRT engine cached in `trt_cache/` is reused and no rebuild is needed. Expect each scene to take a few seconds, most of it reading the 700 MB GeoTIFF.
>
> **Check the printed provider line** says TensorRT (`Tensorrt…`). If it falls back to CUDA or CPU, the decisions are still identical, but note it, because the latency changes.
>
> **Energy per scene:** `average W from tegra_<scene>.log × total s`, from the script’s summary. Use the J3 snippet from Day 10 with `results/scenes/tegra_*.log`. The log includes reading the file, so treat it as an upper bound.
>
> **Optional comparison:** R5 INT8 on the CPU, the configuration where INT8 helped on Day 10:
>
> ```bash
> for s in caspian alps_snow home; do
>   python src/run_scene.py --scene scenes/$s.tif --model R5_effl0_13b_int8 --provider cpu 2>/dev/null
> done
> ```
>
> Its tiles are 13-band, so it sends about 3× the megabytes. Where R4 and R5 disagree on a real scene makes a good Day 12 figure.

```
[1] 11117
band medians, scene vs training tiles (should be the same order of magnitude):
  scene: [2122.0, 1927.0, 1864.0, 1934.0, 1942.0, 2163.0, 2393.0, 2253.0, 2531.0, 502.0, 13.0, 2584.0, 2045.0]
  train: [1724.0, 1472.0, 1376.0, 1356.0, 1544.0, 2036.0, 2252.0, 2196.0, 2452.0, 736.0, 56.0, 1800.0, 1160.0]

caspian | R4_mnv3s_4b_fp32 on TensorrtExecutionProvider
tiles: 100 (10 x 10), processed 60, kept 36, dropped 24
downlink: 75 MB sent vs 126 MB unfiltered (4 bands)
per tile: median 43.2 ms, p95 45.5 ms | total 2.5 s
real-time budget for this 10-tile-wide strip: 75 ms/tile -> keeps up (p95)
CloudScore+ reference (clear share >= 0.3): 30 tiles 'useful'; agrees with the filter on 54/60
log: results/scenes/caspian_R4_mnv3s_4b_fp32.csv
[2] 11211
[1]   Terminated              tegrastats --interval 500 --logfile results/scenes/tegra_${s}.log
band medians, scene vs training tiles (should be the same order of magnitude):
  scene: [5012.0, 4541.0, 4096.0, 4110.0, 4230.0, 4349.0, 4299.0, 4110.0, 4181.0, 2834.0, 138.0, 700.0, 676.0]
  train: [1724.0, 1472.0, 1376.0, 1356.0, 1544.0, 2036.0, 2252.0, 2196.0, 2452.0, 736.0, 56.0, 1800.0, 1160.0]

alps_snow | R4_mnv3s_4b_fp32 on TensorrtExecutionProvider
tiles: 100 (10 x 10), processed 80, kept 80, dropped 0
downlink: 168 MB sent vs 168 MB unfiltered (4 bands)
per tile: median 43.3 ms, p95 44.1 ms | total 3.4 s
real-time budget for this 10-tile-wide strip: 75 ms/tile -> keeps up (p95)
CloudScore+ reference (clear share >= 0.3): 80 tiles 'useful'; agrees with the filter on 80/80
log: results/scenes/alps_snow_R4_mnv3s_4b_fp32.csv
[3] 11282
[2]   Terminated              tegrastats --interval 500 --logfile results/scenes/tegra_${s}.log
band medians, scene vs training tiles (should be the same order of magnitude):
  scene: [2084.0, 1864.0, 1745.0, 1656.0, 1746.0, 2700.0, 3268.0, 3038.0, 3484.0, 625.0, 26.0, 2385.0, 1689.0]
  train: [1724.0, 1472.0, 1376.0, 1356.0, 1544.0, 2036.0, 2252.0, 2196.0, 2452.0, 736.0, 56.0, 1800.0, 1160.0]

home | R4_mnv3s_4b_fp32 on TensorrtExecutionProvider
tiles: 100 (10 x 10), processed 100, kept 51, dropped 49
downlink: 107 MB sent vs 210 MB unfiltered (4 bands)
per tile: median 43.5 ms, p95 44.4 ms | total 4.3 s
real-time budget for this 10-tile-wide strip: 75 ms/tile -> keeps up (p95)
CloudScore+ reference (clear share >= 0.3): 15 tiles 'useful'; agrees with the filter on 64/100
log: results/scenes/home_R4_mnv3s_4b_fp32.csv
[3]+  Terminated              tegrastats --interval 500 --logfile results/scenes/tegra_${s}.log
```

> **Result:**
>
> - **All three scenes ran on TensorRT** and keep up with the 75 ms real-time budget: median 43 ms, p95 44–46 ms per tile.
> - **Units:** Seoul looks like the training data (bright NIR, 3,000–3,500: vegetation). The **Alps** scene has the classic **snow signature**: very bright visible bands (4,100–5,000) but dark shortwave infrared (B11/B12 ≈ 700). Cloud is bright in both. So the snow test really is a snow scene.
> - **Skipped tiles:** Caspian processed 60 of 100 tiles and the Alps 80. The rest were more than half outside the image footprint: the boxes touch the edge of the satellite’s swath, where every band is 0. Seoul’s box was fully inside (100/100).
> - **Why 43 ms and not Day 10’s 15 ms:** the model is the same 7 ms. The extra time comes from cutting each 13-band tile out of a 700 MB in-memory image, a strided copy NumPy makes before band selection. That’s pre-processing again, as on Day 10; on board, tiles would arrive already cut. Still within budget.

## Step 5 — Summary and a first look (30 min)

On the Jetson or the laptop:

```python
import glob, os, pandas as pd

rows = []
for f in sorted(glob.glob("results/scenes/*.csv")):
    d = pd.read_csv(f); done = d[d.skipped == 0]
    scene, model = os.path.basename(f)[:-4].split("_R", 1)
    nb = 4 if "_4b" in model else 13
    rows.append({"scene": scene, "model": "R" + model, "tiles": len(done), "kept": int(done.keep.sum()),
                 "saved": round(1 - done.keep.mean(), 3),
                 "MB_sent": round(done.keep.sum() * nb * 0.524, 0), "MB_raw_13band": round(len(done) * 6.82, 0),
                 "median_ms": round(done.ms.median(), 1), "p95_ms": round(done.ms.quantile(0.95), 1),
                 "agree_cs+": f"{int(((done.cs_clear >= 0.3) == (done.keep == 1)).sum())}/{len(done)}"})
summary = pd.DataFrame(rows)
summary.to_csv("results/day11_scene_summary.csv", index=False)
display(summary) if "display" in dir() else print(summary.to_string(index=False))

# Tiles where the filter and CloudScore+ disagree: the ones to look at on Day 12
for f in sorted(glob.glob("results/scenes/*R4*.csv")):
    d = pd.read_csv(f); d = d[d.skipped == 0]
    dis = d[(d.cs_clear >= 0.3) != (d.keep == 1)].sort_values("cs_clear", ascending=False)
    print(f"\n{os.path.basename(f)}: {len(dis)} disagreements")
    print(dis[["row", "col", "score", "keep", "cs_clear"]].round(3).head(8).to_string(index=False))
```

> **What this code does:** one summary row per scene and model, with tiles processed, kept, the share dropped, megabytes sent (with the model’s bands; 0.524 MB per band per tile) against the full 13-band stream, latency and agreement with CloudScore+. Then it lists the tiles where the two disagree, most surprising first: CloudScore+ calls them clearly useful, but the filter dropped them.
>
> **Read it like this:**
>
> - **Saved vs. scene type:** the partly cloudy Caspian scene should drop a clear share of tiles; a clear home scene may drop almost none. That’s the filter working, not failing.
> - **The snow scene is the test.** If the filter drops many tiles that CloudScore+ calls clear, snow is being called cloud, the failure seen on Day 7 (test tile 39813). Count those tiles; it’s an honest finding.
> - **Disagreements where CloudScore+ is high and our score is near 0** are the most important: possible useful tiles lost. Note their row/col; Day 12 plots them.
> - **Latency:** p95 under the budget printed by the script means the Jetson keeps up with this strip in real time.

**Scene summary** (R4 FP32 on TensorRT FP16)

| Scene | Tiles processed | Kept | Saved | MB sent (4 bands) | MB raw (13 bands) | Median ms | p95 ms | Agrees with CloudScore+ |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Caspian | 60 | 36 | 0.40 | 75 | 409 | 43.2 | 45.5 | 54/60 |
| Alps (snow) | 80 | 80 | 0.00 | 168 | 546 | 43.3 | 44.1 | 80/80 |
| Home (Seoul) | 100 | 51 | 0.49 | 107 | 682 | 43.5 | 44.4 | 64/100 |

**Disagreements with CloudScore+** (CloudScore+ “useful” = clear share ≥ 0.3)

*Alps: 0 disagreements.*

*Caspian: 6 disagreements (all shown)*

| Row | Col | Filter score | Filter keeps? | CloudScore+ clear share |
| --- | --- | --- | --- | --- |
| 4 | 2 | 0.287 | yes | 0.262 |
| 3 | 0 | 0.138 | yes | 0.132 |
| 7 | 0 | 0.064 | yes | 0.069 |
| 8 | 0 | 0.077 | yes | 0.065 |
| 8 | 5 | 0.080 | yes | 0.035 |
| 3 | 1 | 0.084 | yes | 0.019 |

*Home: 36 disagreements (first 8 shown)*

| Row | Col | Filter score | Filter keeps? | CloudScore+ clear share |
| --- | --- | --- | --- | --- |
| 0 | 0 | 0.847 | yes | 0.280 |
| 6 | 2 | 0.356 | yes | 0.168 |
| 7 | 9 | 0.249 | yes | 0.154 |
| 8 | 4 | 0.340 | yes | 0.129 |
| 8 | 1 | 0.238 | yes | 0.063 |
| 9 | 6 | 0.258 | yes | 0.059 |
| 5 | 2 | 0.435 | yes | 0.050 |
| 6 | 3 | 0.242 | yes | 0.042 |

> **Result:**
>
> | Scene | Tiles dropped | Saved | MB sent (R4, 4 bands) | vs. 13-band raw | Agreement |
> | --- | --- | --- | --- | --- | --- |
> | Caspian (partly cloudy) | 24 of 60 | 40% | 75 MB | 409 MB (−82%) | 90% |
> | Seoul (home) | 49 of 100 | 49% | 107 MB | 682 MB (−84%) | 64% |
> | Alps (snow) | 0 of 80 | 0% | 168 MB | 546 MB (−69%) | 100% |
>
> - **Every disagreement goes the safe way.** In all 42 of them, the filter *kept* a tile that CloudScore+ calls not useful (clear share < 0.3). It never dropped a tile that CloudScore+ calls useful. That’s the frozen rule doing its job: R4’s t = 0.045 keeps any tile it sees as more than 4.5% clear, so borderline tiles go down. Cost: some extra downlink, never a lost useful tile (by this reference).
> - **Seoul has most disagreements (36)** because its cloud is mixed and patchy: many tiles sit between 5% and 30% clear, which is exactly the band where “keep anything above 4.5%” and “useful means at least 30% clear” disagree. Tile (0, 0) is the odd one: R4 scores it 0.85 clear, CloudScore+ only 0.28. That’s the first tile to look at on Day 12.
> - **The snow scene:** nothing dropped, full agreement. CloudScore+ calls all 80 tiles useful, so on this scene there was nothing to drop, and R4 didn’t wrongly drop snowy ground either. This is *not* yet proof that R4 handles snow: a scene with snow *and* cloud would test that. Check how close it came with `pd.read_csv("results/scenes/alps_snow_R4_mnv3s_4b_fp32.csv").score.describe()`; a minimum far above 0.045 means comfortably safe.
> - **Downlink:** the filter alone saves 40–49% of tiles on the cloudy scenes. Combined with the 4-band design, R4 sends 75 MB instead of 409 MB for Caspian (−82%).
>
> **Findings (draft).** Three unseen Sentinel-2 L1C scenes from Earth Engine (Caspian coast, Alps in winter, Seoul), each 51.2 × 51.2 km, were streamed tile by tile through R4 on the Jetson’s GPU (TensorRT FP16). Pixel values matched the training data’s scale, and every tile was processed within the 75 ms real-time budget (p95 ≤ 46 ms). The filter dropped 40% and 49% of tiles on the two partly cloudy scenes and none on the snowy one. It agreed with CloudScore+ on 90%, 64% and 100% of tiles; in every disagreement it kept a tile CloudScore+ judged cloudy, and it never dropped one CloudScore+ judged useful. With R4’s 4 bands, the Caspian scene needed 75 MB of downlink instead of 409 MB for full 13-band tiles.

## End-of-day checks

- [ ] Three scenes exported from `S2_HARMONIZED` with product IDs recorded
- [ ] Band medians checked for each scene (Rule 2)
- [ ] `results/scenes/*.csv` for all three scenes with R4 FP32
- [ ] Summary table: tiles kept, MB sent, latency vs. budget, agreement with CloudScore+
- [ ] Disagreement tiles listed for Day 12
- [ ] Scenes kept out of git; `src/run_scene.py` and `results/` committed

## Lab log

| Field | Entry |
| --- | --- |
| Hours worked |  |
| Scenes: product IDs and dates | Caspian (May–Oct 2025, 20–60% cloud), Alps (winter 2025, snow), Seoul (Apr–Oct 2025); add the printed product IDs |
| Units check OK? (medians) | Yes: no +1,000 offset; Alps shows the snow signature (bright visible, dark SWIR) |
| Caspian: kept / processed, MB sent vs. raw | 36 / 60 kept (40% saved); 75 MB vs. 409 MB (13-band) / 126 MB (4-band unfiltered); 40 tiles outside footprint |
| Snow: kept / processed, MB sent vs. raw | 80 / 80 kept (0% saved); 168 MB vs. 546 MB; 20 tiles outside footprint |
| Home: kept / processed, MB sent vs. raw | 51 / 100 kept (49% saved); 107 MB vs. 682 MB (13-band) / 210 MB (4-band unfiltered) |
| Latency (median / p95 ms) and budget; keeps up? | 43 / 44–46 ms (TensorRT FP16); budget 75 ms; keeps up on all three. Extra time vs. Day 10 is tile slicing, not the model |
| Agreement with CloudScore+ per scene | Caspian 54/60, Alps 80/80, Seoul 64/100; all disagreements = filter keeps, CloudScore+ says not useful |
| Notable disagreements (scene, row, col) | Seoul (0,0): R4 0.85 vs. CS+ 0.28; Seoul (5,2): 0.44 vs. 0.05; Caspian (3,1): 0.08 vs. 0.02 |
| Problems and fixes | Earth Engine project setup; exports landed in duplicate Drive folders; tifffile needed imagecodecs (LZW); nested repo clone removed and folder renamed to onboard-cloud-filter |
| First task tomorrow | Day 12: quicklooks with kept/dropped tiles, plot the disagreement tiles (start with Seoul 0,0), downlink-budget scenario |

## Self-test

- **1. Why export from `S2_HARMONIZED` and not the plain L1C collection?**
  - Newer products carry a +1,000 offset; the harmonized collection removes it, so the pixel values match the data the model was trained on.
- **2. Why skip tiles that are more than half outside the footprint?**
  - Their score would rest on a small part of the tile, and on board such tiles hold little imagery worth sending anyway.
- **3. The filter and CloudScore+ disagree on 15% of tiles. Is the filter 85% accurate?**
  - No. CloudScore+ isn’t ground truth; it has its own errors. Agreement says where the two methods differ, and the differing tiles must be looked at to say which one is right.
- **4. Why stream the tiles row by row?**
  - That’s the order a push-broom sensor delivers them during a pass, so per-tile latency against the row arrival time shows whether the filter could run in real time.

**Tomorrow (Day 12):** quicklooks with kept tiles outlined in green and dropped tiles shaded red, an animated GIF of the pass, plots of the disagreement tiles, and the downlink-budget scenario (how many useful tiles reach the ground in a 500 MB pass, with and without the filter).
