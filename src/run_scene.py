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