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