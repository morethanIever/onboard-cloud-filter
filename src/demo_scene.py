"""Day 12 demo assets for one scene: quicklook with the keep/drop grid, a pass GIF, and a tile gallery.

Usage (repo root):
    python src/demo_scene.py --scene scenes/caspian.tif --log results/scenes/caspian_R4_mnv3s_4b_fp32.csv
Writes results/demo/<scene>_quicklook.png, <scene>_pass.gif and <scene>_tiles.png.
"""
import argparse, os
import numpy as np, pandas as pd, tifffile
import matplotlib
matplotlib.use("Agg")                                     # no screen needed (works over SSH)
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from PIL import Image, ImageDraw

p = argparse.ArgumentParser()
p.add_argument("--scene", required=True)
p.add_argument("--log", required=True)                    # per-tile CSV from Day 11
p.add_argument("--tile", type=int, default=512)
p.add_argument("--down", type=int, default=4)             # quicklook = every 4th pixel (5120 px -> 1280 px)
p.add_argument("--tau", type=float, default=0.3)          # "useful" = clear share >= tau (CloudScore+ reference)
p.add_argument("--bands-sent", type=int, default=4)       # bands the model's design downlinks (R4: 4)
p.add_argument("--out", default="results/demo")
a = p.parse_args()
os.makedirs(a.out, exist_ok=True)
name = os.path.splitext(os.path.basename(a.scene))[0]

img = tifffile.imread(a.scene)
if img.shape[0] not in (13, 14):
    img = np.moveaxis(img, -1, 0)                         # (H, W, B) -> (B, H, W)
raw, cs = img[:13], (img[13] if img.shape[0] == 14 else None)
d = pd.read_csv(a.log)
T, f = a.tile, a.down
t = T // f                                                # tile size in the quicklook
mb_sent, mb_raw = a.bands_sent * T * T * 2 / 1e6, 13 * T * T * 2 / 1e6


def stretch(x, valid):
    """Scale each channel between its 2nd and 98th percentile (valid pixels only) to 0..1."""
    out = np.zeros(x.shape, np.float32)
    for i in range(x.shape[0]):
        lo, hi = np.percentile(x[i][valid], [2, 98]) if valid.any() else (0, 1)
        out[i] = np.clip((x[i] - lo) / max(hi - lo, 1), 0, 1)
    return out.transpose(1, 2, 0)


small = raw[:, ::f, ::f].astype(np.float32)
q = stretch(small[[3, 2, 1]], small.any(0))               # true colour: B4, B3, B2
done = d[d.skipped == 0]
kept = int(done.keep.sum())
disagree = (done.cs_clear >= a.tau) != (done.keep == 1) if cs is not None else pd.Series(False, index=done.index)

# ---------- 1. Quicklook: kept tiles outlined green, dropped shaded red, disagreements marked ----------
fig, (ax, side) = plt.subplots(1, 2, figsize=(14, 9), gridspec_kw={"width_ratios": [3, 1]})
ax.imshow(q)
for r in d.itertuples():
    x, y = r.col * t, r.row * t
    if r.skipped:
        ax.add_patch(Rectangle((x, y), t, t, fill=False, ec="grey", lw=0.6, ls=":"))
    elif r.keep:
        ax.add_patch(Rectangle((x + 1, y + 1), t - 2, t - 2, fill=False, ec="lime", lw=1.6))
    else:
        ax.add_patch(Rectangle((x, y), t, t, fc="red", alpha=0.35, ec="red", lw=1))
for r in done[disagree].itertuples():                     # filter and CloudScore+ disagree
    ax.plot(r.col * t + t / 2, r.row * t + t / 2, "x", color="yellow", ms=11, mew=2.5)
ax.set_title(f"{name}: green = kept, red = dropped, grey = outside footprint, yellow x = disagrees with CloudScore+")
ax.set_axis_off()
lines = [name, "",
         f"tiles processed   {len(done)}",
         f"kept / dropped    {kept} / {len(done) - kept}",
         f"downlink saved    {1 - kept / max(len(done), 1):.0%} of tiles", "",
         f"MB sent ({a.bands_sent} bands)  {kept * mb_sent:,.0f}",
         f"MB raw (13 bands) {len(done) * mb_raw:,.0f}", "",
         f"per tile  median {done.ms.median():.0f} ms",
         f"          p95    {done.ms.quantile(0.95):.0f} ms",
         f"total            {done.ms.sum() / 1000:.1f} s"]
if cs is not None:
    lines += ["", f"agrees with CloudScore+  {int((~disagree).sum())}/{len(done)}"]
side.text(0, 1, "\n".join(lines), va="top", family="monospace", fontsize=12)
side.set_axis_off()
fig.savefig(f"{a.out}/{name}_quicklook.png", dpi=110, bbox_inches="tight")
plt.close(fig)

# ---------- 2. Pass GIF: tiles are decided one by one, row by row ----------
base = Image.fromarray((q * 255).astype(np.uint8)).convert("RGBA")
overlay = Image.new("RGBA", base.size, (0, 0, 0, 0))
draw = ImageDraw.Draw(overlay)
frames, n_kept, n_done = [], 0, 0
for r in d.itertuples():
    if r.skipped:
        continue
    box = [r.col * t, r.row * t, (r.col + 1) * t - 1, (r.row + 1) * t - 1]
    n_done += 1
    if r.keep:
        n_kept += 1
        draw.rectangle(box, outline=(0, 255, 0, 255), width=3)
    else:
        draw.rectangle(box, fill=(255, 0, 0, 90), outline=(255, 0, 0, 255), width=2)
    frame = Image.alpha_composite(base, overlay)
    fd = ImageDraw.Draw(frame)
    fd.rectangle(box, outline=(255, 255, 255, 255), width=4)            # the tile being decided now
    fd.rectangle([0, 0, frame.width, 34], fill=(0, 0, 0, 180))
    fd.text((8, 8), f"{name}  tile {n_done}/{len(done)}  kept {n_kept}  sent {n_kept * mb_sent:.0f} MB "
                    f"(13-band raw so far {n_done * mb_raw:.0f} MB)", fill=(255, 255, 255, 255))
    frames.append(frame.convert("RGB").resize((512, 512 * frame.height // frame.width)))
frames += [frames[-1]] * 15                                              # hold the final frame
frames[0].save(f"{a.out}/{name}_pass.gif", save_all=True, append_images=frames[1:], duration=80, loop=0)

# ---------- 3. Tile gallery: dropped tiles and disagreements, at full resolution ----------
dis = done[disagree].assign(gap=lambda x: (x.score - x.cs_clear).abs()).sort_values("gap", ascending=False)
pick = pd.concat([dis.drop(columns="gap").assign(why="disagrees"),                       # biggest disagreements first
                  done[(done.keep == 0) & ~disagree].sort_values("score").assign(why="dropped")])
pick = pick.drop_duplicates(["row", "col"]).head(8)
if len(pick):
    fig, axes = plt.subplots(len(pick), 3, figsize=(10, 3.3 * len(pick)), squeeze=False)
    for ax_row, r in zip(axes, pick.itertuples()):
        sl = (slice(None), slice(r.row * T, (r.row + 1) * T), slice(r.col * T, (r.col + 1) * T))
        tile = raw[sl].astype(np.float32)
        v = tile.any(0)
        ax_row[0].imshow(stretch(tile[[3, 2, 1]], v)); ax_row[0].set_title("True colour")
        ax_row[1].imshow(stretch(tile[[11, 8, 3]], v)); ax_row[1].set_title("SWIR false colour (snow = cyan)")
        if cs is not None:
            ax_row[2].imshow(cs[sl[1], sl[2]] >= 6000, cmap="Greens", vmin=0, vmax=1)
            ax_row[2].set_title("CloudScore+ clear (green)")
        for x in ax_row:
            x.set_axis_off()
        ax_row[0].text(0, -0.25, f"({r.row},{r.col}) {r.why}: filter score {r.score:.3f} -> "
                       f"{'keep' if r.keep else 'drop'} | CloudScore+ clear {r.cs_clear:.2f}",
                       transform=ax_row[0].transAxes, fontsize=10)
    fig.tight_layout()
    fig.savefig(f"{a.out}/{name}_tiles.png", dpi=90, bbox_inches="tight")
    plt.close(fig)
print(f"{name}: wrote {a.out}/{name}_quicklook.png, _pass.gif ({len(frames)} frames), "
      f"_tiles.png ({len(pick)} tiles)")