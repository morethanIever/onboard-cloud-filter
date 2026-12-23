# Day 12 — Show it: quicklooks, a pass GIF, the tiles that disagree, and the downlink budget

Dec 28, 2026

Day 11 produced numbers; today turns them into things a reader understands in seconds. By tonight you have, for each scene, a **quicklook** with kept tiles outlined green and dropped tiles shaded red, an **animated GIF** of the pass, and a **gallery** of the tiles where the filter and CloudScore+ disagree. You've judged those tiles by eye. And you have the **downlink-budget scenario**: how many useful tiles reach the ground in one pass, with and without the filter. **Checkpoint:** `results/demo/` with 3 quicklooks, 3 GIFs, 3 galleries, `downlink_budget.png` and `downlink_budget_sweep.png`, plus the verdict table in the log.

| Block | Time |
| --- | --- |
| Study | 20 min |
| Step 1 — Two scripts and setup | 20 min |
| Step 2 — Quicklooks, GIFs and galleries | 30 min |
| Step 3 — Judge the disagreement tiles by eye | 45 min |
| Step 4 — Downlink-budget scenario | 40 min |
| Step 5 — Pick the figures for the README | 20 min |
| Checks and lab log | 20 min |

## Rules for today

1. **Nothing is re-run or re-tuned.** Every figure is drawn from the Day 11 logs and scenes. If a picture shows a mistake, it's a finding for the write-up, not a reason to change t.
2. **Look before you label.** CloudScore+ is a reference, not the truth. For each disagreement tile, decide from the image who is right; write “unclear” when you can't tell.
3. **State the scenario's assumptions on the figure.** The downlink budget, the pass order and the “useful” definition all change the answer.

## Study (20 min)

**1. Why pictures.** A reviewer at STAR.VISION will spend about a minute on your project. A quicklook with green and red tiles explains “on-board filter” faster than any table, and the GIF shows it working tile by tile as a satellite would.

**2. Reading true colour and SWIR false colour.** In true colour (B4, B3, B2) both cloud and snow are white. In SWIR false colour (B11, B8A, B4), snow and ice absorb shortwave infrared and turn **cyan**, while cloud stays **white**. Thin cloud and haze look milky in true colour but often clearer in SWIR. This is how you'll judge the disagreement tiles.

**3. Why the disagreements all go one way.** R4's frozen t = 0.045 keeps any tile it scores above 4.5% clear, while “useful” means at least 30% clear. Tiles between 5% and 30% clear are kept by the filter and called not useful by the reference. That costs downlink, never a useful tile. The question for the gallery is whether some of those tiles are actually useful, which would make the filter *more* right than the reference.

**4. The downlink-budget scenario.** A satellite can send only so many megabytes per ground-station pass. Tiles queue in the order they were imaged, and whatever doesn't fit stays on board. Four strategies:

| Strategy | What goes down |
| --- | --- |
| No filter, 13 bands | every tile, full 6.8 MB |
| No filter, 4 bands | every tile, 2.1 MB (band design only) |
| Filter, 13 bands | kept tiles only, 6.8 MB (filter only) |
| Filter, 4 bands (R4 design) | kept tiles only, 2.1 MB (both) |

Comparing them separates what the filter contributes from what the 4-band design contributes, the same split as Day 7's “4 of the 73 points”.

## Step 1 — Two scripts and setup (20 min)

On the Jetson (where the scenes and logs are), in the repo folder:

```bash
source ~/cloudfilter/bin/activate && cd ~/onboard-cloud-filter
python -m pip install matplotlib pillow pandas
ls scenes/ results/scenes/        # the 3 .tif files and the 3 Day 11 CSVs
```

In VS Code (connected to the Jetson), create the two scripts below in `src/`.

**`src/demo_scene.py`**, the per-scene figures:

```python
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
```

> **What this script does:**
>
> 1. **Quicklook.** Builds a true-colour image at a quarter of the resolution (1,280 px), with each channel stretched between its 2nd and 98th percentile so bright snow and dark sea both stay readable. It draws the keep/drop grid from the Day 11 log, marks disagreements with CloudScore+ with a yellow ×, and puts the scene's numbers in a side panel.
> 2. **Pass GIF.** One frame per processed tile in streaming order: the current tile has a white frame, decided tiles stay green or red, and the header counts tiles kept and megabytes sent so far.
> 3. **Gallery.** Up to 8 tiles at full resolution: the biggest disagreements with CloudScore+ first, then dropped tiles. Each row shows true colour, SWIR false colour and the CloudScore+ clear mask, with the filter's score and decision underneath.
>
> Tested on a synthetic scene; it hasn't seen your real ones.

**`src/downlink_budget.py`**, the pass scenario:

```python
"""Day 12: how many useful tiles reach the ground in one pass with a fixed downlink budget?

Usage (repo root):  python src/downlink_budget.py --budget 500
Reads results/scenes/*_<model>.csv (Day 11), treats the scenes as one pass in the given order,
and compares four strategies. "Useful" = CloudScore+ clear share >= tau (a reference, not ground truth).
"""
import argparse, glob, os
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

p = argparse.ArgumentParser()
p.add_argument("--budget", type=float, default=500)        # MB per ground-station pass
p.add_argument("--model", default="R4_mnv3s_4b_fp32")
p.add_argument("--scenes", default="caspian,alps_snow,home")  # pass order
p.add_argument("--tau", type=float, default=0.3)
a = p.parse_args()

tiles = []
for s in a.scenes.split(","):
    d = pd.read_csv(f"results/scenes/{s}_{a.model}.csv")
    tiles.append(d[d.skipped == 0].assign(scene=s))
tiles = pd.concat(tiles, ignore_index=True)                 # one pass: scenes in order, tiles row by row
useful = (tiles.cs_clear >= a.tau).to_numpy()
keep = (tiles.keep == 1).to_numpy()
MB = {13: 13 * 512 * 512 * 2 / 1e6, 4: 4 * 512 * 512 * 2 / 1e6}

def send(mask, bands):
    """Send the tiles allowed by mask, in arrival order, until the budget is used up."""
    n = int(a.budget // MB[bands])                           # how many tiles of this size fit
    sent = np.flatnonzero(mask)[:n]
    return {"tiles_sent": len(sent), "MB_used": round(len(sent) * MB[bands], 1),
            "useful_delivered": int(useful[sent].sum()),
            "useful_share_of_sent": round(useful[sent].mean(), 2) if len(sent) else 0.0,
            "useful_left_on_board": int(useful.sum() - useful[sent].sum())}

everything = np.ones(len(tiles), bool)
rows = [{"strategy": "no filter, 13 bands", **send(everything, 13)},
        {"strategy": "no filter, 4 bands", **send(everything, 4)},
        {"strategy": "filter, 13 bands", **send(keep, 13)},
        {"strategy": "filter, 4 bands (R4 design)", **send(keep, 4)}]
res = pd.DataFrame(rows)
os.makedirs("results/demo", exist_ok=True)
res.to_csv("results/demo/downlink_budget.csv", index=False)
print(f"pass: {len(tiles)} tiles from {a.scenes}; {int(useful.sum())} useful (CloudScore+ reference); "
      f"budget {a.budget:.0f} MB")
print(res.to_string(index=False))

fig, ax = plt.subplots(figsize=(8, 4))
ax.barh(res.strategy, res.useful_delivered, color=["#999", "#999", "#7aa", "#2a7"])
ax.axvline(useful.sum(), color="k", ls=":", lw=1)
ax.text(useful.sum(), -0.6, f" all {int(useful.sum())} useful tiles", va="bottom", fontsize=9)
for i, r in res.iterrows():
    ax.text(r.useful_delivered + 1, i, f"{r.useful_delivered} useful / {r.tiles_sent} sent", va="center", fontsize=9)
ax.set_xlabel(f"Useful tiles delivered in one {a.budget:.0f} MB pass")
ax.invert_yaxis()
ax.set_title("Downlink budget: what reaches the ground")
fig.savefig("results/demo/downlink_budget.png", dpi=120, bbox_inches="tight")

# Budget sweep: the answer depends on the budget, so show the whole range.
budgets = np.arange(25, 1001, 25)
strategies = {"no filter, 13 bands": (everything, 13), "no filter, 4 bands": (everything, 4),
              "filter, 13 bands": (keep, 13), "filter, 4 bands (R4 design)": (keep, 4)}
fig, ax = plt.subplots(figsize=(8, 4.5))
for (label, (mask, bands)), style in zip(strategies.items(), ["--", ":", "-.", "-"]):
    got = []
    for b in budgets:
        a.budget = b
        got.append(send(mask, bands)["useful_delivered"])
    ax.plot(budgets, got, style, lw=2, label=label)
ax.axhline(useful.sum(), color="k", lw=0.8)
ax.set_xlabel("Downlink budget per pass (MB)"); ax.set_ylabel("Useful tiles delivered")
ax.set_title("Useful tiles reaching the ground vs. downlink budget"); ax.legend(fontsize=8)
fig.savefig("results/demo/downlink_budget_sweep.png", dpi=120, bbox_inches="tight")
print("wrote results/demo/downlink_budget.csv, downlink_budget.png and downlink_budget_sweep.png")
```

> **What this script does:** joins the three scene logs into one pass (Caspian, then Alps, then Seoul, tiles row by row), marks each tile useful or not by CloudScore+, and for each strategy sends tiles in arrival order until the budget is used. It reports tiles sent, useful tiles delivered, and useful tiles left on board. It draws a bar chart for one budget and a sweep from 25 to 1,000 MB, because the answer depends on the budget.

## Step 2 — Quicklooks, GIFs and galleries (30 min)

```bash
for s in caspian alps_snow home; do
  python src/demo_scene.py --scene scenes/$s.tif --log results/scenes/${s}_R4_mnv3s_4b_fp32.csv
done
ls -lh results/demo/
```

> **What this does:** writes 9 files to `results/demo/`. Open them in VS Code's Explorer: PNGs and GIFs preview directly. Each scene takes about 10–20 s, mostly reading the GeoTIFF.
>
> **Check:** the green/red grid lines up with the image. The red tiles should look cloudy, the green ones should show ground somewhere, and grey dotted tiles should sit on the black no-data area. If the grid looks shifted, tell me before going on.
>
> **GIF size:** each should be a few MB. If one is over 10 MB, it's too big for a README; use the quicklook there and link the GIF.

![Alps quicklook](../results/demo/alps_snow_quicklook.png) ![Caspian quicklook](../results/demo/caspian_quicklook.png)

![Caspian tile gallery](../results/demo/caspian_tiles.png)

![Seoul quicklook](../results/demo/home_quicklook.png)

![Seoul tile gallery](../results/demo/home_tiles.png)

> **Result — quicklooks (2026-12-28):** all three grids line up with the imagery, and the side panels reproduce Day 11 exactly.
>
> | Scene | Processed | Kept / dropped | Saved | MB sent (4 b) vs 13-band raw | Median / p95 ms | Whole scene | Agrees with CS+ |
> | --- | --- | --- | --- | --- | --- | --- | --- |
> | Caspian | 60 | 36 / 24 | 40% | 75 vs 409 | 43 / 46 | 2.5 s | 54/60 |
> | Alps snow | 80 | 80 / 0 | 0% | 168 vs 545 | 43 / 44 | 3.4 s | 80/80 |
> | Seoul | 100 | 51 / 49 | 49% | 107 vs 682 | 44 / 44 | 4.3 s | 64/100 |
>
> - **Caspian:** the dropped (red) tiles are the solid cloud deck over the lower-left half. Kept tiles are the clear coast and land at the top. The 6 yellow × tiles, (3,0), (3,1), (4,2), (7,0), (8,0) and (8,5), all sit on the **cloud edge**: part cloud, part visible ground.
> - **Alps:** every tile is kept, including the brightest snowfields. R4 does not mistake snow for cloud here.
> - **Seoul:** the red tiles are a continuous deck of thick, textured cloud. The 36 × tiles fall into two groups. One group is **hazy city**: milky in true colour, with the ground still visible. That’s the left-centre block, rows 1–9. The other is **scattered small cumulus over dark ground**: the right-hand column (col 9) and the bottom-right. CloudScore+ is strict about both.
> - The grey dotted tiles in Caspian (right) and the Alps (left) are outside the Sentinel-2 swath, as expected.

## Step 3 — Judge the disagreement tiles by eye (45 min)

Open `results/demo/home_tiles.png` and `caspian_tiles.png` (the Alps had no disagreements). For each row, decide who is right using the two views (Study point 2). Seoul tile (0, 0) should be near the top, the biggest gap: R4 0.85 clear vs. CloudScore+ 0.28.

| Scene | Tile (row, col) | Filter score → decision | CloudScore+ clear | What the image shows | Who is right? (first read, confirm by eye) |
| --- | --- | --- | --- | --- | --- |
| Seoul | (0, 0) | 0.847 → keep | 0.28 | Left \~45% is outside the swath. The valid right half is city with light haze; SWIR is sharp. CS+ marks only a patch of it clear. | **Filter right** (likely: CS+ is often low at swath edges) |
| Seoul | (1, 1) | 0.527 → keep | 0.00 | Milky haze/thin cloud over the whole tile; the city shows faintly through | **Reference right** (thin cloud is not “clear” in our labels) |
| Seoul | (7, 4) | 0.470 → keep | 0.01 | Left half: city under thin haze. Right: thick cloud. | Borderline |
| Seoul | (5, 2) | 0.435 → keep | 0.05 | Mostly ground with a few small cumulus; SWIR shows vegetation and roads sharply | **Filter right** |
| Seoul | (5, 4) | 0.388 → keep | 0.00 | Lower-left \~40% is clear ground (sharp green in SWIR); the rest is thick cloud | **Filter right** |
| Seoul | (5, 1) | 0.357 → keep | 0.02 | Haze over most of it; one clear strip on the right | Borderline |
| Seoul | (0, 1) | 0.327 → keep | 0.01 | Haze with thick cloud on the right; ground visible lower-left | Borderline |
| Seoul | (2, 2) | 0.306 → keep | 0.00 | Thin cloud across the tile; ground visible through it | **Reference right** |
| Caspian | (4, 2) | 0.287 → keep | 0.26 | Broken cloud and haze over land; the top-right quarter is clear | Borderline (both put it just under 30%) |
| Caspian | (3, 0) | 0.138 → keep | 0.13 | Clear land across the top; thick cloud across the bottom two thirds | Reference right |
| Caspian | (3, 1) | 0.084 → keep | 0.02 | Hazy land with the sea top-right; ground visible but milky | Reference right |
| Caspian | (8, 5) | 0.080 → keep | 0.03 | Half outside the swath; the valid half is mostly cloud | Reference right |
| Caspian | (8, 0) | 0.077 → keep | 0.07 | Thick cloud with a clear corner top-left | Reference right |
| Caspian | (7, 0) | 0.064 → keep | 0.07 | Thick cloud; clear ground only in the bottom-left corner | Reference right |

Use one of: *filter right* (clearly more clear ground than CloudScore+ found), *reference right* (mostly cloud; the filter kept a cloudy tile), *borderline* (both defensible), *unclear*.

> **Result — Seoul gallery:** these are my first reads from the downsampled gallery, so check them at full size.
>
> - **Tally:** 3 filter right, 3 borderline, 2 reference right, 0 unclear.
> - **No disagreement is a cloud-dominated tile that R4 called clear.** Every one shows real ground somewhere.
> - **The split is about haze.** Where cloud is thick and cuts off sharply, ground left beside it is clear: (5,4) and (5,2). There R4 counts that ground and CloudScore+ (cs ≥ 0.6) does not, which is CS+ being too strict. Where the whole tile sits under thin cloud, as in (1,1) and (2,2), R4 sees ground through the haze and calls part of it clear. By our own labels (CloudSEN12 class 2 = thin cloud, not clear) that’s R4 being too generous.
> - **(0,0)** is a swath-edge tile: half no-data. CS+ clear share is computed over valid pixels only (checked in `run_scene.py`), so this isn’t a bookkeeping bug. The visible half looks clear, and CS+ is known to be weaker near swath edges. I’d call it a likely filter win, not a certain one.
> - **Conclusion for the write-up:** on real imagery, R4’s extra keeps are partly-clear or hazy tiles, never solid cloud. Whether a hazy tile is “useful” depends on the user. For a water-level or coastline product it usually is; for reflectance-based indices it isn’t. A stricter threshold would trade these for risk on Day 7’s protected useful tiles, and the threshold stays frozen.

> **Result — Caspian gallery:** a different story from Seoul.
>
> - **R4 and CloudScore+ agree on how clear these tiles are.** The filter scores are 0.06–0.29 against CS+ 0.02–0.26, within about 0.06 of each other on every tile. Only the threshold differs: R4 keeps anything above 4.5% clear, while “useful” starts at 30%. So these 6 aren’t measurement errors. They’re the deliberate price of the low threshold, about 13 MB of extra 4-band downlink on this scene.
> - **Tally:** 5 reference right, 1 borderline ((4,2), both just under 0.3), 0 filter right.
> - **The two dropped tiles shown, (9,2) and (9,4), are solid cloud** (score 0.000, CS+ 0.00). Those drops are correct.
> - **Cyan doesn’t always mean snow.** In (7,0) and (9,2), parts of the cloud tops look cyan in SWIR. That’s ice-phase cloud (cold, high tops), which absorbs SWIR like snow does. Texture and context tell them apart: cloud is lumpy and casts shadows; snow follows the terrain.
> - **Seoul vs. Caspian together:** in Seoul, R4 scored hazy tiles *higher* than CS+ (a measurement difference, mostly about haze). In Caspian it scored them about the *same* (a threshold difference only). Neither scene has a tile where R4 dropped something useful.

> **What to watch for:**
>
> - **Thin cloud or haze over a city:** CloudScore+ is strict about haze, and R4 may call hazy ground clear. Seoul is a likely place for this.
> - **Bright surfaces:** large roofs, sand or water glint can fool either method.
> - **A tile scored 0.85 by R4 but 0.28 by CloudScore+** is a big gap. If the image is clearly cloud-free, CloudScore+ was too strict there; if it's cloudy, R4 called cloud clear, and that's the opposite of its usual bias. Either way it's the most interesting tile for the write-up.
>
> **Snow margin (from Day 11):** check how close the Alps tiles came to being dropped:
>
> ```bash
> python -c "import pandas as pd; print(pd.read_csv('results/scenes/alps_snow_R4_mnv3s_4b_fp32.csv').query('skipped==0').score.describe().round(3))"
> ```
>
> A minimum far above 0.045 means the snowy tiles were safely kept. A minimum near 0.045 means R4 nearly called snow cloud.
>
> ```
> count    80.000
> mean      0.964
> std       0.102
> min       0.495
> 25%       0.991
> 50%       1.000
> 75%       1.000
> max       1.000
> Name: score, dtype: float64
> ```

> **Result — Alps margin:** 80 tiles; min score **0.495**, 25th percentile 0.991, median 1.000. The weakest snowy tile is still **11× above t = 0.045**, so R4 isn’t close to calling snow cloud on this scene. That’s one winter scene, not a proof for all snow, but there’s no margin worry here.

## Step 4 — Downlink-budget scenario (40 min)

```bash
python src/downlink_budget.py --budget 500
python src/downlink_budget.py --budget 200      # a tighter pass: where the difference shows
```

> **What to expect** (from Day 11's numbers: 240 tiles in the pass, 125 useful by CloudScore+, 167 kept by the filter, all 125 useful ones among them):
>
> | Strategy | 500 MB pass | 200 MB pass |
> | --- | --- | --- |
> | No filter, 13 bands | ≈ 73 tiles, ≈ 43 useful | ≈ 29 tiles, mostly Caspian |
> | No filter, 4 bands | ≈ 238 tiles, ≈ all useful | ≈ 95 tiles, ≈ 65 useful |
> | Filter, 13 bands | ≈ 73 tiles, ≈ 67 useful | ≈ 29 tiles, ≈ 25–29 useful |
> | **Filter, 4 bands (R4)** | **167 tiles (350 MB), all 125 useful** | **≈ 95 tiles, ≈ 89 useful** |
>
> **How to read it:**
>
> - **At 500 MB,** the 4-band design alone nearly fits the whole pass, so the filter adds little. The budget isn't binding. Say so honestly.
> - **At 200 MB the filter matters:** with 4 bands, filtering delivers about a third more useful tiles (≈ 89 vs. ≈ 65), because cloudy tiles no longer take up the queue.
> - **The sweep plot** shows both regimes in one figure. For the README, use the sweep with a line marking a realistic pass budget, and state the order (Caspian → Alps → Seoul) and “useful = CloudScore+ ≥ 30% clear” under it.
> - **Order matters.** Tiles that arrive early always go first. A different scene order changes the no-filter numbers. Try `--scenes home,alps_snow,caspian` once to see how much.

```
pass: 240 tiles from caspian,alps_snow,home; 125 useful (CloudScore+ reference); budget 500 MB
                   strategy  tiles_sent  MB_used  useful_delivered  useful_share_of_sent  useful_left_on_board
        no filter, 13 bands          73    497.5                43                  0.59                    82
         no filter, 4 bands         238    499.1               123                  0.52                     2
           filter, 13 bands          73    497.5                67                  0.92                    58
filter, 4 bands (R4 design)         167    350.2               125                  0.75                     0
```

![Budget sweep](../results/demo/downlink_budget_sweep.png)

![Downlink budget bar chart (the file holds the last run: 500 MB)](../results/demo/downlink_budget.png)

> **Result — downlink budget** (pass order Caspian → Alps → Seoul; 240 tiles; 125 useful by CS+ ≥ 30% clear). The 500 MB row is exact, from the Day 13 Step 1 run.
>
> | Strategy | 200 MB: useful / sent | 500 MB: useful / sent (MB used) | 500 MB: useful share of sent | 500 MB: useful left on board | Budget to deliver all 125 |
> | --- | --- | --- | --- | --- | --- |
> | No filter, 13 bands | 24 / 29 | 43 / 73 (497.5) | 0.59 | 82 | not reached by 1,000 MB (110) |
> | No filter, 4 bands | 65 / 95 | 123 / 238 (499.1) | 0.52 | 2 | ≈ 525 MB |
> | Filter, 13 bands | 26 / 29 | 67 / 73 (497.5) | 0.92 | 58 | not reached by 1,000 MB (≈ 112) |
> | **Filter, 4 bands (R4)** | **89 / 95** | **125 / 167 (350.2)** | 0.75 | **0** | **≈ 375 MB** |
>
> - **At 200 MB, the R4 design delivers 89 useful tiles against 65 without the filter (+37%).** 94% of what it sends is useful, against 68% without the filter. That matches the prediction.
> - **At 500 MB, the 4-band budget barely binds.** Without the filter, 4 bands gets 123 of 125 useful tiles down, but needs the whole 499 MB to do it, and half of what it sends (52%) isn’t useful. With the filter, R4 delivers all 125 using 350 MB and leaves 150 MB of the pass free.
> - **With 13 bands at 500 MB, the filter is what matters:** 67 useful tiles against 43 (+56%), and 92% of what it sends is useful.
> - **R4 delivers everything with ≈ 150 MB less than no filter (≈ 375 vs. ≈ 525 MB).** That’s the clearest single number for the README.
> - **The plateau at 110** in both 4-band curves is Caspian’s 30 useful tiles plus the Alps’ 80. Seoul’s 15 useful tiles arrive last, so every strategy has to get through Seoul’s cloud to reach them. The filter’s lead is largest exactly where the queue meets cloud.
> - **With 13 bands the filter helps little below \~150 MB** (26 vs. 24 at 200 MB). The first tiles in the queue are Caspian’s clear top rows, so there’s nothing to drop yet.
> - **Caveat:** one pass and one order. The Alps (all useful) sit in the middle and flatter the no-filter curves. The order check (`--scenes home,alps_snow,caspian`) wasn’t run.

## Step 5 — Pick the figures for the README (20 min)

Choose at most three:

1. **One quicklook** (probably Caspian or Seoul): shows the filter at work on real imagery.
2. **The budget sweep:** the mission-level result.
3. **One gallery row** with the most interesting disagreement and your verdict.

Then copy `results/demo/` to your laptop (drag it from VS Code's Explorer) and commit from the Jetson or the laptop:

```bash
git add src/demo_scene.py src/downlink_budget.py results/demo/*.png results/demo/*.csv
git add results/demo/*.gif        # only if each is under ~10 MB
git commit -m "Day 12: scene quicklooks, pass GIFs, disagreement gallery, downlink-budget scenario"
git push
```

## End-of-day checks

- [ ] 3 quicklooks, 3 GIFs, galleries for Caspian and Seoul
- [ ] Verdict table filled for the disagreement tiles (with “unclear” where honest)
- [ ] Alps score margin checked
- [ ] Downlink budget at 500 and 200 MB, plus the sweep, with assumptions written next to them
- [ ] Three README figures chosen
- [ ] Nothing re-run or re-tuned

## Lab log

| Field | Entry |
| --- | --- |
| Hours worked |  |
| Quicklooks: grid aligned? anything odd? | Aligned on all three. Panels match Day 11 (Caspian 36/60, Alps 80/80, Seoul 51/100). Whole scene 2.5–4.3 s at 43–44 ms median per tile. |
| Verdicts on disagreement tiles (filter / reference / borderline / unclear) | Seoul top 8: 3 filter right ((0,0), (5,2), (5,4)), 3 borderline ((7,4), (5,1), (0,1)), 2 reference right ((1,1), (2,2) — thin cloud). Caspian 6: 5 reference right, 1 borderline (4,2). R4 and CS+ agree within \~0.06; the low threshold alone keeps them. |
| Seoul (0, 0): what is it? | Swath-edge tile, \~45% no-data; the valid half is lightly hazy city. CS+ 0.28 is over valid pixels only, so not a bug. Likely a filter win. |
| Alps: lowest score (margin above 0.045) | 0.495 (11× the threshold); median 1.000 |
| Budget 500 MB: useful delivered per strategy | 43 / 123 / 67 / 125 exact (sent 73 / 238 / 73 / 167; R4 uses 350 of 500 MB) |
| Budget 200 MB: useful delivered per strategy | 24 / 65 / 26 / **89** (no filter 13b / no filter 4b / filter 13b / filter 4b) |
| README figures chosen | Suggested: Seoul quicklook, budget sweep, gallery row (5,4) (filter right) beside (1,1) (reference right) |
| Problems and fixes | pip dependency warning for onnxruntime-gpu → `pip install flatbuffers protobuf sympy` |
| First task tomorrow | Paste the 500 MB CSV; look at `caspian_tiles.png`; then README (Day 13) |

## Self-test

- **1. In true colour a tile is white. How can you tell snow from cloud?**
  - In SWIR false colour, snow absorbs shortwave infrared and turns cyan; cloud stays white.
- **2. Every disagreement is “filter keeps, reference says not useful”. Is that a failure?**
  - No. It's the cost of a low threshold chosen to protect useful tiles: some extra downlink, no lost useful tiles. A failure would be the opposite direction.
- **3. At 500 MB the filter barely helps. Why include it?**
  - The budget wasn't binding for 4-band tiles. At tighter budgets, or with 13-band or hyperspectral data, the filter decides what reaches the ground. The sweep shows where that starts.
- **4. Why does the scenario need the pass order stated?**
  - Without a filter, tiles are sent first-come-first-served, so which ones make the cut depends on what arrived first.

**Tomorrow (Day 13):** README, charts and a technical note draft: the repo readable end to end.
