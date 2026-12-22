# Day 06 — From pixel masks to keep/drop decisions

Dec 18, 2026

By tonight each edge candidate has a keep/drop rule per tile, with a threshold tuned on **val only** so that at least 99% of useful tiles are kept, and you know how much downlink that rule saves. **Checkpoint:** `results/day06_thresholds.json` (frozen thresholds) and `results/day06_operating_curves.png`. Test stays untouched until Day 7.

| Block | Time |
| --- | --- |
| Study | 30 min |
| Step 1 — Setup and candidate tile scores | 40 min |
| Step 2 — Baseline tile scores (download runs \~10–20 min) | 40 min |
| Step 3 — Sweep, curves, threshold | 50 min |
| Step 4 — Bootstrap and cut-off sensitivity | 40 min |
| Step 5 — Freeze and write findings | 30 min |
| Checks and lab log | 20 min |

## What Day 5 decided

| Candidate | Model | Bands | Size | Test notusable F1 | Precision / recall | Tile size sent |
| --- | --- | --- | --- | --- | --- | --- |
| **R5\_effl0\_13b** | EfficientNet-Lite0 | 13 | 21.1 MB | 0.903 | 0.858 / 0.953 | 6.8 MB |
| **R4\_mnv3s\_4b** | MobileNetV3-S | 4 | 14.5 MB | 0.901 | 0.862 / 0.943 | 2.1 MB |

R3 (MobileNetV3-S, 13 bands, 0.907) stays as the reference, not a candidate.

**What to watch today**

- **False alarms on clear ground decide the threshold.** Day 5 showed that the errors which make useful tiles look cloudy are clear → thin and clear → shadow. R5 and R3 (R4's 13-band twin; R4 itself wasn't in that table) call about 13–15% of clear pixels cloud or shadow, so the chosen t will likely be low.
- **R5 and snow.** R5's false-alarm rate on permanent snow and ice was 0.293, twice its average. Its tile curve may need a lower threshold than R4's to keep snowy useful tiles.
- **Seasonal snow is not in the land-cover map.** Step 4b now checks the risky tiles with the snow index NDSI instead.
- **4 bands send less data.** A kept R4 tile is 2.1 MB vs. 6.8 MB for R5. Step 3 now reports megabytes sent, not only the share of tiles dropped. That share alone hides R4's 3× smaller tiles.

## From pixels to tiles

Until now every score was per pixel. The satellite, however, makes one decision per tile: send it or drop it. Today a tile is one 512×512 patch, which keeps the numbers simple and matches the Day 11–12 scene demo.

**Definitions**

```latex
u = \frac{\#\{\text{clear pixels}\}}{\#\{\text{valid pixels}\}}
```

- u\_true comes from the label, u\_pred from the model's mask. Pixels labelled 255 are not counted.
- A tile is **useful** if u\_true ≥ τ. Main setting τ = 0.3 (at least 30% clear ground); τ = 0.1 and 0.5 are checked in Step 4.
- The filter **keeps** a tile if u\_pred ≥ t. The threshold t is what you tune today.
- **Useful-tile recall** = useful tiles kept ÷ all useful tiles. Target: ≥ 99%.
- **Downlink saved** = tiles dropped ÷ all tiles. All tiles have the same size, so this equals the share of bytes saved (6.8 MB per tile at 13 bands, 2.1 MB at 4 bands).

**Recall first.** A dropped useful tile is lost forever; a kept cloudy tile only costs bandwidth. So t is chosen as the **largest** value that still keeps ≥ 99% of useful tiles on val, and the downlink saved is whatever that rule gives.

**What is new today**

- A **soft** score: instead of counting pixels predicted clear (hard), average the model's probability of "clear" over the tile. It uses the model's confidence and may give a smoother curve.
- Baselines in tile form: CloudScore+ (best rule-based) and UNetMobV2 (ceiling), so the candidates are compared on the actual decision, not just pixel F1.
- Day 3 showed the models over-predict cloud on snow and haze. At tile level that means **dropping useful tiles**, exactly what the 99% rule guards against. Expect the chosen t to be fairly low.

## Study (30 min)

**1. Operating curves.** Every threshold t gives one point: (downlink saved, useful-tile recall). Sweeping t from 0 to 1 traces a curve. At t = 0 everything is kept (recall 1, saved 0); as t rises, more tiles are dropped and recall eventually falls. A better method's curve stays at high recall for longer, so it saves more at the same recall. This is the tile-level cousin of a precision–recall curve.

**2. Choose on val, report on test.** Picking t by looking at a set tunes it to that set's particular tiles. The score on the same set is then optimistic. So t is picked on val today and frozen; Day 7 reports test once with that t. This is the same discipline as early stopping on val.

**3. Hard vs. soft scores.** The hard score throws away confidence: a pixel at 51% "clear" counts the same as one at 99%. The soft score keeps it. With a model that over-predicts thin cloud, the soft score can rescue tiles where the model is only mildly unsure. Neither is guaranteed better, so compare both curves.

**4. Why 99% on 200 tiles is fragile.** If about 140 val tiles are useful, 99% recall allows only one dropped useful tile, and each tile is worth 0.7 percentage points. One unlucky tile moves the threshold. A **bootstrap** estimates the uncertainty: resample the 200 tiles with replacement many times, recompute recall at the chosen t, and read the 2.5th–97.5th percentile range.

**5. Savings depend on the cloud mix.** The val set was sampled to have equal numbers of clear, mixed and cloudy patches, so its downlink saving reflects that mix, not the real world. Globally, clouds cover roughly two-thirds of Earth at any time, so real savings could be higher. State this caveat whenever you quote a saving.

## Step 1 — Setup and per-tile scores for the candidates on val (40 min)

**1a. Session.** Same inputs as Day 5 (cache dataset, `cloud-grid` output, R3 checkpoint), GPU T4, Internet on. Run Day 5's Step 1b and 1d cells (install, clone, `ROOT`, `CKPTS`, `load_run`). Then name the two candidates chosen on Day 5:

```python
CAND = ["R5_effl0_13b", "R4_mnv3s_4b"]      # chosen on Day 5
assert all(c in CKPTS for c in CAND), CKPTS.keys()
```

> **What this code does:** names the two models chosen on Day 5 and checks that both checkpoints were found. `CKPTS` comes from Day 5’s Step 1b; if the assert fails, the `cloud-grid` output with all 8 checkpoints isn’t attached.

**1b. Per-tile scores.** For each val tile, one row with the true usable share and both predicted versions. Only these numbers are kept, not the full masks.

```python
import torch.nn.functional as F
import pandas as pd

@torch.no_grad()
def tile_scores(run, split="val"):
    m, bands = load_run(run)
    ds = data.CloudDataset(ROOT, split, bands=bands)
    rows = []
    for i in range(len(ds)):
        x, y = ds[i]
        y = y.cuda()
        prob = F.softmax(m(x[None].cuda()).float(), dim=1)[0]   # (4, H, W), sums to 1 per pixel
        valid = y != 255
        n = valid.sum().clamp(min=1)
        rows.append({
            "pos": ds.pos(i),
            "u_true": float(((y == 0) & valid).sum() / n),
            f"{run}_hard": float(((prob.argmax(0) == 0) & valid).sum() / n),
            f"{run}_soft": float((prob[0] * valid).sum() / n),
        })
    return pd.DataFrame(rows)

val = None
for run in CAND:
    df = tile_scores(run, "val")
    val = df if val is None else val.merge(df.drop(columns="u_true"), on="pos")
val.to_csv("results/day06_tile_scores_val.csv", index=False)
print(len(val), "val tiles")
print("useful at tau=0.3:", int((val["u_true"] >= 0.3).sum()))
val.describe().round(3)
```

> **What this code does:** turns each val tile into three numbers, without keeping the full masks.
>
> - `F.softmax(...)` converts the model’s 4 raw scores per pixel into probabilities that add up to 1.
> - `valid = y != 255` leaves out pixels with no label.
> - `u_true`: the share of valid pixels the label calls clear.
> - `{run}_hard`: the share of valid pixels whose most likely class (argmax) is clear.
> - `{run}_soft`: the average probability of “clear” over the valid pixels. It keeps the model’s confidence: a pixel at 55% clear counts 0.55 instead of 1.
>
> The loop merges both candidates into one table, one row per tile, matched on `pos`.

**Check:** 200 tiles; all `u_*` columns between 0 and 1. Write the number of useful tiles in the log: it sets how fine-grained 99% can be.

```

200 val tiles
useful at tau=0.3: 141

```

|  | **pos** | **u\_true** | **R5\_effl0\_13b\_hard** | **R5\_effl0\_13b\_soft** | **R4\_mnv3s\_4b\_hard** | **R4\_mnv3s\_4b\_soft** |
| --: | --: | --: | --: | --: | --: | --: |
| **count** | 200.000 | 200.000 | 200.000 | 200.000 | 200.000 | 200.000 |
| **mean** | 15166.220 | 0.519 | 0.474 | 0.469 | 0.477 | 0.473 |
| **std** | 17131.536 | 0.315 | 0.331 | 0.318 | 0.317 | 0.302 |
| **min** | 30.000 | 0.012 | 0.011 | 0.010 | 0.009 | 0.013 |
| **25%** | 2091.750 | 0.263 | 0.181 | 0.175 | 0.215 | 0.223 |
| **50%** | 5085.500 | 0.513 | 0.454 | 0.442 | 0.470 | 0.450 |
| **75%** | 32311.250 | 0.759 | 0.729 | 0.703 | 0.715 | 0.694 |
| **max** | 48704.000 | 1.000 | 1.000 | 0.998 | 1.000 | 0.999 |

> **Result:** 200 val tiles, **141 useful** at τ = 0.3, so 59 tiles (29.5%) could ideally be dropped. Each useful tile is 1/141 = 0.7% of recall, so the 99% target allows exactly **one** dropped useful tile.
>
> The mean predicted clear share (0.469–0.477) is below the true mean (0.519) for both models and both scores. That is Day 5’s over-prediction of cloud, now at tile level: tiles look about 5 points cloudier than they are. (The `pos` column is just the patch number; its statistics mean nothing.)

**1c. Quick look.** Plot u\_pred against u\_true. Points far below the diagonal are tiles the model thinks are cloudier than they are: those are the ones at risk of being dropped.

```python
import matplotlib.pyplot as plt
fig, axes = plt.subplots(1, len(CAND), figsize=(5 * len(CAND), 4.5))
for ax, run in zip(np.atleast_1d(axes), CAND):
    ax.scatter(val["u_true"], val[f"{run}_hard"], s=12, label="hard")
    ax.scatter(val["u_true"], val[f"{run}_soft"], s=12, label="soft", alpha=0.6)
    ax.plot([0, 1], [0, 1], "k--", lw=1); ax.axvline(0.3, color="gray", lw=1)
    ax.set_xlabel("u_true (share clear, label)"); ax.set_ylabel("u_pred"); ax.set_title(run); ax.legend()
plt.savefig("results/day06_u_scatter.png", dpi=100, bbox_inches="tight")
```

> **What this code does:** one scatter plot per candidate. x = true clear share, y = predicted clear share, blue = hard, orange = soft. The dashed diagonal is a perfect prediction; the grey vertical line at 0.3 separates useless (left) from useful (right) tiles.

![u_true vs. u_pred per candidate](../../results/day06_u_scatter.png)

> **Result:** most points sit close to the diagonal and slightly below it, so the models are well calibrated with a mild cloudy bias. What matters are the **outliers below the diagonal on the right**: useful tiles that look almost fully cloudy to the model. The worst is a tile about 74% clear predicted at about 4–5% clear by both models (pos 217, Step 4b). A handful of such tiles set the threshold.
>
> Points high on the left (true clear share near 0 but predicted 0.4–0.7) are cloudy tiles the model would keep. They waste bandwidth but lose no data.
>
> Hard and soft points nearly overlap, so the soft score changes little for most tiles.

## Step 2 — Baseline tile scores on val (40 min, mostly download)

Day 2 cached the bundled masks for **test** only. For a fair comparison the baselines need their own val-tuned threshold too, so download two masks for the 200 val tiles: CloudScore+ (best rule-based) and UNetMobV2 v2 (ceiling). Same layer reader and mapping as Day 2.

```python
import time, tacoreader, rasterio as rio
from tqdm import tqdm

extra = tacoreader.load("tacofoundation:cloudsen12-extra")
LAYERS = ["cloudmask_cloudscore_cs_v1", "cloudmask_unetmobv2_v2"]
MDIR = "/kaggle/working/data/baseline_masks_val"; os.makedirs(MDIR, exist_ok=True)

def read_layer(sample, name):
    ids = sample["tortilla:id"].tolist()
    with rio.open(sample.read(ids.index(name))) as src:
        return src.read(1)

def to4(name, m):          # same maps as Day 2, Step 5d
    m = m.astype(np.int64)
    if name == "cloudmask_cloudscore_cs_v1":
        return (m < 0.6 * max(m.max(), 1)).astype(np.int64)
    if name.startswith("cloudmask_unetmobv2"):
        return np.where(m <= 3, m, 255)
    raise ValueError(name)

val_ds = data.CloudDataset(ROOT, "val")
rows = []
for i in tqdm(range(len(val_ds))):
    pos = val_ds.pos(i)
    y = np.load(val_ds.imgs[i].replace("_img", "_lbl"))
    f = f"{MDIR}/{pos:06d}.npz"
    for attempt in range(3):
        if os.path.exists(f):
            break
        try:
            s = extra.read(pos)
            np.savez_compressed(f, **{n: read_layer(s, n) for n in LAYERS})
        except Exception:
            time.sleep(3 * (attempt + 1))
    row = {"pos": pos}
    if os.path.exists(f):
        masks = np.load(f)
        valid = y <= 3
        n = max(valid.sum(), 1)
        for name in LAYERS:
            if masks[name].shape == y.shape:
                p = to4(name, masks[name])
                row[name.replace("cloudmask_", "") + "_hard"] = ((p == 0) & valid).sum() / n
    rows.append(row)

val = val.merge(pd.DataFrame(rows), on="pos", how="left")
val.to_csv("results/day06_tile_scores_val.csv", index=False)
print(val.isna().sum())          # tiles where a baseline mask was missing
```

> **What this code does:** downloads two bundled masks for each val tile and turns each into the same hard clear share as the candidates.
>
> - `read_layer` finds a mask inside an extra sample by name and reads it with rasterio.
> - `to4` maps each mask to the 0–3 label scheme. CloudScore+ is a clear-sky score, so pixels below 60% of the patch maximum count as cloud. UNetMobV2 already uses 0–3.
> - The retry loop and the `.npz` cache make the cell safe to rerun: finished downloads are skipped.
> - The merge adds two columns (`cloudscore_cs_v1_hard`, `unetmobv2_v2_hard`) to the val table.

Tiles with a missing baseline mask are left out of that baseline's curve only. If many are missing, rerun the cell; downloads already done are skipped.

```
pos                      0
u_true                   0
R5_effl0_13b_hard        0
R5_effl0_13b_soft        0
R4_mnv3s_4b_hard         0
R4_mnv3s_4b_soft         0
cloudscore_cs_v1_hard    0
unetmobv2_v2_hard        0
dtype: int64

```

> **Result:** zero missing values in every column, so all 200 val tiles have scores for all six methods.

## Step 3 — Threshold sweep, operating curves and the chosen threshold (50 min)

**3a. Two small functions:** one traces the curve, one applies the recall-first rule.

```python
TAU, TARGET = 0.3, 0.99
TS = np.round(np.linspace(0, 1, 201), 3)      # thresholds in steps of 0.005

def curve(u_true, u_pred, tau=TAU):
    ok = ~np.isnan(u_pred)                    # skip tiles with a missing mask
    u_true, u_pred = u_true[ok], u_pred[ok]
    useful = u_true >= tau
    rows = []
    for t in TS:
        keep = u_pred >= t
        rows.append({"t": t,
                     "recall": (keep & useful).sum() / max(useful.sum(), 1),
                     "saved": 1 - keep.mean(),
                     "useless_dropped": (~keep & ~useful).sum() / max((~useful).sum(), 1)})
    return pd.DataFrame(rows)

def choose(c, target=TARGET):
    """Largest threshold whose useful-tile recall is still >= target."""
    return c[c["recall"] >= target].iloc[-1]
```

> **What this code does:**
>
> - `TS` holds 201 candidate thresholds from 0 to 1 in steps of 0.005.
> - `curve` tries every threshold. For each one it marks the useful tiles (`u_true >= tau`) and the kept tiles (`u_pred >= t`), then computes three numbers: recall (useful tiles kept ÷ useful tiles), saved (share of tiles dropped) and useless\_dropped (share of cloudy tiles caught).
> - `choose` keeps only the rows with recall ≥ 99% and returns the last one, which is the largest such threshold, because the thresholds are in increasing order.

Recall can only fall as t rises (fewer tiles kept), so the last row meeting the target is the largest valid threshold. At t = 0 every tile is kept, so a valid row always exists.

**3b. Apply it to every method.**

```python
u_true = val["u_true"].to_numpy()
METHODS = [c for c in val.columns if c.endswith(("_hard", "_soft"))]
CURVES = {m: curve(u_true, val[m].to_numpy(dtype=float)) for m in METHODS}

summary = pd.DataFrame([{"method": m, **choose(c).to_dict()} for m, c in CURVES.items()])
summary = summary.sort_values("saved", ascending=False).reset_index(drop=True)
ideal = 1 - (u_true >= TAU).mean()
print(f"Ideal saving (drop exactly the non-useful tiles): {ideal:.3f}")
summary.round(3)
```

> **What this code does:** finds every score column (names ending in `_hard` or `_soft`), traces its curve, applies the 99% rule, and sorts the methods by how much they save. `ideal` is the saving of a perfect filter: drop exactly the 59 non-useful tiles and nothing else.

Columns: `t` = chosen threshold, `recall` = useful-tile recall on val (≥ 0.99), `saved` = share of tiles dropped, `useless_dropped` = share of cloudy tiles caught. Compare each `saved` with the ideal: the gap is the bandwidth still wasted on cloudy tiles.

```

Ideal saving (drop exactly the non-useful tiles): 0.295

```

|  | **method** | **t** | **recall** | **saved** | **useless\_dropped** |
| --: | --: | --: | --: | --: | --: |
| **0** | R5\_effl0\_13b\_soft | 0.130 | 0.993 | 0.190 | 0.627 |
| **1** | unetmobv2\_v2\_hard | 0.165 | 0.993 | 0.190 | 0.627 |
| **2** | R5\_effl0\_13b\_hard | 0.050 | 0.993 | 0.140 | 0.458 |
| **3** | cloudscore\_cs\_v1\_hard | 0.375 | 1.000 | 0.125 | 0.424 |
| **4** | R4\_mnv3s\_4b\_soft | 0.100 | 0.993 | 0.110 | 0.356 |
| **5** | R4\_mnv3s\_4b\_hard | 0.045 | 0.993 | 0.105 | 0.339 |

> **Result** (at ≥ 99% useful-tile recall on val; ideal saving 0.295):
>
> | Method | t | Saved | Cloudy tiles caught |
> | --- | --- | --- | --- |
> | R5 soft | 0.130 | 0.190 | 63% |
> | UNetMobV2 (ceiling) | 0.165 | 0.190 | 63% |
> | R5 hard | 0.050 | 0.140 | 46% |
> | CloudScore+ (rule-based) | 0.375 | 0.125 | 42% |
> | R4 soft | 0.100 | 0.110 | 36% |
> | R4 hard | 0.045 | 0.105 | 34% |
>
> - **R5 soft matches the UNetMobV2 ceiling** on val: both save 19% of tiles and catch 63% of the cloudy ones.
> - **R4 saves the least,** below even CloudScore+. At the tile level the 4-band model’s cloud bias costs more than its pixel scores suggested.
> - **All thresholds are very low** (0.045–0.165 for the models). A tile is kept if only 5–16% of it looks clear. That is the price of losing at most one useful tile, given the outliers in the scatter plot.
> - **Recall 0.993 = 140 of 141.** Every model method drops exactly the one tile the rule allows. CloudScore+ drops none (1.000).
> - **Everyone is far from ideal.** The best saves 0.19 of a possible 0.295, so about a third of the cloudy tiles still go down to protect one or two hard useful tiles.

**3b+. Megabytes, not just tiles.** The two candidates send different tile sizes (13 bands × 512 × 512 × 2 bytes = 6.8 MB; 4 bands = 2.1 MB). Compare what actually goes down the link:

```python
MB = {"R5_effl0_13b": 13 * 512 * 512 * 2 / 1e6, "R4_mnv3s_4b": 4 * 512 * 512 * 2 / 1e6}
for run, mb in MB.items():
    for k in ("hard", "soft"):
        p = choose(CURVES[f"{run}_{k}"])
        kept = int(round((1 - p["saved"]) * len(val)))
        print(f"{run:14s} {k}: sends {kept:3d}/{len(val)} tiles = {kept * mb:6.0f} MB "
              f"(no filter: {len(val) * mb:.0f} MB)")
```

> **What this code does:** converts “share of tiles dropped” into megabytes. One tile is bands × 512 × 512 pixels × 2 bytes (uint16): 6.8 MB at 13 bands, 2.1 MB at 4 bands. `kept` is the number of tiles that pass the threshold, and kept × tile size is what goes down the link.

The share saved shows how good the filter is; the megabytes show the whole system, sensor choice included.

```

R5_effl0_13b   hard: sends 172/200 tiles =   1172 MB (no filter: 1363 MB)
R5_effl0_13b   soft: sends 162/200 tiles =   1104 MB (no filter: 1363 MB)
R4_mnv3s_4b    hard: sends 179/200 tiles =    375 MB (no filter: 419 MB)
R4_mnv3s_4b    soft: sends 178/200 tiles =    373 MB (no filter: 419 MB)
```

> **Result:** R5 soft sends 162 tiles = **1,104 MB** (19% less than the 1,363 MB unfiltered). R4 hard sends 179 tiles = **375 MB** (10% less than 419 MB).
>
> **The sensor choice matters more than the filter.** R4 filters worse, yet sends about **3× fewer megabytes** than R5, because each 4-band tile is 3.2× smaller. Even with no filter at all, a 4-band sensor (419 MB) sends less than the best 13-band filter (1,104 MB). Put this in the write-up: the filter’s saving and the band choice are two separate levers, and here the bands win.

**3c. Operating curves.**

```python
fig, ax = plt.subplots(figsize=(8, 5))
for m, c in CURVES.items():
    is_cand = any(m.startswith(r) for r in CAND)
    ls = "-" if m.endswith("_hard") else "--"
    ax.plot(c["saved"], c["recall"], ls, lw=2 if is_cand else 1.2,
            color=None if is_cand else "gray", label=m)
    p = choose(c)
    ax.scatter(p["saved"], p["recall"], s=40, zorder=3)
ax.axhline(TARGET, color="red", lw=1, ls=":")
ax.axvline(ideal, color="black", lw=1, ls=":")
ax.text(ideal, 0.905, " ideal", fontsize=8)
ax.set_ylim(0.9, 1.005)
ax.set_xlabel("Downlink saved (share of tiles dropped)")
ax.set_ylabel(f"Useful-tile recall (useful = ≥{int(TAU * 100)}% clear)")
ax.set_title("Operating curves on val; dots = chosen threshold")
ax.legend(fontsize=7, loc="lower left")
plt.savefig("results/day06_operating_curves.png", dpi=110, bbox_inches="tight")
```

> **What this code does:** draws every method’s curve (x = downlink saved, y = useful-tile recall) and a dot at its chosen threshold. Candidates are thick and coloured; dashed lines are soft scores; baselines are grey. The red dotted line is the 99% target and the black dotted line is the ideal saving. The y-axis starts at 0.9 to zoom in on the region that matters.

**Read it like this:** a curve further right at the red line saves more bandwidth for the same safety. Does soft beat hard for the candidates? How far are they from UNetMobV2 and from CloudScore+?

![Val operating curves](../../results/day06_operating_curves.png)

> **Result:**
>
> - **The curves are staircases.** Each step down is one useful tile being dropped (0.7% recall).
> - **They stay above about 98.6% until roughly 0.15–0.22 saved, then fall steeply.** By the ideal saving (0.295) every method is down to about 93–94% recall.
> - **R5 soft (orange dashed) and UNetMobV2 track each other closely.**
> - **CloudScore+ holds 100% the longest but drops off first** (the left grey line).
> - **The target sits on a knife edge.** Allowing 98.6% (two lost tiles) instead of 99% would move R5 from about 0.19 to about 0.21–0.22 saved; the right target is a mission decision. Don’t change it now: the rule was fixed before looking.

## Step 4 — How sure is 99%? (40 min)

**4a. Bootstrap the recall at the chosen threshold.**

```python
rng = np.random.default_rng(0)

def boot_recall(u_true, u_pred, t, tau=TAU, n=2000):
    ok = ~np.isnan(u_pred); u_true, u_pred = u_true[ok], u_pred[ok]
    rs = []
    for _ in range(n):
        s = rng.integers(0, len(u_true), len(u_true))
        useful, keep = u_true[s] >= tau, u_pred[s] >= t
        rs.append((keep & useful).sum() / max(useful.sum(), 1))
    return np.percentile(rs, [2.5, 97.5])

for m in METHODS:
    t = choose(CURVES[m])["t"]
    lo, hi = boot_recall(u_true, val[m].to_numpy(dtype=float), t)
    print(f"{m:34s} t={t:.3f}  recall 95% interval [{lo:.3f}, {hi:.3f}]")
```

> **What this code does:** estimates how much the 99% could move on other tiles like these. It draws 200 tiles at random *with replacement* from the val set (some twice, some not at all), recomputes recall at the fixed threshold, and repeats 2,000 times. The 2.5th and 97.5th percentiles of those 2,000 recalls form a 95% interval.

If the lower end is well below 0.99, the 99% claim is not secure on 200 tiles. Say so in the write-up, and consider a slightly safer threshold (one step lower) for the edge runs.

```

R5_effl0_13b_hard                  t=0.050  recall 95% interval [0.978, 1.000]
R5_effl0_13b_soft                  t=0.130  recall 95% interval [0.978, 1.000]
R4_mnv3s_4b_hard                   t=0.045  recall 95% interval [0.977, 1.000]
R4_mnv3s_4b_soft                   t=0.100  recall 95% interval [0.978, 1.000]
cloudscore_cs_v1_hard              t=0.375  recall 95% interval [1.000, 1.000]
unetmobv2_v2_hard                  t=0.165  recall 95% interval [0.978, 1.000]
```

> **Result:** every model’s interval is about **\[0.977–0.978, 1.000\]**. The lower end is below 0.99, so **99% is not secure**: on a new set of similar tiles, recall could plausibly be 97.8%, about 3 of 141 useful tiles lost.
>
> CloudScore+ shows \[1.000, 1.000\] only because none of its useful val tiles fall below its threshold, so resampling can never produce a miss. That doesn’t mean it is perfect on new data.
>
> Write this in the findings and keep the frozen thresholds; Day 7’s test result is the real check.

**4b. Which useful tiles are dropped first?** List the useful tiles that each candidate would drop at a slightly higher threshold. These are the tiles that decide the threshold.

```python
for run in CAND:
    m = f"{run}_hard"
    t = choose(CURVES[m])["t"]
    risky = val[(val["u_true"] >= TAU) & (val[m] < t + 0.1)].sort_values(m)
    print(run, "useful tiles closest to being dropped:")
    print(risky[["pos", "u_true", m]].head(5).round(3).to_string(index=False))
```

> **What this code does:** for each candidate, lists the useful tiles whose predicted clear share is closest to the threshold (below t + 0.1), sorted from lowest. These are the tiles the threshold is protecting; the first row is the one the 99% rule lets go.

Plot two or three of them (Day 3 Step 5b code with `pos`). Day 5 found that bright, mixed surfaces (wetland, bare soil, shrubland) cause most false alarms, and that R5 also struggles with permanent snow. Check whether these risky tiles fit that pattern.

```
R5_effl0_13b useful tiles closest to being dropped:
  pos  u_true  R5_effl0_13b_hard
  217   0.741              0.043
 1086   0.470              0.054
 2156   0.308              0.123
42887   0.337              0.129
 3624   0.476              0.141
R4_mnv3s_4b useful tiles closest to being dropped:
  pos  u_true  R4_mnv3s_4b_hard
  176   0.349             0.013
  217   0.741             0.050
  218   0.643             0.119
 1086   0.470             0.128
43427   0.398             0.142
```

> **Result:**
>
> - **pos 217 is the key tile.** It is 74% clear, yet both models see only 4–5% clear. For R5 hard (t 0.050) it is the one dropped tile. For R4 hard (t 0.045) it survives at 0.050, and the dropped tile is pos 176 (35% clear, predicted 1.3%).
> - **pos 1086** (47% clear) is also near the edge for both models.
> - **Both models fail on the same tiles**, which points to the tiles, not the architectures: unusual surfaces, haze, or labels that may be wrong.
> - **Next action:** plot pos 217, 1086 and 176 (RGB, label, prediction). If the label of 217 looks wrong, note it as a likely label error. One such tile is setting the threshold for the whole system.

**Seasonal snow check.** WorldCover maps only permanent snow, so measure snow directly with the normalized difference snow index, NDSI = (B3 − B11) / (B3 + B11). Snow is bright in green (B3) and dark in shortwave infrared (B11), so values above about 0.4 usually mean snow. Clouds stay bright in B11, so they score low. This uses the raw 13-band file, so it works for both candidates.

```python
def snow_share(pos, split="val"):
    """Share of truly clear pixels in a tile that look like snow (NDSI > 0.4)."""
    f = f"{ROOT}/{split}/{pos:06d}_img.npy"
    x = np.load(f).astype(np.float32) * 1e-4
    ndsi = (x[2] - x[11]) / (x[2] + x[11] + 1e-6)     # index 2 = B03, 11 = B11
    clear = np.load(f.replace("_img", "_lbl")) == 0
    return float(((ndsi > 0.4) & clear).sum() / max(clear.sum(), 1))

val["snow_share"] = [snow_share(p) for p in val["pos"]]
useful = val["u_true"] >= TAU
print("useful tiles with >20% snowy clear ground:", int((useful & (val["snow_share"] > 0.2)).sum()))
for run in CAND:
    m = f"{run}_hard"
    t = choose(CURVES[m])["t"]
    risky = val[useful & (val[m] < t + 0.1)]
    print(run, "mean snow share: risky tiles", round(risky["snow_share"].mean(), 3),
          "| all useful tiles", round(val.loc[useful, "snow_share"].mean(), 3))
```

> **What this code does:** computes NDSI = (B3 − B11) / (B3 + B11) for every pixel of a tile (`x[2]` is B03 green, `x[11]` is B11 shortwave infrared; `1e-6` avoids dividing by zero). It then takes the share of truly clear pixels with NDSI > 0.4, i.e. clear ground that looks like snow. It compares that share between the risky tiles and all useful tiles.

If the risky tiles have a much higher snow share than useful tiles in general, seasonal snow is what forces the threshold down. That gives you a concrete fix for later: more snowy training patches, or keeping B11.

```
useful tiles with >20% snowy clear ground: 28
R5_effl0_13b mean snow share: risky tiles 0.112 | all useful tiles 0.164
R4_mnv3s_4b mean snow share: risky tiles 0.064 | all useful tiles 0.164
```

> **Result: seasonal snow is not what forces the threshold down.** 28 of the 141 useful tiles have more than 20% snowy clear ground. But the risky tiles are *less* snowy than average (R5: 0.112, R4: 0.064 vs. 0.164 for all useful tiles). The tiles that decide the threshold are something else, which is why looking at pos 217 and 1086 matters. Day 3’s snowy false alarms were real pixel errors, but at tile level they don’t push useful tiles below the threshold.

**4c. Sensitivity to the usefulness cut-off.**

```python
rows = []
for tau in [0.1, 0.3, 0.5]:
    for m in METHODS:
        p = choose(curve(u_true, val[m].to_numpy(dtype=float), tau=tau))
        rows.append({"tau": tau, "method": m, "t": p["t"], "saved": p["saved"],
                     "ideal": 1 - (u_true >= tau).mean()})
sens = pd.DataFrame(rows)
sens.pivot(index="method", columns="tau", values="saved").round(3)
```

> **What this code does:** repeats the whole selection for three usefulness cut-offs. τ = 0.1 counts a tile as useful if only 10% is clear (lenient), τ = 0.5 only if half is clear (strict). `pivot` arranges the saving with one row per method and one column per τ.

A mission that only wants nearly clear tiles (τ = 0.5) can drop far more; one that accepts mostly cloudy tiles (τ = 0.1) saves less. Report τ = 0.3 as the main result and the other two as a range.

| **tau** | **0.1** | **0.3** | **0.5** |
| --: | --: | --: | --: |
| **method** |  |  |  |
| **R4\_mnv3s\_4b\_hard** | 0.005 | 0.105 | 0.155 |
| **R4\_mnv3s\_4b\_soft** | 0.010 | 0.110 | 0.195 |
| **R5\_effl0\_13b\_hard** | 0.000 | 0.140 | 0.290 |
| **R5\_effl0\_13b\_soft** | 0.025 | 0.190 | 0.295 |
| **cloudscore\_cs\_v1\_hard** | 0.050 | 0.125 | 0.270 |
| **unetmobv2\_v2\_hard** | 0.055 | 0.190 | 0.365 |

> **Result:**
>
> - **τ = 0.1:** almost nothing can be dropped (0–5.5%). Keeping every tile with 10% clear ground leaves only fully overcast tiles to drop, and the models can’t separate those from nearly overcast ones safely. R5 hard saves nothing at all.
> - **τ = 0.5:** savings roughly double. R5 soft 0.295, UNetMobV2 0.365, CloudScore+ 0.270, R4 0.155–0.195.
> - **For the write-up:** “saves 0–30% of downlink depending on how clear a tile must be to count as useful (main setting τ = 0.3: 19%).” The mission’s definition of “useful” matters as much as the model.

## Step 5 — Freeze the thresholds and write the findings (30 min)

**5a. Pick hard or soft per candidate:** the one that saves more at 99% recall on val. If they differ by less than 0.01, take **hard**: it is simpler to compute on board (no softmax over the whole tile).

**5b. Freeze.** These numbers must not change after today; Day 7 applies them to test once.

```python
import json

frozen = {"tau": TAU, "target_recall": TARGET, "tile_px": 512, "chosen_on": "val", "methods": {}}
for run in CAND:
    picks = {k: choose(CURVES[f"{run}_{k}"]) for k in ("hard", "soft")}
    k = "soft" if picks["soft"]["saved"] - picks["hard"]["saved"] >= 0.01 else "hard"
    frozen["methods"][run] = {"score": k, "t": float(picks[k]["t"]),
                              "val_recall": float(picks[k]["recall"]),
                              "val_saved": float(picks[k]["saved"])}
for m in METHODS:
    if not any(m.startswith(r) for r in CAND):
        p = choose(CURVES[m])
        frozen["methods"][m.replace("_hard", "")] = {"score": "hard", "t": float(p["t"]),
                                                     "val_recall": float(p["recall"]),
                                                     "val_saved": float(p["saved"])}
json.dump(frozen, open("results/day06_thresholds.json", "w"), indent=1)
print(json.dumps(frozen, indent=1))
```

> **What this code does:** for each candidate, compares hard and soft at the 99% rule and takes soft only if it saves at least 0.01 more (otherwise hard, which is simpler on board). It writes the chosen score, threshold, val recall and val saving for the candidates and both baselines to `day06_thresholds.json`. Day 7 reads this file and must not change it.

```
{
 "tau": 0.3,
 "target_recall": 0.99,
 "tile_px": 512,
 "chosen_on": "val",
 "methods": {
  "R5_effl0_13b": {
   "score": "soft",
   "t": 0.13,
   "val_recall": 0.9929078014184397,
   "val_saved": 0.18999999999999995
  },
  "R4_mnv3s_4b": {
   "score": "hard",
   "t": 0.045,
   "val_recall": 0.9929078014184397,
   "val_saved": 0.10499999999999998
  },
  "cloudscore_cs_v1": {
   "score": "hard",
   "t": 0.375,
   "val_recall": 1.0,
   "val_saved": 0.125
  },
  "unetmobv2_v2": {
   "score": "hard",
   "t": 0.165,
   "val_recall": 0.9929078014184397,
   "val_saved": 0.18999999999999995
  }
 }
}

```

> **Result (5a decision):**
>
> - **R5:** soft saves 0.190 vs. 0.140 for hard (+0.05), so **soft, t = 0.13**.
> - **R4:** soft saves only 0.005 more (0.110 vs. 0.105), below the 0.01 bar, so **hard, t = 0.045**.
> - **Baselines:** CloudScore+ hard t = 0.375; UNetMobV2 hard t = 0.165. The file matches the summary table.

**Findings (5c)**

On 200 val tiles (141 useful at τ = 0.3), the frozen rules keep 140 of 141 useful tiles (99.3%) for both candidates. EfficientNet-Lite0 with the soft score (R5, t = 0.13) drops 19% of tiles and catches 63% of the cloudy ones, matching the UNetMobV2 reference. MobileNetV3-S with 4 bands (R4, hard, t = 0.045) saves 10.5%, less than CloudScore+ (12.5%), but its 2.1 MB tiles mean it sends 375 MB against R5’s 1,104 MB and 1,363 MB unfiltered. A perfect filter would drop 29.5%; the gap comes from a few useful tiles that the models see as almost fully cloudy (pos 217: 74% clear, predicted 4–5%), which force the thresholds down to 5–13%. The bootstrap interval for recall is \[0.978, 1.000\], so 99% is not secure on 141 useful tiles. Seasonal snow is not the cause: the risky tiles are less snowy than average. Savings range from 0–5% at τ = 0.1 to 16–30% at τ = 0.5, and the val set’s balanced cloud mix means real-world savings may differ.

**5c. Write the findings** under this step (4–6 sentences, with numbers):

1. Each candidate's frozen threshold, score type, and val saving at ≥ 99% useful-tile recall, vs. the ideal saving.
2. How that compares with CloudScore+ and UNetMobV2 on the same rule.
3. The bootstrap interval, and whether 99% looks secure.
4. What kind of useful tile is dropped first.
5. The caveat: savings reflect the val set's balanced cloud mix.

**5d. Commit** `results/day06_*`.

## End-of-day checks

- [ ] Tile scores (hard and soft) for both candidates on all 200 val tiles
- [ ] CloudScore+ and UNetMobV2 tile scores on val (few or no missing)
- [ ] Summary table at 99% recall, with the ideal saving
- [ ] `day06_operating_curves.png` saved
- [ ] Bootstrap intervals computed; the risky useful tiles looked at
- [ ] τ sensitivity table (0.1 / 0.3 / 0.5)
- [ ] `day06_thresholds.json` written; **test not used anywhere today**
- [ ] Findings written; results committed

## Lab log

| Field | Entry |
| --- | --- |
| Hours worked |  |
| Candidates (A, B) | R5\_effl0\_13b (EfficientNet-Lite0, 13 bands); R4\_mnv3s\_4b (MobileNetV3-S, 4 bands) |
| Useful val tiles at τ = 0.3 (of 200); ideal saving | 141 of 200; ideal saving 0.295 |
| A: score type, t, val saving | R5: soft, t = 0.13, saved 0.190 (1,104 of 1,363 MB sent) |
| B: score type, t, val saving | R4: hard, t = 0.045, saved 0.105 (375 of 419 MB sent) |
| CloudScore+ / UNetMobV2: t, val saving | CloudScore+: t = 0.375, saved 0.125 (recall 1.000). UNetMobV2: t = 0.165, saved 0.190 |
| Soft vs. hard: which won, by how much | Soft won for R5 (+0.050 saved); for R4 only +0.005, so hard was kept |
| Bootstrap recall interval (A, B) | R5 soft \[0.978, 1.000\]; R4 hard \[0.977, 1.000\]; 99% not secure |
| Saving range for τ = 0.1 / 0.5 (A) | R5 soft: 0.025 at τ = 0.1, 0.295 at τ = 0.5 |
| What the first-dropped useful tiles look like | pos 217 (74% clear, predicted 4–5% by both models), pos 1086 (47%), pos 176 (35%, R4’s dropped tile). Less snowy than average, so not seasonal snow; plot them to check for haze or label errors |
| Problems and fixes | CKPTS listed only R3: the `cloud-grid` output with all 8 checkpoints wasn’t attached → attached the version whose runs.csv has R1–R8 |
| First task tomorrow | Plot pos 217, 1086, 176; commit `day06_thresholds.json`; start Day 7 (test once) |

## Self-test

- 1\. Why choose the largest threshold that still meets 99% recall?

  A larger threshold drops more cloudy tiles and saves more bandwidth. The largest one that still keeps 99% of useful tiles gives the most saving within the safety limit.
- 2\. Why tune the threshold on val and not on test?

  A threshold picked on a set fits that set's particular tiles, so its score there is optimistic. Test must stay unseen to give an honest estimate.
- 3\. With 140 useful val tiles, what does "99% recall" really allow?

  At most one dropped useful tile (1 of 140 = 0.7%). One unlucky tile can move the threshold, which is why the bootstrap interval matters.
- 4\. When can a soft score beat a hard one?

  When the model is mildly unsure over large areas, e.g. calling hazy ground "thin cloud" at 55%. Hard counting drops those pixels completely; the soft average keeps most of their weight, so the tile is less likely to be dropped.
- 5\. Why might real-world savings be higher than on this val set?

  Val was sampled with equal numbers of clear, mixed and cloudy patches. Real imagery is cloudier on average (roughly two-thirds cloud cover globally), so more tiles would be droppable.

**Tomorrow (Day 7):** apply the frozen thresholds to test once, report test recall and saving for every method, break results down by surface type, and lock the Phase 4 numbers.
