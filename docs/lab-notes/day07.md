# Day 07 — Test once: the final keep/drop numbers

Dec 23, 2026

By tonight the thresholds frozen on Day 6 have been applied to the 200 test tiles exactly once, for both candidates and both baselines. You know the true useful-tile recall, the downlink saved and the megabytes sent, where useful tiles were lost, and how the savings change with a cloudier mix. **Checkpoint:** `results/day07_phase4.json` and `results/day07_phase4_table.csv`. These are the numbers that go in the README and the application.

| Block | Time |
| --- | --- |
| Study | 30 min |
| Step 1 — Setup and helpers | 20 min |
| Step 2 — Test tile scores (baseline download \~10–20 min) | 40 min |
| Step 3 — Apply the frozen thresholds | 30 min |
| Step 4 — Lost tiles by surface and snow (land-cover download \~10–20 min) | 60 min |
| Step 5 — Other cloud mixes | 30 min |
| Step 6 — Lock and write | 30 min |
| Checks and lab log | 20 min |

## Rules for today

1. **Use the frozen thresholds as they are.** Read them from `results/day06_thresholds.json`; do not type numbers by hand.
2. **Score test once.** Steps 3–5 only describe the result; none of them picks anything.
3. **No retuning.** If a candidate misses 99% recall on test, that is a finding to report, not a reason to change t. Changing t after seeing test turns test into a second validation set, and the reported number would no longer be honest.
4. **Report everything:** both candidates, both baselines, with the bootstrap interval and the number of useful tiles actually dropped.

The Day 6 caveats still hold: the test set has a balanced cloud mix (50 patches per clear-share bin), and with roughly 140 useful tiles each one is worth about 0.7 percentage points of recall.

## What Day 6 says to expect (write your guesses before Step 3)

Write a guess for each method in the last column **before** you run Step 3. Comparing the test result with a guess you wrote down beforehand is the honest way to show whether val predicted test.

| Method | Frozen t | Val recall | Val saved | Val MB sent | Val 95% CI for recall | Your guess for test |
| --- | --- | --- | --- | --- | --- | --- |
| R5 soft (EffNet-Lite0, 13 bands) | 0.130 | 0.993 | 0.190 | 1,104 of 1,363 | \[0.978, 1.000\] |  |
| R4 hard (MobileNetV3-S, 4 bands) | 0.045 | 0.993 | 0.105 | 375 of 419 | \[0.977, 1.000\] |  |
| CloudScore+ hard | 0.375 | 1.000 | 0.125 | 13-band | \[1.000, 1.000\]\* |  |
| UNetMobV2 hard | 0.165 | 0.993 | 0.190 | 13-band | about \[0.978, 1.000\] |  |

\* CloudScore+’s val interval is \[1, 1\] only because it lost no val tile; it says nothing about test.

What Day 6 tells you about today:

- **Recall:** losing **0 to 3** useful test tiles is within what val predicted. A result of 98.6% (2 lost) is not a failure of the method; it is the interval coming true. More than 3 lost would mean val was optimistic.
- **Saving:** the threshold is frozen, so the saving depends only on how many test tiles score below t. Test uses the same balanced bins, so expect a saving close to val; a few points either way is noise at 200 tiles.
- **Which tiles get lost:** on val the thresholds were set by a few useful tiles the models saw as almost fully cloudy (pos 217: 74% clear, predicted 4–5%). Snow was not the cause. Expect the same kind of tile on test, so Step 4 now checks for these “confident misses” and looks at them.
- **Megabytes:** R4 sent about 3× fewer MB than R5 on val despite filtering less. Check that this holds on test; it is likely the strongest line in the write-up.

> **How it turned out** (filled in after Step 3):
>
> - **R4 came in exactly as Day 6 predicted:** 1 of 146 useful tiles lost (99.3%), inside its val interval.
> - **R5 did not:** 10 of 146 lost (93.2%), far outside the 0–3 its val interval allowed. Val was optimistic for R5.
> - **UNetMobV2** lost 2 (98.6%), inside its interval. **CloudScore+** lost 7 (95.2%), which shows that its \[1, 1\] val interval really said nothing.
> - **Megabytes held:** R4 sent 363 MB against R5’s 1,050 MB.
> - **The losses were a different kind of tile than on val.** There were no confident misses; R5 lost medium-clear tiles (33–50% clear) instead.
>
> The rest of this tab explains each result under its output.

## Study (30 min)

**1. Why test only once.** Every look at a score followed by a change tunes the system to that data. Val absorbed all of Day 6’s choices (hard vs. soft, t). Test has had none, so its numbers estimate performance on new places. Running test, disliking the result and adjusting would quietly destroy that.

**2. The generalization gap.** Compare val and test at the same frozen t. A small drop in recall is normal: t was chosen to sit just at 99% on val, so on new tiles some will fall just below it. A large drop means val was unlucky or unrepresentative. Report the gap either way; it tells a reader how much to trust the 99%.

**3. Group breakdowns.** An overall recall of 99% can hide a group where it is 80%. Splitting the test tiles by dominant surface (WorldCover) and by seasonal snow (NDSI) shows whether lost tiles concentrate somewhere. With only a few tiles per group, report counts (“2 of 9 snowy useful tiles dropped”) rather than percentages.

**4. Reweighting to another cloud mix.** Each test tile can be given a weight so that the cloud-cover bins match a different target mix. Weighted recall and saving then estimate what would happen under that mix, without new data. The rule is simple: weight of a tile = target share of its bin ÷ test share of its bin. The answer is only as good as the target mix, so label each mix as a scenario, not a fact.

**5. What “locked” means.** Once today’s numbers are written to `day07_phase4.json` and committed, they are the project’s Phase 4 result. Later improvements (a retrained model, a new threshold) get a new name and a new test, never an edit to these.

## Step 1 — Setup, frozen thresholds and helpers (20 min)

**1a. Session.** Attach the cache dataset and the `cloud-grid` version that holds all 8 checkpoints (the one whose `runs.csv` has R1–R8). GPU T4, Internet on. Run Day 5’s Step 1b and 1d cells; the checkpoint list must show R4 and R5.

**1b. Load the frozen thresholds.** The file was committed on Day 6, so `git pull` brings it. If it’s missing, upload it as a small dataset and point the path at it.

```python
import json
FROZEN = json.load(open("results/day06_thresholds.json"))
TAU, TARGET = FROZEN["tau"], FROZEN["target_recall"]
CAND = [m for m in FROZEN["methods"] if m.startswith("R")]
print("tau", TAU, "| target", TARGET, "| candidates", CAND)
for m, v in FROZEN["methods"].items():
    print(f"{m:20s} score={v['score']:4s} t={v['t']:.3f}  val recall={v['val_recall']:.3f}  val saved={v['val_saved']:.3f}")
```

```
tau 0.3 | target 0.99 | candidates ['R5_effl0_13b', 'R4_mnv3s_4b']
R5_effl0_13b         score=soft t=0.130  val recall=0.993  val saved=0.190
R4_mnv3s_4b          score=hard t=0.045  val recall=0.993  val saved=0.105
cloudscore_cs_v1     score=hard t=0.375  val recall=1.000  val saved=0.125
unetmobv2_v2         score=hard t=0.165  val recall=0.993  val saved=0.190
```

> **Expected output** (from Day 6): tau 0.3, target 0.99, candidates R5\_effl0\_13b and R4\_mnv3s\_4b. R5 score=soft t=0.130 saved 0.190; R4 score=hard t=0.045 saved 0.105; cloudscore\_cs\_v1 hard t=0.375; unetmobv2\_v2 hard t=0.165. If any value differs, you have an old or edited file: stop and find the committed version.

**1c. Helpers.** `tile_scores` is the same function as Day 6 Step 1b; copy that cell. The cell below adds the baseline reader (as Day 6 Step 2), a function that applies a fixed threshold, and the bootstrap.

```python
import time, tacoreader, rasterio as rio
import pandas as pd
from tqdm import tqdm

extra = tacoreader.load("tacofoundation:cloudsen12-extra")
LAYERS = ["cloudmask_cloudscore_cs_v1", "cloudmask_unetmobv2_v2"]

def read_layer(sample, name):
    ids = sample["tortilla:id"].tolist()
    with rio.open(sample.read(ids.index(name))) as src:
        return src.read(1)

def to4(name, m):
    m = m.astype(np.int64)
    if name == "cloudmask_cloudscore_cs_v1":
        return (m < 0.6 * max(m.max(), 1)).astype(np.int64)
    if name.startswith("cloudmask_unetmobv2"):
        return np.where(m <= 3, m, 255)
    raise ValueError(name)

def baseline_scores(split):
    ds = data.CloudDataset(ROOT, split)
    mdir = f"/kaggle/working/data/baseline_masks_{split}"; os.makedirs(mdir, exist_ok=True)
    rows = []
    for i in tqdm(range(len(ds))):
        pos = ds.pos(i)
        y = np.load(ds.imgs[i].replace("_img", "_lbl"))
        f = f"{mdir}/{pos:06d}.npz"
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
            masks, valid = np.load(f), y <= 3
            n = max(valid.sum(), 1)
            for name in LAYERS:
                if masks[name].shape == y.shape:
                    row[name.replace("cloudmask_", "") + "_hard"] = ((to4(name, masks[name]) == 0) & valid).sum() / n
        rows.append(row)
    return pd.DataFrame(rows)

def apply_t(u_true, u_pred, t, tau=TAU, w=None):
    """Results of one fixed threshold. w = optional per-tile weights (Step 5)."""
    ok = ~np.isnan(u_pred)
    u_true, u_pred = u_true[ok], u_pred[ok]
    w = np.ones(len(u_true)) if w is None else np.asarray(w)[ok]
    useful, keep = u_true >= tau, u_pred >= t
    return {"n_tiles": int(ok.sum()), "n_useful": int(useful.sum()),
            "useful_dropped": int((useful & ~keep).sum()),
            "recall": (w * (keep & useful)).sum() / max((w * useful).sum(), 1e-9),
            "saved": (w * ~keep).sum() / w.sum(),
            "useless_dropped": (w * (~keep & ~useful)).sum() / max((w * ~useful).sum(), 1e-9),
            "kept": int(keep.sum())}

rng = np.random.default_rng(0)
def boot_recall(u_true, u_pred, t, tau=TAU, n=2000):
    ok = ~np.isnan(u_pred); u_true, u_pred = u_true[ok], u_pred[ok]
    rs = []
    for _ in range(n):
        s = rng.integers(0, len(u_true), len(u_true))
        useful, keep = u_true[s] >= tau, u_pred[s] >= t
        rs.append((keep & useful).sum() / max(useful.sum(), 1))
    return np.percentile(rs, [2.5, 97.5])
```

## Step 2 — Test tile scores (40 min, mostly download)

```python
test = None
for run in CAND:
    df = tile_scores(run, "test")
    test = df if test is None else test.merge(df.drop(columns="u_true"), on="pos")
test = test.merge(baseline_scores("test"), on="pos", how="left")
test.to_csv("results/day07_tile_scores_test.csv", index=False)
print(len(test), "test tiles | useful at tau:", int((test["u_true"] >= TAU).sum()))
print(test.isna().sum())
```

**Checks:** 200 tiles, no missing candidate columns, few or no missing baseline columns. Write the number of useful test tiles in the log; it is the denominator of every recall today.

```
200 test tiles | useful at tau: 146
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

> **Result:** 200 test tiles, **146 useful** (val had 141), and no missing values for any method, so every baseline mask downloaded. **146 is the denominator of every recall today:** one lost tile = 0.7 points.

## Step 3 — Apply the frozen thresholds once (30 min)

**3a. The Phase 4 table.** One row per method: its frozen t, val vs. test recall, the bootstrap interval, how many useful tiles were actually dropped, and what was saved, including megabytes (4-band tiles are 2.1 MB, 13-band 6.8 MB; baselines assume a 13-band sensor).

```python
MB13, MB4 = 13 * 512 * 512 * 2 / 1e6, 4 * 512 * 512 * 2 / 1e6
u_true = test["u_true"].to_numpy()
rows = []
for m, v in FROZEN["methods"].items():
    u = test[f"{m}_{v['score']}"].to_numpy(dtype=float)
    r = apply_t(u_true, u, v["t"])
    lo, hi = boot_recall(u_true, u, v["t"])
    mb = MB4 if "_4b" in m else MB13
    rows.append({"method": m, "score": v["score"], "t": v["t"],
                 "val_recall": v["val_recall"], "test_recall": r["recall"],
                 "recall_95ci": f"[{lo:.3f}, {hi:.3f}]",
                 "useful_dropped": f"{r['useful_dropped']}/{r['n_useful']}",
                 "val_saved": v["val_saved"], "test_saved": r["saved"],
                 "cloudy_caught": r["useless_dropped"],
                 "MB_sent": r["kept"] * mb, "MB_no_filter": r["n_tiles"] * mb})
phase4 = pd.DataFrame(rows)
phase4.to_csv("results/day07_phase4_table.csv", index=False)
print("Ideal test saving (drop exactly the non-useful tiles):", round(1 - (u_true >= TAU).mean(), 3))
phase4.round(3)
```

```

Ideal test saving (drop exactly the non-useful tiles): 0.27

```

|  | **method** | **score** | **t** | **val\_recall** | **test\_recall** | **recall\_95ci** | **useful\_dropped** | **val\_saved** | **test\_saved** | **cloudy\_caught** | **MB\_sent** | **MB\_no\_filter** |
| --: | --: | --: | --: | --: | --: | --: | --: | --: | --: | --: | --: | --: |
| **0** | R5\_effl0\_13b | soft | 0.130 | 0.993 | 0.932 | \[0.887, 0.972\] | 10/146 | 0.190 | 0.230 | 0.667 | 1049.625 | 1363.149 |
| **1** | R4\_mnv3s\_4b | hard | 0.045 | 0.993 | 0.993 | \[0.977, 1.000\] | 1/146 | 0.105 | 0.135 | 0.481 | 362.807 | 419.430 |
| **2** | cloudscore\_cs\_v1 | hard | 0.375 | 1.000 | 0.952 | \[0.914, 0.986\] | 7/146 | 0.125 | 0.210 | 0.648 | 1076.888 | 1363.149 |
| **3** | unetmobv2\_v2 | hard | 0.165 | 0.993 | 0.986 | \[0.965, 1.000\] | 2/146 | 0.190 | 0.190 | 0.667 | 1104.151 | 1363.149 |

> **Result** (ideal test saving 0.270; val’s was 0.295):
>
> | Method | Test recall \[95% CI\] | Lost | Saved (val → test) | Cloudy tiles caught | MB sent / unfiltered |
> | --- | --- | --- | --- | --- | --- |
> | **R4 hard**, t 0.045 | **0.993** \[0.977, 1.000\] | 1/146 | 0.105 → 0.135 | 48% | **363 / 419** |
> | **R5 soft**, t 0.13 | **0.932** \[0.887, 0.972\] | 10/146 | 0.190 → 0.230 | 67% | 1,050 / 1,363 |
> | UNetMobV2 hard, t 0.165 | 0.986 \[0.965, 1.000\] | 2/146 | 0.190 → 0.190 | 67% | 1,104 / 1,363 |
> | CloudScore+ hard, t 0.375 | 0.952 \[0.914, 0.986\] | 7/146 | 0.125 → 0.210 | 65% | 1,077 / 1,363 |
>
> **How to read it:**
>
> - **R4 is the only method that met 99% on test,** baselines included. Its recall is identical to val (1 tile lost), and it saved a bit more than on val (+0.03).
> - **R5 missed badly.** It lost 10 tiles; its whole test interval sits below 0.99, so this is not bad luck on one tile. It saved more than on val (+0.04), but those extra drops were useful tiles: the scores moved down on test, so more useful tiles fell under t = 0.13.
> - **This doesn’t mean the Day 6 method was wrong.** The bootstrap only measures how much results vary *between tiles like the val tiles*. Test comes from different places (split by ROI), so a shift between places isn’t covered. Choosing soft over hard on 200 val tiles was also one more choice that could fit val by chance (see 4g).
> - **The baselines show the same pattern.** CloudScore+ also lost 7 tiles despite its perfect val score; UNetMobV2 stayed stable. The task is harder than val made it look for every method except UNetMobV2 and R4.
> - **Megabytes:** R4 sends 2.9× less than R5 (363 vs 1,050 MB). Even unfiltered, the 4-band stream (419 MB) is smaller than the best filtered 13-band stream. The band choice still beats the filter.
>
> **Rule 3 applies: report R5’s 93.2% as it is.** Do not change its threshold.

**3b. Read it like this**

- **Did each candidate keep ≥ 99% of useful test tiles?** If not, how many tiles short (e.g. 2 of 140 dropped = 98.6%)? Report it as it is.
- **Generalization gap:** test recall minus val recall, and test saved minus val saved, for each method. A recall drop of one or two tiles is expected; t was set right at the edge on val.
- **Candidates vs. baselines** at their own frozen thresholds: who saves more, at what recall?
- **Megabytes:** R4 sends 2.1 MB tiles. Even if it drops fewer tiles than R5, it may send far fewer megabytes in total.

**3d. Compare with your guesses.** Fill a new column in the prediction table at the top: test recall, tiles lost, saved. For each method, say in one line whether it landed inside the val interval.

**3c. Test operating curves, for the picture only.** The full curve on test is shown so readers can see the margin around the frozen point. The point itself (the dot) is the only number that counts.

```python
import matplotlib.pyplot as plt
TS = np.round(np.linspace(0, 1, 201), 3)

def curve(u_true, u_pred):
    ok = ~np.isnan(u_pred)
    return pd.DataFrame([{**apply_t(u_true[ok], u_pred[ok], t), "t": t} for t in TS])

fig, ax = plt.subplots(figsize=(8, 5))
for m, v in FROZEN["methods"].items():
    u = test[f"{m}_{v['score']}"].to_numpy(dtype=float)
    c = curve(u_true, u)
    line, = ax.plot(c["saved"], c["recall"], lw=2 if m in CAND else 1.2,
                    color=None if m in CAND else "gray", label=f"{m} ({v['score']})")
    p = apply_t(u_true, u, v["t"])
    ax.scatter(p["saved"], p["recall"], s=60, zorder=3, color=line.get_color())
ax.axhline(TARGET, color="red", lw=1, ls=":")
ax.set_ylim(0.85, 1.005)
ax.set_xlabel("Downlink saved (share of tiles dropped)"); ax.set_ylabel("Useful-tile recall")
ax.set_title("Test set; dots = thresholds frozen on val")
ax.legend(fontsize=8, loc="lower left")
plt.savefig("results/day07_test_curves.png", dpi=110, bbox_inches="tight")
```

![Test operating curves with frozen thresholds](../../results/day07_test_curves.png)

> **Result:**
>
> - **R5 (blue) leaves 100% earliest,** at about 7% saved, and is down to about 0.986 by 10%. Its frozen dot (0.23, 0.932) sits far down the slope.
> - **R4 (orange) runs slightly above R5** across most of the range. Its dot (0.135, 0.993) is right at the last step above the red 99% line, the same edge position as on val.
> - **UNetMobV2** (grey dot at 0.19, 0.986) is the right-most curve near the top, i.e. the best trade-off on test. **CloudScore+’s** dot (0.21, 0.952) has fallen down its curve.
> - **On test, no method could have saved more than about 10–19% at 99% recall,** even with a perfect threshold choice. The 99% target is costly on this data.

## Step 4 — Where the useful tiles were lost (60 min)

**4a. Label every test tile** with its dominant surface (WorldCover) and its seasonal-snow share (NDSI).

Run Day 5’s Step 5a cell to rebuild `LC` (the land-cover maps of the 200 test patches; it re-downloads them in a new session). Also copy `snow_share` from Day 6 Step 4b. Then:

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
useful tiles with >20% snowy clear ground: 28
R5_effl0_13b mean snow share: risky tiles 0.112 | all useful tiles 0.164
R4_mnv3s_4b mean snow share: risky tiles 0.064 | all useful tiles 0.164
```

> **Note:** this is Day 6’s val output, printed again when you re-ran the Day 6 cells to get `snow_share`. These are val tiles, not test; they are kept here only as the reference for 4e.

```python
WC = {10: "tree", 20: "shrub", 30: "grass", 40: "crop", 50: "built", 60: "bare",
      70: "snow/ice", 80: "water", 90: "wetland", 95: "mangrove", 100: "moss/lichen"}
idx = {p: i for i, p in enumerate(TEST_POS)}

def dominant(lc):
    vals, cnt = np.unique(lc[lc > 0], return_counts=True)
    return WC.get(int(vals[cnt.argmax()]), "other") if len(vals) else "unknown"

test["surface"] = [dominant(LC[idx[p]]) for p in test["pos"]]
test["snow_share"] = [snow_share(p, "test") for p in test["pos"]]
test["snowy"] = np.where(test["snow_share"] > 0.2, "snowy (>20% of clear ground)", "not snowy")
print(test["surface"].value_counts())
print(test["snowy"].value_counts())
```

```

surface
tree           45
grass          35
crop           28
water          27
bare           23
shrub          14
built          13
wetland         8
moss/lichen     4
snow/ice        3
Name: count, dtype: int64
snowy
not snowy                       164
snowy (>20% of clear ground)     36
Name: count, dtype: int64
```

> **Result:** test is mostly tree, grass, crop, water and bare ground; only 3 tiles are mainly snow/ice by WorldCover. But **36 tiles have more than 20% snowy clear ground** (seasonal snow that WorldCover, a yearly map, doesn’t show), and 28 of those are useful, the same count as on val.

**4b. Dropped useful tiles per group.** Counts, not percentages: groups are small.

```python
def by_group(col):
    out = []
    for g, sub in test.groupby(col):
        row = {col: g, "tiles": len(sub), "useful": int((sub["u_true"] >= TAU).sum())}
        for m, v in FROZEN["methods"].items():
            r = apply_t(sub["u_true"].to_numpy(), sub[f"{m}_{v['score']}"].to_numpy(dtype=float), v["t"])
            row[f"{m} dropped"] = f"{r['useful_dropped']}/{r['n_useful']}"
        out.append(row)
    return pd.DataFrame(out).sort_values("useful", ascending=False)

by_surface = by_group("surface"); by_snow = by_group("snowy")
by_surface.to_csv("results/day07_lost_by_surface.csv", index=False)
by_snow.to_csv("results/day07_lost_by_snow.csv", index=False)
display(by_surface); display(by_snow)
```

|  | **surface** | **tiles** | **useful** | **R5\_effl0\_13b dropped** | **R4\_mnv3s\_4b dropped** | **cloudscore\_cs\_v1 dropped** | **unetmobv2\_v2 dropped** |
| --: | --: | --: | --: | --: | --: | --: | --: |
| **7** | tree | 45 | 35 | 2/35 | 1/35 | 3/35 | 0/35 |
| **3** | grass | 35 | 26 | 1/26 | 0/26 | 0/26 | 1/26 |
| **2** | crop | 28 | 20 | 2/20 | 0/20 | 0/20 | 1/20 |
| **8** | water | 27 | 18 | 1/18 | 0/18 | 1/18 | 0/18 |
| **0** | bare | 23 | 15 | 2/15 | 0/15 | 1/15 | 0/15 |
| **1** | built | 13 | 11 | 1/11 | 0/11 | 0/11 | 0/11 |
| **5** | shrub | 14 | 10 | 0/10 | 0/10 | 0/10 | 0/10 |
| **9** | wetland | 8 | 6 | 0/6 | 0/6 | 0/6 | 0/6 |
| **6** | snow/ice | 3 | 3 | 1/3 | 0/3 | 1/3 | 0/3 |
| **4** | moss/lichen | 4 | 2 | 0/2 | 0/2 | 1/2 | 0/2 |

| **snowy** | **tiles** | **useful** | **R5\_effl0\_13b dropped** | **R4\_mnv3s\_4b dropped** | **cloudscore\_cs\_v1 dropped** | **unetmobv2\_v2 dropped** |  |
| --: | --: | --: | --: | --: | --: | --: | --- |
| **0** | not snowy | 164 | 118 | 7/118 | 0/118 | 4/118 | 2/118 |
| **1** | snowy (>20% of clear ground) | 36 | 28 | 3/28 | 1/28 | 3/28 | 0/28 |

> **Result:**
>
> - **By surface, R5’s 10 losses are spread out:** tree 2, crop 2, bare 2, and one each in grass, water, built and snow/ice. No single surface explains them.
> - **By snow,** R5 lost 3 of 28 snowy useful tiles and 7 of 118 non-snowy. That is a somewhat higher rate on snow (11% vs. 6%), but with 3 tiles it is a hint, not a finding.
> - **R4 lost 0 of 118 non-snowy and 1 of 28 snowy.** Its only failure is a snow tile.
> - **CloudScore+** loses tiles on tree (3), water, bare, snow/ice and moss; **UNetMobV2** only on grass and crop.

**4c. Look at every dropped useful tile.** There should be only a handful. List them, then plot each one (Day 3 Step 5b code with `pos`).

```python
for run in CAND:
    v = FROZEN["methods"][run]
    col = f"{run}_{v['score']}"
    lost = test[(test["u_true"] >= TAU) & (test[col] < v["t"])]
    print(f"\n{run}: {len(lost)} useful tiles dropped")
    print(lost[["pos", "u_true", col, "surface", "snow_share"]].round(3).to_string(index=False))
```

```


R5_effl0_13b: 10 useful tiles dropped
  pos  u_true  R5_effl0_13b_soft  surface  snow_share
   40   0.418              0.100     bare       0.000
  651   0.458              0.026     crop       0.000
 1719   0.465              0.113 snow/ice       0.967
 3271   0.437              0.043    built       0.000
 4544   0.330              0.125    grass       0.000
 4823   0.499              0.119     bare       0.000
 5048   0.347              0.047     tree       0.000
14157   0.410              0.066    water       0.851
39813   0.442              0.125     tree       0.550
48974   0.404              0.020     crop       0.000

R4_mnv3s_4b: 1 useful tiles dropped
  pos  u_true  R4_mnv3s_4b_hard surface  snow_share
39813   0.442             0.027    tree        0.55
```

> **Result:**
>
> - **None of R5’s 10 lost tiles is borderline in the 0.30–0.32 sense, but none is very clear either.** All are 33–50% clear, so they are moderately useful. R5 scored them 0.02–0.125, i.e. it saw them as almost fully cloudy.
> - **This is a systematic cloud bias on partly cloudy tiles,** not one odd tile as on val. Several are far below t (651: 0.026; 48974: 0.020), so a slightly lower t would not have saved them all.
> - **Three are snowy:** 1719 (snow/ice, 97% snowy), 14157 (water, 85%) and 39813 (tree, 55%).
> - **R4 lost only pos 39813, and R5 lost it too:** the one tile both models fail on. It is 44% clear and 55% snowy.

**Read it like this:** are the lost tiles borderline (u\_true just above 0.3) or clearly useful? Losing a tile that is 31% clear is a much smaller failure than losing one that is 74% clear, like val pos 217; say which it was. Is the same tile lost by both candidates? On val, snow was not the cause, so don’t assume it is here; check the snow column instead.

**4d. Confident misses.** On val, the dangerous tiles were mostly clear but predicted almost fully cloudy. Count them on test, whether or not they were dropped:

```python
# A confident miss: at least half of the tile is truly clear (u_true >= 0.5),
# but the model says less than 10% is clear (score < 0.1).
# These tiles are what pinned the thresholds on val (pos 217: 0.74 true, ~0.04 predicted).
for run in CAND:
    col = f"{run}_{FROZEN['methods'][run]['score']}"
    miss = test[(test["u_true"] >= 0.5) & (test[col] < 0.1)]
    print(f"{run}: {len(miss)} confident misses")
    print(miss[["pos", "u_true", col, "surface", "snow_share"]].round(3).to_string(index=False))
```

> **What this code does:** finds tiles where the model is badly and confidently wrong in the costly direction (calling a clear tile cloudy). A tile can be a confident miss without being dropped if its score is still above t. If both models share the same misses, the cause is in the tile (haze, an unusual surface, or a wrong label), not the architecture.
>
> ```
> 
> R5_effl0_13b: 0 confident misses
> Empty DataFrame
> Columns: [pos, u_true, R5_effl0_13b_soft, surface, snow_share]
> Index: []
> R4_mnv3s_4b: 0 confident misses
> Empty DataFrame
> Columns: [pos, u_true, R4_mnv3s_4b_hard, surface, snow_share]
> Index: []
> ```

> **Result: no confident misses on test,** for either model. No tile that is at least half clear was scored below 10% clear. Test has no tile like val’s pos 217. The failures here are the medium-clear tiles from 4c: less extreme individually, but many more of them for R5.

**4e. Look at the tiles.** Plot the three val tiles that set the thresholds on Day 6 (217, 1086, 176) and every test tile from 4c and 4d. The function only needs the cached image and label, so it works for both splits.

```python
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap

# Label colours: 0 clear (green), 1 thick (white), 2 thin (light blue), 3 shadow (dark grey), 255 no data (black)
LBL_CMAP = ListedColormap(["#3a9a3a", "#ffffff", "#a8d0ff", "#444444", "#000000"])

def show_tile(pos, split, note=""):
    ds = data.CloudDataset(ROOT, split)
    i = [ds.pos(k) for k in range(len(ds))].index(pos)        # where this pos sits in the split
    x = np.load(ds.imgs[i]).astype(np.float32)                # (13, 512, 512)
    if x.max() > 2:                                            # raw digital numbers -> reflectance
        x = x * 1e-4
    y = np.load(ds.imgs[i].replace("_img", "_lbl"))
    rgb = np.clip(x[[3, 2, 1]].transpose(1, 2, 0) * 3.5, 0, 1)  # B04, B03, B02, brightened for viewing
    swir = np.clip(x[[11, 8, 3]].transpose(1, 2, 0) * 2.5, 0, 1) # B11, B8A, B04: snow looks blue, cloud white
    lbl = np.where(y == 255, 4, y)                             # move no-data to the last colour
    valid = y <= 3
    u = ((y == 0) & valid).sum() / max(valid.sum(), 1)
    fig, ax = plt.subplots(1, 3, figsize=(12, 4))
    ax[0].imshow(rgb); ax[0].set_title("True colour")
    ax[1].imshow(swir); ax[1].set_title("SWIR false colour")
    ax[2].imshow(lbl, cmap=LBL_CMAP, vmin=0, vmax=4, interpolation="nearest"); ax[2].set_title("Label")
    for a in ax: a.axis("off")
    fig.suptitle(f"{split} pos {pos} | true clear share {u:.2f} | {note}")
    plt.show()

# Day 6 val tiles that pinned the thresholds (predicted shares from the Day 6 risky-tile table)
show_tile(217, "val", "R5 ~0.04, R4 0.050")
show_tile(1086, "val", "R5 0.054")
show_tile(176, "val", "R4 0.013")

# Test tiles: every dropped useful tile and every confident miss
for run in CAND:
    col = f"{run}_{FROZEN['methods'][run]['score']}"
    t = FROZEN["methods"][run]["t"]
    bad = test[(test["u_true"] >= TAU) & ((test[col] < t) | ((test["u_true"] >= 0.5) & (test[col] < 0.1)))]
    for _, r in bad.iterrows():
        show_tile(int(r["pos"]), "test", f"{run} predicted {r[col]:.3f} (t {t})")
```

> **What this code does:** shows each tile three ways. True colour is what a person sees. SWIR false colour separates snow (blue-cyan) from cloud (white) and shows thin haze that true colour hides. The label shows what the annotator marked. If the image looks hazy where the label says clear, the model may be right and the label wrong.

![Val tiles 217 and 1086](../../results/day07_tiles_val.png)

![Test tile 39813](../../results/day07_tile_test_39813.png)

> **Result:**
>
> - **val 217:** red-brown desert and rock. The label marks it 74% clear with patches of thin cloud, but the true-colour image has a faint bluish haze over much of the tile. The models call the whole tile cloudy. Most likely **haze over bright arid ground**: the label isn’t clearly wrong, but the scene is genuinely ambiguous.
> - **val 1086:** almost uniformly white in both views, with hardly any ground texture. Yet the label says 47% clear. This looks like a **likely label error:** the model’s “almost fully cloudy” (0.054) matches what the image shows. It could also be a salt flat, but the SWIR view doesn’t show the texture a bright surface usually has.
> - **val 176:** not in the pasted plots; run `show_tile(176, "val", "R4 0.013")` and add it.
> - **test 39813:** mountains with snow on the ridges and real clouds over the lower half. In the SWIR view, snow shows up cyan and cloud white, and the cyan areas fall mostly inside what the label calls clear. The models called that snow cloud. This is a **bright surface (snow)** failure, and it is the one tile R4 lost.
> - **R5’s other 9 lost tiles** aren’t pasted yet. The last loop in the cell plots them too; scroll its output and add them to the table below.

**4f. Name each failure.** One row per tile. Use one of: *borderline* (u\_true near 0.3), *haze/thin cloud* (the image is hazy; the label could go either way), *label error* (clearly cloudy or clearly clear but labelled the other way), *bright surface* (sand, salt, ice or buildings mistaken for cloud), *other*.

| Split | pos | True clear share | Predicted (model) | Failure type | Note |
| --- | --- | --- | --- | --- | --- |
| val | 217 | 0.74 | \~0.04 (R5, R4) | haze/thin cloud | Bright arid ground under faint haze; label marks thin-cloud patches. Ambiguous, not clearly wrong |
| val | 1086 | 0.47 | 0.054 (R5) | likely label error | Image almost uniformly white, little ground texture, yet labelled 47% clear; the model’s 0.054 fits the image |
| val | 176 | 0.35 | 0.013 (R4) |  | Not plotted yet |
| test | 39813 | 0.44 | 0.027 (R4), 0.125 (R5) | bright surface (snow) | Snowy mountains plus real cloud; snow (cyan in SWIR) called cloud. Only tile both models lose |
| test | R5’s other 9 | 0.33–0.50 | 0.020–0.125 (R5) |  | Plot them and give each its own row |

If a tile is a label error, **don’t remove it and don’t rerun anything**. Report it: “of N lost tiles, K appear to be label errors”. That sentence tells a reader the true recall may be higher than measured, without changing the locked number.

**4g. Why did R5 fail? (diagnostic only, not a new result).** Day 6 picked R5’s soft score because it saved 0.05 more on val. This cell checks whether that choice, or the model itself, caused the 10 losses. It uses R5’s hard threshold, which Day 6 also chose on val (t = 0.050), so no test information goes into it. **The locked R5 result stays soft, t = 0.13, 93.2%;** whatever this prints goes in the findings as an explanation, never as a replacement.

```python
# R5 hard at its val-chosen threshold (Day 6 summary table: t = 0.050, val saved 0.140).
# It's typed by hand because day06_thresholds.json stored only the winning score.
R5_HARD_T = 0.050
r = apply_t(u_true, test["R5_effl0_13b_hard"].to_numpy(dtype=float), R5_HARD_T)
print(f"R5 hard @ {R5_HARD_T}: recall {r['recall']:.3f} "
      f"({r['useful_dropped']}/{r['n_useful']} lost), saved {r['saved']:.3f}")

# Side by side: on R5's 10 lost tiles, how did the soft and the hard score rate them?
# soft = mean probability of 'clear'; hard = share of pixels whose top class is 'clear'.
lost = test[(test["u_true"] >= TAU) & (test["R5_effl0_13b_soft"] < 0.13)]
print(lost[["pos", "u_true", "R5_effl0_13b_soft", "R5_effl0_13b_hard"]].round(3).to_string(index=False))
```

> **What this code does:** applies the other val-chosen R5 rule to test and prints both scores for the 10 lost tiles.
>
> **How to read it:**
>
> - **Hard loses far fewer tiles:** the soft choice was the problem. It fit val by chance; one more selection step means one more chance to overfit.
> - **Hard loses about as many:** the model’s cloud bias on partly cloudy tiles is the problem, and the score type doesn’t matter.
>
> Either way, write one line in the findings. Any fix (recalibration, retraining) is a new version with a new test set, not an edit to Day 7.

```

R5 hard @ 0.05: recall 0.966 (5/146 lost), saved 0.165
  pos  u_true  R5_effl0_13b_soft  R5_effl0_13b_hard
   40   0.418              0.100              0.074
  651   0.458              0.026              0.012
 1719   0.465              0.113              0.121
 3271   0.437              0.043              0.013
 4544   0.330              0.125              0.110
 4823   0.499              0.119              0.095
 5048   0.347              0.047              0.016
14157   0.410              0.066              0.023
39813   0.442              0.125              0.103
48974   0.404              0.020              0.012
```

> **Result: both the soft choice and the model are to blame, and the model is the bigger part.**
>
> - **Hard at t = 0.05 loses 5 tiles instead of 10** (96.6%), and saves 16.5% instead of 23.0%. So choosing soft on val doubled the losses on test.
> - **But hard still misses badly.** 5 lost is outside the 0–3 Day 6 expected, and 96.6% is far below 99%. The losses don’t come from the score type alone.
> - **The hard score is not kinder to these tiles.** It rates 9 of the 10 *lower* than soft does (e.g. 3271: 0.043 soft vs. 0.013 hard). Hard loses fewer only because its threshold is lower (0.05 vs. 0.13).
> - **Five tiles are hopeless for R5 under either rule:** 651, 3271, 5048, 14157 and 48974. They are 35–46% clear, yet R5 rates them 1–2% clear on hard pixels. That is R5’s cloud bias on partly cloudy scenes.
> - **Why val didn’t show it:** on val, soft beat hard by 0.05 saving at the same recall. On 200 tiles that gain was partly luck, and on new places it turned into extra losses. Picking the better of two options on a small set rewards whichever got lucky (the “winner’s curse”).
>
> **Lesson for the write-up:** keep the simpler option unless the gain is large and stable. A rule like “use soft only if it saves 0.01 more” was too small a bar on 141 useful tiles. The locked R5 result stays soft, 93.2%.

## Step 5 — Savings under other cloud mixes (30 min)

The test set has 50 tiles in each clear-share bin (0–25%, 25–50%, 50–75%, 75–100% clear). Reweighting the same 200 tiles shows how recall and saving would change under other mixes. The thresholds stay frozen; only the weights change.

**Scenarios** (each is an assumption; label it so in the write-up):

| Scenario | 0–25% clear | 25–50% | 50–75% | 75–100% |
| --- | --- | --- | --- | --- |
| Test as sampled | 25% | 25% | 25% | 25% |
| CloudSEN12 high-quality mix | 28.6% | 18.1% | 17.5% | 35.8% |
| Cloudy orbit (illustrative) | 50% | 20% | 15% | 15% |
| Clear orbit (illustrative) | 15% | 15% | 20% | 50% |

The CloudSEN12 mix is still a curated dataset, not the real world; the authors deliberately collected patches across cloud levels. The two illustrative mixes bracket a cloudier and a clearer mission.

```python
meta = tacoreader.load("tacofoundation:cloudsen12-l1c")
BINS = [-1, 25, 50, 75, 101]
hq = meta[(meta["label_type"] == "high") & (meta["real_proj_shape"] == 509)]
hq_mix = pd.cut(hq["clear_percentage"], BINS, labels=False).value_counts(normalize=True).sort_index()

test["bin"] = pd.cut(meta["clear_percentage"].to_numpy()[test["pos"].to_numpy()], BINS, labels=False)
test_mix = test["bin"].value_counts(normalize=True).sort_index()

SCEN = {"test as sampled": test_mix.to_dict(),
        "CloudSEN12 HQ mix": hq_mix.to_dict(),
        "cloudy orbit": {0: 0.50, 1: 0.20, 2: 0.15, 3: 0.15},
        "clear orbit": {0: 0.15, 1: 0.15, 2: 0.20, 3: 0.50}}
print("CloudSEN12 HQ mix by bin:", hq_mix.round(3).to_dict())

rows = []
for name, target in SCEN.items():
    w = test["bin"].map(lambda b: target[b] / test_mix[b]).to_numpy()
    for m, v in FROZEN["methods"].items():
        r = apply_t(u_true, test[f"{m}_{v['score']}"].to_numpy(dtype=float), v["t"], w=w)
        rows.append({"scenario": name, "method": m, "recall": r["recall"], "saved": r["saved"]})
scen = pd.DataFrame(rows)
scen.to_csv("results/day07_scenarios.csv", index=False)
scen.pivot(index="method", columns="scenario", values="saved").round(3)
```

Also look at `scen.pivot(index="method", columns="scenario", values="recall")`.

```
CloudSEN12 HQ mix by bin: {0.0: 0.286, 1.0: 0.181, 2.0: 0.175, 3.0: 0.358}

```

| **scenario** | **CloudSEN12 HQ mix** | **clear orbit** | **cloudy orbit** | **test as sampled** |
| --: | --: | --: | --: | --: |
| **method** |  |  |  |  |
| **R4\_mnv3s\_4b** | 0.152 | 0.081 | 0.264 | 0.135 |
| **R5\_effl0\_13b** | 0.242 | 0.138 | 0.400 | 0.230 |
| **cloudscore\_cs\_v1** | 0.225 | 0.128 | 0.376 | 0.210 |
| **unetmobv2\_v2** | 0.213 | 0.114 | 0.368 | 0.190 |

> **Result:** the CloudSEN12 high-quality mix is 28.6% / 18.1% / 17.5% / 35.8% across the four clear-share bins (from mostly cloudy to mostly clear). It has more fully cloudy and more fully clear tiles than the balanced test set, and fewer in the middle.
>
> | Method | Clear orbit | CloudSEN12 mix | Test as sampled | Cloudy orbit |
> | --- | --- | --- | --- | --- |
> | R4 | 0.081 | 0.152 | 0.135 | 0.264 |
> | R5 | 0.138 | 0.242 | 0.230 | 0.400 |
> | CloudScore+ | 0.128 | 0.225 | 0.210 | 0.376 |
> | UNetMobV2 | 0.114 | 0.213 | 0.190 | 0.368 |
>
> - **Cloud cover changes the saving about 3×.** R4 saves 8% of tiles in a clear orbit and 26% in a cloudy one.
> - **The order of methods stays the same in every mix.** R5’s higher savings come at 93% recall, so they can’t be compared with R4’s directly.
> - **Run the recall pivot too** (the line above) and paste it. R5’s lost tiles all sit in the 25–50% bin, so its recall should look worse in mixes that weight that bin more (“test as sampled” and the cloudy orbit) and better in the CloudSEN12 mix.

**Read it like this:** in a cloudy orbit the filter saves much more, because more tiles are droppable. Recall may shift too, depending on which bins the lost tiles sit in. Quote the range (“saves X–Y% of downlink depending on cloud cover”), never one number without its mix.

## Step 6 — Lock the Phase 4 numbers and write the findings (30 min)

**6a. Lock.** One JSON with everything a reader needs to trace the numbers: the thresholds, the test results, the scenarios, and the code version that produced them.

```python
import subprocess, datetime
commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
locked = {
    "created": datetime.date.today().isoformat(), "git_commit": commit,
    "tau": TAU, "target_recall": TARGET, "tile_px": 512, "n_test_tiles": int(len(test)),
    "n_useful_test_tiles": int((u_true >= TAU).sum()),
    "thresholds_from": "results/day06_thresholds.json (chosen on val)",
    "results": phase4.to_dict(orient="records"),
    "scenarios": scen.to_dict(orient="records"),
}
json.dump(locked, open("results/day07_phase4.json", "w"), indent=1, default=float)
print("locked at commit", commit)
```

Download `results/day07_*` and commit them from your laptop. From now on these numbers are not edited; improvements get a new name and a new test.

**6b. Findings** (5–7 sentences, numbers only from the table):

1. Each candidate’s test recall (with the 95% interval and useful tiles dropped) and test saving at its frozen threshold.
2. The val → test gap, and whether each result landed inside the val interval you wrote down before Step 3.
3. The comparison with CloudScore+ and UNetMobV2 at their own frozen thresholds.
4. Megabytes sent: R4 vs. R5 vs. no filter. Say plainly whether the band choice still saves more than the filter.
5. Where the lost tiles were: borderline or clearly useful, shared by both models or not, and their failure types from 4f (including possible label errors).
6. The saving range across cloud-mix scenarios, plus the Day 6 val range across usefulness cut-offs (0–5% at τ = 0.1 to 16–30% at τ = 0.5), labelled as val.

**Findings (draft, from today’s numbers):**

On 200 unseen test tiles (146 useful at τ = 0.3), the thresholds frozen on val gave mixed results. MobileNetV3-S with 4 bands (R4, hard, t = 0.045) kept 145 of 146 useful tiles (99.3%, 95% CI \[0.977, 1.000\]), exactly as on val, and dropped 13.5% of tiles. It was the only method, baselines included, to meet the 99% target on test. EfficientNet-Lite0 with the soft score (R5, t = 0.13) lost 10 useful tiles (93.2%, CI \[0.887, 0.972\]), well outside the 0–3 losses its val interval predicted, while dropping 23.0%. The references also fell short: UNetMobV2 98.6% (2 lost), CloudScore+ 95.2% (7 lost). R4 sent 363 MB against 1,050 MB for R5 and 1,363 MB unfiltered, so the 4-band design saved more downlink than any filter. R5’s lost tiles were all moderately clear (33–50%) and spread over seven surface types; three were snowy, including pos 39813, the only tile R4 lost, where snow was mistaken for cloud. Depending on cloud cover, R4 would save 8% (clear orbit) to 26% (cloudy orbit) of tiles. A diagnostic with R5’s hard rule (also chosen on val, t = 0.05) lost 5 tiles instead of 10 (96.6%). So choosing the soft score on val doubled R5’s losses, but the model’s cloud bias on partly cloudy tiles still left it well short of 99%.

**6c. One line for the resume** (fill in from the table). Lead with whichever candidate tells the clearer story; after Day 6 that is probably R4, because of the megabytes:

“Built an on-board Sentinel-2 tile filter with a \[size\] MB, 4-band model that keeps \[recall\]% of useful tiles on unseen locations and sends \[MB sent\] MB instead of the \[13-band MB\] MB a 13-band sensor would send unfiltered.”

Or, for R5: “… a \[size\] MB model that matches a published cloud-mask reference, cutting downlink by \[saved\]% at \[recall\]% useful-tile recall.” Days 8–10 add the INT8 size and the speed on the device.

**Filled in (R4):** “Built an on-board Sentinel-2 tile filter with a 14.5 MB, 4-band model (MobileNetV3-S U-Net) that kept 99.3% of useful tiles on unseen test locations and sent 363 MB instead of the 1,363 MB a 13-band sensor would send unfiltered (−73%).”

Only about 4 points of that 73% come from the filter itself (419 → 363 MB); the other 69 come from using 4 bands. If someone asks, say so: it’s a design result, not just a model result. Replace 14.5 MB (FP32) with the INT8 size after Day 9.

## End-of-day checks

- [ ] Thresholds read from `day06_thresholds.json`, not typed by hand
- [ ] Test tile scores for both candidates and both baselines (few or no missing)
- [ ] Phase 4 table with test recall, 95% interval, tiles dropped, saving and MB
- [ ] Test curves plotted with the frozen points
- [ ] Lost useful tiles listed, plotted and explained by surface and snow
- [ ] Scenario table for the four cloud mixes
- [ ] `day07_phase4.json` written with the git commit; results committed
- [ ] **No threshold changed after seeing test**

## Lab log

| Field | Entry |
| --- | --- |
| Hours worked |  |
| Guesses written before Step 3? |  |
| Useful test tiles (of 200); ideal saving | 146 of 200; ideal saving 0.270 |
| R5: test recall \[95% CI\], dropped, saved, MB sent | 0.932 \[0.887, 0.972\]; 10/146 lost; saved 0.230; 1,050 of 1,363 MB |
| R4: test recall \[95% CI\], dropped, saved, MB sent | 0.993 \[0.977, 1.000\]; 1/146 lost; saved 0.135; 363 of 419 MB |
| CloudScore+ / UNetMobV2: test recall, saved | CloudScore+ 0.952 (7 lost), saved 0.210; UNetMobV2 0.986 (2 lost), saved 0.190 |
| Val → test gap (recall, saved); inside the val interval? | R4: recall 0.000, saved +0.030 (inside). R5: recall −0.061, saved +0.040 (outside: 10 lost vs. 0–3 expected). UNetMobV2: −0.007 / 0.000 (inside). CloudScore+: −0.048 / +0.085 |
| Confident misses on test (R5, R4); shared? | 0 and 0; test losses were medium-clear tiles (33–50%), not val-217-type outliers |
| Val 217 / 1086 / 176: failure types | 217 haze over bright arid ground (ambiguous); 1086 likely label error; 176 not plotted yet |
| Lost test tiles: failure types, borderline?, snow? | R5: 10 tiles, 33–50% clear, scored 0.02–0.125, spread over 7 surfaces; 3 snowy (1719, 14157, 39813). R4: only 39813 (snowy mountains, snow called cloud), also lost by R5 |
| Saving range across scenarios (R5, R4) | R4 0.081–0.264 (0.152 at CloudSEN12 mix); R5 0.138–0.400 (0.242), but at 93% recall |
| Resume line | R4: 14.5 MB 4-band model, 99.3% useful tiles kept on unseen locations, 363 MB vs. 1,363 MB unfiltered 13-band |
| Problems and fixes |  |
| First task tomorrow | Run 4g and the recall pivot; plot val 176 and R5’s other 9 lost tiles; lock and commit day07\_\*; then Day 8 with R4 as the lead candidate |

## Self-test

- 1\. A candidate scores 98.6% recall on test. Can you lower its threshold a little and report 99%?

  No. That would choose t using test, so the 99% would no longer be an honest estimate for new data. Report 98.6% with its interval and explain the gap; any new threshold needs fresh data to be tested on.
- 2\. Why is a small drop from val to test recall expected?

  The threshold was chosen to sit right at 99% on val. New tiles vary, so some fall just on the wrong side of a cut placed at the edge of another set.
- 3\. Why report "2 of 9 snowy useful tiles dropped" instead of "78% recall on snow"?

  With 9 tiles, one tile moves the percentage by 11 points. The count shows how little data stands behind the number.
- 4\. How does reweighting estimate savings for a cloudier orbit without new images?

  It gives each test tile a weight equal to the target share of its cloud-cover bin divided by its share in the test set, then averages with those weights. The estimate is only as good as the assumed mix and the tiles available in each bin.
- 5\. Why store the git commit in the locked results file?

  So anyone, including you later, can check out exactly the code that produced the numbers and reproduce them.

**Tomorrow (Day 8):** export both candidates to ONNX, check that ONNX outputs match PyTorch, and convert to FP16.
