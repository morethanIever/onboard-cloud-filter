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