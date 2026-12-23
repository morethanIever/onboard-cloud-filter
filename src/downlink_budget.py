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