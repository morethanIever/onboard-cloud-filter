import json, numpy as np, pandas as pd

bench = pd.DataFrame([json.loads(l) for l in open("results/edge_bench.jsonl")])
cols = ["device", "model", "threads", "file_MB", "model_median_ms", "model_p95_ms",
        "full_median_ms", "peak_mem_MB", "same_decisions"]
print(bench[cols].to_string(index=False))

# ---- Orbit budget. ILLUSTRATIVE assumptions: replace with the mission's numbers. ----
GSD_M, TILE_PX = 10, 512          # ground sample distance (m) and tile size (pixels): Sentinel-2 10 m bands
SWATH_KM = 100                    # width of the imaged strip
GROUND_SPEED_KMS = 6.8            # how fast the ground track moves in low Earth orbit
IMAGING_MIN = 10                  # minutes of imaging per orbit
ORBIT_MIN = 95                    # one orbit

tile_km = GSD_M * TILE_PX / 1000                                  # 5.12 km per tile side
tiles = (SWATH_KM / tile_km) * (GROUND_SPEED_KMS * IMAGING_MIN * 60 / tile_km)
realtime_ms = IMAGING_MIN * 60_000 / tiles        # budget if each tile is filtered as it is imaged
orbit_ms = ORBIT_MIN * 60_000 / tiles             # budget if tiles are stored and filtered over the orbit
print(f"{tiles:,.0f} tiles per orbit | real-time budget {realtime_ms:.0f} ms/tile | "
      f"whole-orbit budget {orbit_ms:.0f} ms/tile")

bench["cores_for_realtime"] = np.ceil(bench.full_median_ms / realtime_ms).astype(int)
bench["fits_in_orbit"] = bench.full_median_ms <= orbit_ms
bench["orbit_share_used"] = (bench.full_median_ms * tiles / (ORBIT_MIN * 60_000)).round(2)
bench.to_csv("results/day10_orbit_budget.csv", index=False)
print(bench[["device", "model", "provider", "threads", "full_median_ms", "cores_for_realtime",
               "fits_in_orbit", "orbit_share_used"]].to_string(index=False))