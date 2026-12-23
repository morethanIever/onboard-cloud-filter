# On-board cloud filter for Earth-observation satellites

A small segmentation model that runs on the satellite and decides, tile by tile, which Sentinel-2
images are worth downlinking. Cloudy tiles stay on board; useful ones go down first.

- **Loses 1 of 146 useful test tiles** (recall 0.993), better than CloudScore+ (0.952) and the
  CloudSEN12 UNetMobV2 baseline (0.986), with thresholds frozen on validation data.
- **14.6 ms per 512 × 512 tile on a Jetson Orin Nano** (TensorRT FP16, 63 mJ/tile), well inside the
  39 ms real-time budget of a 10 m imager.
- **On a 200 MB downlink pass it delivers 89 useful tiles vs. 65 without filtering**, and all 125
  useful tiles with ~375 MB instead of ~525 MB (three real Sentinel-2 scenes).

![Seoul scene: green = kept, red = dropped](results/demo/home_quicklook.png)

## How it works

1. The imager produces 512 × 512-pixel tiles (5.1 km at 10 m) row by row.
2. A U-Net with a MobileNetV3-Small encoder (4 bands: B2, B3, B4, B8) predicts clear / thick cloud /
   thin cloud / shadow per pixel.
3. The tile's clear-pixel share is compared with a threshold (t = 0.045) chosen on validation data
   so that almost no useful tile (≥ 30% clear) is dropped.
4. Kept tiles are queued for downlink with 4 bands; dropped tiles stay on board.

## Results

| | R4 (ours, 4 bands) | R5 (ours, 13 bands) | UNetMobV2 | CloudScore+ |
| --- | --- | --- | --- | --- |
| Useful-tile recall (test) | **0.993** | 0.932 | 0.986 | 0.952 |
| Tiles dropped (test) | 13.5% | 23.0% | <fill> | <fill> |

![Useful-tile recall](results/charts/test_recall.png)
![Jetson latency](results/charts/edge_latency.png)
![Downlink budget sweep](results/demo/downlink_budget_sweep.png)

*Budget sweep: pass order Caspian → Alps → Seoul; “useful” = CloudScore+ ≥ 30% clear.*

## Reproduce

```bash
pip install -r requirements.txt
python src/run_scene.py --scene scenes/caspian.tif ...        # Day 11
python src/demo_scene.py --scene scenes/caspian.tif --log ...  # Day 12
python src/downlink_budget.py --budget 200
python src/make_charts.py
```

Training and export ran on Kaggle (notebooks in `<folder>`); edge benchmarks on a Jetson Orin Nano
(JetPack 6, ONNX Runtime 1.24 GPU build). Day-by-day lab notes: `lab-notes/`.

## Limitations

- Bench demo on a Jetson, not flight hardware: no radiation, thermal-vacuum or power-cycling tests.
- “Useful” on real scenes is judged against CloudScore+, a reference rather than ground truth.
- Three scenes, one date each. Hazy tiles are where the filter and CloudScore+ disagree most.
- R4 did not survive INT8 post-training quantization (FP32/FP16 only); quantization-aware training
  was out of scope.

## Data and credits

CloudSEN12+ (training and test labels), Sentinel-2 L1C via Google Earth Engine (Copernicus data),
CloudScore+ (reference), segmentation_models_pytorch, ONNX Runtime, TensorRT.