# Controlled Tesla T4 Speed Benchmark (Pending Kaggle Execution)

The local laptop has no NVIDIA CUDA GPU (Intel Core i7-10610U, CPU-only), so controlled Tesla T4 GPU benchmark numbers **have not been generated yet**.

Run the reproducible benchmark script on Kaggle with a **Tesla T4** GPU enabled:

```bash
python scripts/benchmark_t4_fair.py \
  --baseline weights/yolov8n.pt \
  --finetuned weights/best.pt \
  --images-dir /kaggle/input/<visdrone-dataset-dir>/test-dev/images \
  --output-dir results/speed_benchmark_t4 \
  --num-images 200 \
  --imgsz 640 \
  --warmup 20 \
  --runs 3 \
  --device 0
```

Expected generated outputs:
- `benchmark_runs.csv`
- `benchmark_summary.json`
- `environment.json`
- `benchmark_comparison.png`

**Important:** This is a speed-only benchmark comparing identical hardware (`Tesla T4`), image subset, `imgsz=640`, `batch=1`, CUDA synchronization, and warmup procedure. Do not compare semantic detection accuracy without the Common-6 or 10-class evaluation protocol.
