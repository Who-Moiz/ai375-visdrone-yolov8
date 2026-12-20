AI 375 - Computer Vision Assignment 2
Small Object Detection Using YOLOv8: Baseline vs Fine-Tuned Model (VisDrone2019-DET)
GitHub Repository: https://github.com/Who-Moiz/ai375-visdrone-yolov8
Demo Folder (Drive): https://drive.google.com/drive/folders/1plPAhGjhY5F2dAZx9Cty4fXOq4KWa0oA?usp=sharing
====================================================================================

1. OBJECTIVE
Compare pretrained COCO YOLOv8n (weights/yolov8n.pt) against a VisDrone2019-DET fine-tuned
YOLOv8n model (weights/best.pt) on identical test-dev images (1,610 images).

2. DATASET & PREPROCESSING
- Dataset: VisDrone2019-DET (10 classes: 0 pedestrian, 1 people, 2 bicycle, 3 car,
  4 van, 5 truck, 6 tricycle, 7 awning-tricycle, 8 bus, 9 motor)
- Splits:
  * Training:   6,471 images (343,204 valid YOLO boxes)
  * Validation:   548 images ( 38,759 valid YOLO boxes)
  * Test-dev:   1,610 images ( 75,102 valid YOLO boxes) [NEVER used in training]
- Conversion: scripts/convert_visdrone.py converts raw annotations to normalized YOLO
  format in separate labels/ folders while keeping original annotations/ untouched.
- Ignore Regions: category==0 and score==0 are treated as ignore regions. Predictions
  with >= 50% area covered by an ignore region are excluded before TP/FP matching
  (baseline: 5,792 ignored; fine-tuned: 18,938 ignored out of 2,445 ignore regions).
- Common-6 Mapping:
  * 0 Person     <- VisDrone pedestrian(1)+people(2) | COCO person
  * 1 Bicycle    <- VisDrone bicycle(3)              | COCO bicycle
  * 2 Car        <- VisDrone car(4)                  | COCO car
  * 3 Truck      <- VisDrone truck(6)                | COCO truck
  * 4 Bus        <- VisDrone bus(9)                  | COCO bus
  * 5 Motorcycle <- VisDrone motor(10)               | COCO motorcycle
  Excluded from Common-6 GT: van, tricycle, awning-tricycle.

3. TRAINING CONFIGURATION (KAGGLE TESLA T4)
- Model: YOLOv8n
- Epochs: 60
- Batch size: 8
- Image size: 640
- Optimizer: AdamW
- Learning rate (lr0): 0.001
- Patience: 15
- Random seed: 42
- Software: Python 3.13.16 | PyTorch 2.11.0+cu130 | Ultralytics 8.4.249 | CUDA enabled

4. LOCAL LAPTOP ENVIRONMENT
- Windows 11 Pro (64-bit) | Intel Core i7-10610U | 16 GB RAM | Intel UHD Graphics (CPU-only)
- Python 3.10.11 | PyTorch 2.11.0+cpu | Ultralytics 8.4.46 | OpenCV 5.1.0

5. ACTUAL RESULTS (test-dev, 1,610 images)
Common-6 Baseline vs Fine-Tuned:
  Precision (conf=0.25):  0.6571  ->  0.6365
  Recall (conf=0.25):     0.0693  ->  0.3871
  mAP50:                  0.0531  ->  0.3100
  mAP50-95:               0.0277  ->  0.1759

Per-Class Common-6 mAP50:
  Person:     0.0746  ->  0.2035
  Bicycle:    0.0009  ->  0.0370
  Car:        0.1787  ->  0.6489
  Truck:      0.0406  ->  0.2995
  Bus:        0.0172  ->  0.4554
  Motorcycle: 0.0067  ->  0.2155

Fine-Tuned Full 10-Class Evaluation (test-dev, 1,610 images / 75,102 instances):
  Precision:         0.39066
  Recall:            0.29340
  Ultralytics mAP50: 0.26587  (separate faster-coco-eval AP50: 0.264)
  mAP50-95:          0.14729
  (Recorded in results/finetuned_evaluation/test_dev_10class/metrics_summary.json)

Controlled Fair Speed Benchmark (Kaggle Tesla T4, PyTorch 2.11.0+cu130, Ultralytics 8.4.249, FP32, 200 images, imgsz=640, batch=1, 20 warmup, 3 reps):
  - Baseline (yolov8n.pt):   mean=48.0579 ms | median=40.4813 ms | FPS=20.81 | runs=[105.7883, 19.2590, 19.1264] ms
  - Fine-tuned (best.pt):    mean=18.3110 ms | median=17.7941 ms | FPS=54.61 | runs=[18.1375, 18.3446, 18.4509] ms
  - Note: Baseline Run 1 (105.79 ms) was an outlier and is retained honestly in both mean and median.
  - Observed 2.62x FPS difference and ~61.9% lower mean latency are driven primarily by the Run 1 outlier; Runs 2-3 are similar. Fine-tuning does NOT inherently make YOLOv8n faster.
  - Files: results/speed_benchmark_t4/t4_benchmark_results.{json,csv}, t4_benchmark_comparison.png

Historical Evaluation Timings (NOT directly comparable across hardware):
  - Baseline (Laptop CPU):       70.83 +/- 12.26 ms (14.12 FPS end-to-end)
  - Fine-tuned Common-6 (T4):    13.14 +/- 8.56 ms  (76.08 FPS end-to-end)
  - Fine-tuned 10-class (T4):    preprocess 0.53 ms | inference 4.20 ms | postprocess 1.49 ms

6. HOW TO RUN
Install dependencies:
  python -m venv .venv
  .\.venv\Scripts\Activate.ps1
  pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
  pip install -r requirements.txt

Run live external USB camera demo (camera index 1, good daylight lighting; never overwrites earlier takes):
  py -3.10 scripts\webcam_demo.py
  (Press 'r' to record 18s to demo/VisDrone_Live_Demo_TakeN.mp4, 'q' to quit.)

Supplementary offline test-image demo (NOT a live webcam recording):
  demo/VisDrone_20s_Demo.mp4 (1280x720, 15 FPS, 300 frames, 20.00 s)

Generate training vs validation loss curves from training_results.csv:
  py -3.10 scripts\plot_train_val_loss.py

Controlled Tesla T4 speed benchmark (run on Kaggle GPU):
  python scripts/benchmark_t4_fair.py --images-dir /kaggle/input/<visdrone>/test-dev/images --device 0

Run Common-6 evaluator:
  python scripts/evaluate_common6.py --model-type visdrone --weights weights/best.pt --output-dir results/finetuned_evaluation/test_dev_common6

Regenerate training curves from CSV:
  python scripts/plot_training_curves.py

7. LIMITATIONS & NOTES
- Aerial-to-webcam domain shift: ground-level webcam footage may yield weak detections.
- Common-6 excludes van, tricycle, and awning-tricycle from GT.
- Hardware differs between baseline CPU speed and fine-tuned Tesla T4 speed.
- Evaluator uses Ultralytics ap_per_class (101-point interpolation) with explicit >=50% ignore-region IoA filtering.
- results/training/training_args_reconstructed.yaml is reconstructed from the saved 60-epoch training log (not the original Kaggle args.yaml).
- notebooks/YOLOv8_VisDrone_Complete_Kaggle_Notebook.ipynb is source/reference code (0 retained cell outputs); retained experimental evidence lives in results/, comparisons/, and reports/.
- demo/VisDrone_20s_Demo.mp4 is a supplementary test-image inference demo. Genuine live webcam demo (demo/VisDrone_Live_Demo.mp4) is PENDING.
