# YOLOv8 + MobileNetV4-Small + SimAM + WIoU v1 for Fatigue  Driving Detection
<p align="center"><b>Xiaohan Wen</b><br/>
University of Leeds · MSc Advanced Computer Science<br/>
Aug 2025</p>


Real-time, in-vehicle fatigue driving detection (four facial states: eye-open, eye-closed, mouth-open, mouth-closed) built on a modified Ultralytics YOLOv8.

This repository vendors a fork of `ultralytics/` with changes to the backbone, attention, and loss function. 

> License: The project is distributed under AGPL-3.0, derived from Ultralytics YOLOv8 (AGPL-3.0). See [License](#license) and [Acknowledgements](#acknowledgements).

## Features

- Lightweight detector: **YOLOv8 + MobileNetV4-Small + SimAM + WIoUv1**
- Targets four facial states relevant to fatigue driving cues
- Notebook-first training/evaluation; no separate training scripts required
- Final artifacts shipped: `best.pt` + `args.yaml` + `results.csv` for YawDD 80/20
- ONNX export for FPS testing

## Environment

### Requirements

- Python 3.10+
- Pytorch 2.0+
- NVIDIA GPU with a compatible CUDA toolkit

### Setup (pip)

```bash
# 1) Upgrade pip
pip install -U pip

# 2) Install core packages
# Pick the right Torch wheels for your CUDA (or CPU-only)
pip install torch torchvision
pip install ultralytics timm opencv-python numpy pandas matplotlib onnx onnxruntime
```

## Datasets

- **YawDD** (primary): Set paths in `data_yawdd*.yaml` (`path`, `train`, `val`).
- **Bus Driver** (for cross-dataset/generalisation): Set paths in `data_bus*.yaml` (`path`, `train`, `val`).

------

## How to Run (Notebook-first)

You can reproduce the core results by running **two notebooks** from top to bottom.

1. **Baseline — `yolov8s-baseline-ciou_train.ipynb` (CIOU)**
   - Before running, open `ultralytics/utils/loss.py` and set the bbox loss to **CIOU**:
     - **Uncomment** the line at **L128** that enables CIOU.
     - **Comment out** the line at **L129** (the alternative line beneath it).
     - Save the file.
   - Run the notebook to train and evaluate a YOLOv8s baseline with **CIOU**.
   - All checkpoints, metrics, and plots will be written under `runs/…`.
2) **Final model — `mnv4small-simam@p3-wiouv1_train.ipynb` (WIoU v1)**
   - No code changes are required — **WIoU v1** is already the default.
   - Run the notebook to train and evaluate **YOLOv8 + MobileNetV4-Small + SimAM (P3) + WIoU v1**.
   - All training artifacts and outputs will be written under `runs/…`.

3) **Speed test — `speed_test.ipynb` (optional)**
    - Prerequisite: complete the Baseline and Final trainings so the checkpoints exist under the default `runs/…` paths.
       - Or edit the notebook variables `final_pt`/`yolov8s_pt` to your own checkpoints.
    - Runs CPU-only ONNX inference speed tests on validation images (as configured in `data_yawdd.yaml`), reporting average latency (ms) and FPS.
    - Exports `.pt` to ONNX if needed and saves ONNX files under `onnx_models/`; metrics are printed in the notebook (no `runs/…` outputs).

> Additional ablations are available under `train_notebook/attention_compare/`, `train_notebook/iou_compare/`, and `train_notebook/ablation_experiments/`. Each notebook contains training and evaluation cells with the original outputs.

## Results & Artifacts

- **Final model (YawDD 80/20)**
  - **Checkpoint:** `final_model/mnv4small-simam-wiouv1_best.pt`
  - **Training args:** `final_model/args.yaml`
  - **Metrics:** `final_model/results.csv` 

------

## License

This repository is released under **AGPL-3.0**.
It is a modified work **derived from Ultralytics YOLOv8 (AGPL-3.0)**.

- Original project: https://github.com/ultralytics/ultralytics

------

## Acknowledgements

- The **Ultralytics** team for YOLOv8.
- Open-source authors of tools/libraries used in this project (e.g., timm, PyTorch, OpenCV).