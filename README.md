# Drone Human Detection

Machine Learning pipeline for detecting humans from aerial/drone footage using RT-DETR with a ResNet-18 backbone.

## Tech Stack
- PyTorch
- OpenCV
- ONNX Runtime
- RT-DETR (Real-Time DEtection TRansformer)

## Folder Structure
- `data/raw/`: Place your raw CVAT COCO export here (e.g. `instances_default.json` and images).
- `data/processed/`: This will hold the split datasets (`train.json`, `val.json`, `test.json`).
- `src/`: Main Python packages for data loading, model definition, training, and inference.
- `scripts/`: Entry point scripts for splitting data, training, and inference.

## Getting Started
1. Install dependencies: `pip install -r requirements.txt`
2. Run data splitting: `python scripts/split_data.py`
3. Configure model in `configs/default_rtdetr.yaml`
4. Train the model: `python scripts/train.py`
