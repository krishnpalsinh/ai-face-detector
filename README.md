# AI-Generated vs. Real Human Face Detector

A deep learning classifier built with **TensorFlow / Keras (`ConvNeXtSmall`)** and **OpenCV** to detect hyper-realistic AI-generated faces (such as Flux and SDXL) from real human photographs.

## Key Features
- **Balanced 50/50 Training:** Samples equal numbers of real (`FFHQ`) and AI-generated (`Flux`, `SDXL`) face images from the [130k Real vs Fake Face](https://kaggle.com) dataset to eliminate class bias.
- **`384x384` High-Resolution Analysis:** Preserves fine facial and skin texture details compared to standard `224x224` models.
- **Anti-Shortcut Augmentation:** Applies random cropping and random JPEG compression during training so the model learns genuine visual cues rather than file-format or framing shortcuts.
- **Automatic Face Alignment & TTA:** Uses OpenCV face detection with a 25% margin at inference time to match training framing, combined with horizontal-flip Test-Time Augmentation (TTA).

## Repository Structure
- `train_and_evaluate.ipynb` — Google Colab notebook for downloading the dataset, training/fine-tuning the model, and testing uploaded images.
- `predict.py` — Standalone command-line script for running inference on local images.
- `requirements.txt` — Python dependencies.

## Quick Start

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Train the Model
Open `train_and_evaluate.ipynb` in Google Colab (with **T4 GPU** enabled) and run all cells to train and save `balanced_130k_detector.keras`.

### 3. Run Local Inference
Place `balanced_130k_detector.keras` in the project directory and run:
```bash
python predict.py path/to/photo.jpg
```
