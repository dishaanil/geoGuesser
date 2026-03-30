# GeoGuesser – Visual Geolocation from Street View Images

This project explores **visual geolocation in the United States** using street-view imagery from a Kaggle competition / course project setting.

The goal is to predict a location-related target (such as **U.S. state**) from road-view image data using deep learning models and ensemble inference.

---

## Key Highlights

- Street-view image classification / geolocation
- Vision Transformer experiments (**ViT vs DeiT**)
- Deep learning training + inference pipeline
- Ensemble prediction scripts
- Visualization of training / validation performance

---

## Project Structure

```text
geoGuesser/
├── kaggle_dataset/                  # local dataset only (NOT tracked in git)
│   ├── sample_submission.csv
│   ├── state_mapping.csv
│   ├── train_ground_truth.csv
│   ├── train_images/
│   └── test_images/
│
├── src/
│   ├── config.py
│   ├── dataset.py
│   ├── model.py
│   ├── train.py
│   ├── inference.py
│   ├── inference_ensemble.py
│   ├── inference_ensemble_kfold.py
│   └── utils.py
│
├── acc_curves_vit_vs_deit.png
├── loss_curves_vit_vs_deit.png
├── plot.py
├── indice.py
├── clicker.py
├── README.md
└── .gitignore
```

---

## Modeling Approach

This project investigates image-based geolocation using deep learning.

### Core ideas:
- Learn visual geographic cues from road-view images
- Compare transformer-based image models
- Improve performance with ensemble inference

### Models explored:
- **ViT (Vision Transformer)**
- **DeiT (Data-efficient Image Transformer)**

The project includes:
- training pipeline
- inference pipeline
- ensemble prediction scripts
- performance visualization

---

## Dataset

This project uses the **Geo Guessr Street View** dataset from Kaggle.

🔗 Dataset link:  
https://www.kaggle.com/competitions/geo-guessr-street-view-cs-gy-6643/data

The raw dataset is **not included in this repository** because it is too large for GitHub.

---

## How to Download Dataset

### Option 1: Manual Download
1. Go to the Kaggle competition page
2. Download the dataset ZIP
3. Extract it

---

### Option 2: Kaggle CLI

Install Kaggle CLI:

```bash
pip install kaggle
```

Then download:

```bash
kaggle competitions download -c geo-guessr-street-view-cs-gy-6643
unzip geo-guessr-street-view-cs-gy-6643.zip
```

---

## Expected Folder Structure

Place the extracted dataset in the project root like this:

```text
geoGuesser/
├── kaggle_dataset/
│   ├── sample_submission.csv
│   ├── state_mapping.csv
│   ├── train_ground_truth.csv
│   ├── train_images/
│   └── test_images/
```

Important:
- The dataset folder should be named exactly:

```text
kaggle_dataset
```

because the code expects this local structure.

---

## Setup

Create environment:

```bash
python -m venv .venv
source .venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

---

## Running the Project

### Train model
```bash
python src/train.py
```

### Run inference
```bash
python src/inference.py
```

### Run ensemble inference
```bash
python src/inference_ensemble.py
```

### Run k-fold ensemble inference
```bash
python src/inference_ensemble_kfold.py
```

---

## Results / Visualizations

Training diagnostics included:

- `acc_curves_vit_vs_deit.png`
- `loss_curves_vit_vs_deit.png`

These compare performance between **ViT** and **DeiT** model variants.

---

## Notes

- Dataset is excluded from version control due to size
- This repository tracks **code, configs, plots, and reproducible project structure**
- GPU is recommended for training
- Model behavior and results can be extended through ensemble tuning

---

## Future Improvements

- Add top-k accuracy / leaderboard score reporting
- Improve ensemble weighting
- Add geospatial visualization of predictions
- Extend from classification to finer-grained location regression
- Add experiment tracking

---

## Summary

This project demonstrates:

- Computer vision for geolocation
- Transformer-based image modeling
- Ensemble inference
- End-to-end ML workflow design