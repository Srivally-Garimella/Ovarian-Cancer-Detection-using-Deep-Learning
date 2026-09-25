# Ovarian Cancer Subtype Classification using Deep Learning

End-to-end deep learning pipeline for histopathological classification of ovarian cancer into 5 subtypes using transfer learning and custom attention mechanisms.

## Overview

Ovarian cancer has several distinct histopathological subtypes with different prognoses and treatment responses. Manual classification from tissue images is time-intensive and subject to inter-observer variability. This project builds an automated classification pipeline using transfer learning on pre-trained CNN architectures.

## Dataset

- 3,082 histopathology images
- 5 classes: High-Grade Serous Carcinoma (HGSC), Clear Cell Carcinoma (CC), Endometrioid Carcinoma (EC), Low-Grade Serous Carcinoma (LGSC), Mucinous Carcinoma (MC)

## Models

Three pre-trained architectures were fine-tuned and benchmarked:

- **InceptionV3**
- **Xception**
- **MobileNet**

All three were extended with custom **Differential Attention layers** to improve focus on discriminative histological features.

## Pipeline

1. Data loading and preprocessing (resizing, normalisation, augmentation)
2. Transfer learning with frozen base layers, fine-tuned top layers
3. Custom Differential Attention mechanism appended to each backbone
4. Training with class-weighted loss to handle imbalance
5. Evaluation: accuracy, per-class precision/recall/F1, confusion matrix

## Tech Stack

- Python, TensorFlow/Keras
- scikit-learn
- NumPy, Matplotlib

## Usage

Open `Ovarian.ipynb` in Jupyter or Google Colab and run cells sequentially. Adjust dataset path in the data loading section.

