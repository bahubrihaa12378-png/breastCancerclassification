# Histopathology Tumor Classification using ResNet50 (PatchCamelyon)

A deep learning pipeline built with PyTorch to detect metastatic breast cancer tissue in lymph node histopathology patches using transfer learning with a pretrained **ResNet50** backbone on the **PatchCamelyon (PCam)** dataset.

---

## 📋 Overview

This project trains a binary image classifier (`No Tumor` vs. `Tumor`) on microscopic lymph node section patches. It leverages Hugging Face `datasets` for streaming data loading, `torchvision` for image augmentation and pretrained feature extraction, and includes checkpoint resuming alongside unseen image inference.

### Key Features
* **Dataset Streaming & Stratified Splitting:** Loads `1aurent/PatchCamelyon` from Hugging Face and performs stratified train/validation/test splits (`80% / 10% / 10%`).
* **Transfer Learning Architecture:** Uses an ImageNet-pretrained `ResNet50` with frozen convolutional layers and a custom fully connected classifier head (`2048 -> 512 -> 2` with ReLU and Dropout `0.3`).
* **Checkpointing & Best-Model Saving:** Saves epoch-level training checkpoints (`training_checkpoint.pth`) to resume interrupted runs and exports the highest-accuracy weights (`best_resnet50_pcam.pth`).
* **Comprehensive Evaluation & Inference:** Evaluates Accuracy, ROC-AUC, F1-Score, Confusion Matrix, and Classification Reports, plus batch inference on custom external image folders.

---

## 🛠️ Tech Stack

* **Framework:** PyTorch, Torchvision
* **Dataset Management:** Hugging Face `datasets`
* **Metrics & Visualization:** `scikit-learn`, `matplotlib`, `numpy`, `tqdm`
* **Environment:** Google Colab (CUDA / Tesla T4 GPU)

---

## 📂 Notebook Structure

1. **Environment & GPU Setup:** Verifies CUDA availability and installs required dependencies (`datasets`, `transformers`, `torch`, `torchvision`, `scikit-learn`, `matplotlib`, `tqdm`).
2. **Data Loading & Preprocessing:**
   * Casts labels into binary `ClassLabel` (`NoTumor`, `Tumor`).
   * Resizes images to `224 × 224` and normalizes using ImageNet statistics (`mean=[0.485, 0.456, 0.406]`, `std=[0.229, 0.224, 0.225]`).
   * Applies random horizontal flips and `±10°` rotations during training.
3. **Model Architecture:** Loads `ResNet50` (`IMAGENET1K_V1`), freezes base parameters, and replaces `model.fc` with a custom MLP head.
4. **Training & Checkpointing:** Trains with `CrossEntropyLoss`, `Adam` (`lr=1e-4`), and `ReduceLROnPlateau` scheduler while saving checkpoints to Google Drive.
5. **Evaluation:** Generates a confusion matrix heatmap and precision/recall/F1 classification report on the validation set.
6. **Inference on Unseen Images:** Runs predictions across custom `.jpg`, `.png`, and `.jpeg` histopathology images.

---
