# AKI-Pre: Preoperative CTA-based Deep Learning Model for Predicting AKI After TEVAR

## 📄 Project Overview

**Title:** Preoperative CTA-based Deep Learning Model for Predicting AKI After TEVAR in Type B Aortic Dissection

**Summary:**  
This project provides the official implementation of a clinical-radiological pipeline to predict Acute Kidney Injury (AKI) after Thoracic Endovascular Aortic Repair (TEVAR). The core is a Deep Learning Network (DLN) leveraging a Mamba-based State Space Model and pre-trained weights from the Chest-OMDL foundation model. By integrating 3D CTA morphological features with clinical predictors (Age, SBP, eGFR), the model achieves robust risk stratification for TBAD patients.

---

## 🛠️ Environment Setup
The environment requirements are similar to Chest-OMDL as it serves as the foundation. We recommend using Anaconda.

### 1. Create and activate environment
```bash
conda create -n akipre python=3.10 -y
conda activate akipre
```

### 2. Install PyTorch (CUDA 12.1)
```bash
pip install torch==2.4.1 torchvision==0.19.1 torchaudio==2.4.1 --index-url https://download.pytorch.org/whl/cu121
```

### 3. Install Basic Dependencies
```bash
pip install -r requirements.txt
```

### 4. Install Mamba-SSM
```bash
pip install --no-build-isolation mamba-ssm==2.2.4
```

---

## 📂 Data Preparation & Preprocessing

### 1. Segmentation (ROI Extraction)
We use TotalSegmentator to extract the aorta and bilateral kidneys.
```bash
# Install TotalSegmentator
pip install TotalSegmentator

# Run segmentation
TotalSegmentator -i /path/to/ct_scan.nii.gz -o /path/to/output_masks
```

### 3. Run preprocessing to build the HDF5 dataset
```bash
python data_preprocessed.py \
    --excel_path /path/to/data_labeled.xlsx \
    --ct_dir     /path/to/data_nii \
    --mask_dir   /path/to/combined_masks \
    --output_h5  /path/to/masked_aki_dataset.h5 \
    --viz_dir    /path/to/viz_debug \
    --processes  8
```

---

## 🚀 Usage

### 1. Configure paths
Edit `configs/config.py`:

### 2. Start training
```bash
python train.py
```

---

## 📊 Model Architecture
The model consists of:

- **Encoder:** Pre-trained Chest-OMDL (Mamba-based) for 3D feature extraction.  
- **Head:** Global Average Pooling + MLP for AKI probability prediction.  
- **Nomogram:** Logistic regression combining DLN scores with independent clinical predictors.  

---

## 📝 Citation

If you use this code in your research, please cite:

```bibtex
@misc{aki_tevar_2026,
  title  = {Preoperative CTA-based Deep Learning Model for Predicting AKI After TEVAR in Type B Aortic Dissection},
  author = {[Insert Authors Here]},
  year   = {2026},
  note   = {Manuscript under review}
}
```

---

## 🙏 Acknowledgements

This project builds upon the following open-source works:

- **Chest-OMDL** — pretrained 3D Mamba foundation model used for encoder initialisation  
  [https://github.com/JasonW375/Chest-OMDL](https://github.com/JasonW375/Chest-OMDL)

- **SegMamba** — Mamba-based 3D medical image segmentation architecture  
  [https://github.com/ge-xing/SegMamba](https://github.com/ge-xing/SegMamba)

- **TotalSegmentator** — automated multi-organ segmentation for ROI mask generation  
  [https://github.com/wasserth/TotalSegmentator](https://github.com/wasserth/TotalSegmentator)
