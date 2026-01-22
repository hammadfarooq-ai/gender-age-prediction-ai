# Quick Start Guide

This guide will help you get started with the Gender & Age Prediction AI project quickly.

## 🚀 Quick Setup (5 minutes)

### Step 1: Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 2: Prepare Dataset

**Option A: Automatic (if download URL available)**
```bash
python src/data_preprocessing.py
```

**Option B: Manual**
1. Download UTKFace dataset from: https://susanqq.github.io/UTKFace/
2. Extract images to `data/UTKFace/` folder
3. Run preprocessing:
```bash
python src/data_preprocessing.py
```

### Step 3: Train Model

**Basic Training:**
```bash
python src/train.py
```

**With Transfer Learning (Faster, Better Results):**
```bash
python src/train.py --use_transfer_learning --base_model mobilenet --epochs 30
```

### Step 4: Evaluate Model

```bash
python src/evaluate.py --model_path models/best_model.h5
```

### Step 5: Make Predictions

**Single Image:**
```bash
python src/predict.py --model_path models/best_model.h5 --image_path your_image.jpg
```

**Webcam:**
```bash
python src/predict.py --model_path models/best_model.h5 --webcam
```

**Web App:**
```bash
streamlit run app.py
```

## 📋 Typical Workflow

1. **Data Preprocessing** → `python src/data_preprocessing.py`
2. **Training** → `python src/train.py`
3. **Evaluation** → `python src/evaluate.py`
4. **Inference** → `python src/predict.py` or `streamlit run app.py`

## ⚡ Quick Commands Reference

```bash
# Preprocess data
python src/data_preprocessing.py

# Train (custom CNN)
python src/train.py --batch_size 32 --epochs 50

# Train (transfer learning)
python src/train.py --use_transfer_learning --base_model mobilenet --epochs 30

# Evaluate
python src/evaluate.py --model_path models/best_model.h5

# Predict single image
python src/predict.py --model_path models/best_model.h5 --image_path image.jpg --output_path result.jpg

# Webcam prediction
python src/predict.py --model_path models/best_model.h5 --webcam

# Launch web app
streamlit run app.py
```

## 🎯 Expected Results

After training, you should see:
- Model saved in `models/best_model.h5`
- Training history in `models/training_log.csv`
- Training curves in `models/training_history.png`

After evaluation, you should see:
- Confusion matrix in `models/confusion_matrix.png`
- Age predictions plot in `models/age_predictions.png`
- Error distribution in `models/error_distribution.png`

## 💡 Tips

- **First Time:** Start with transfer learning for faster results
- **Better Accuracy:** Use larger image size (224x224) and more epochs
- **Faster Training:** Use smaller batch size and image size (128x128)
- **Memory Issues:** Reduce batch size to 16 or 8

## 🐛 Troubleshooting

**Out of Memory?**
- Reduce batch size: `--batch_size 16`
- Use smaller images: `--image_size 128 128`

**Model Not Found?**
- Make sure you trained the model first
- Check the model path in commands

**Dataset Issues?**
- Ensure images are in `data/UTKFace/` folder
- Check that filenames follow UTKFace format

For more details, see the full [README.md](README.md).
