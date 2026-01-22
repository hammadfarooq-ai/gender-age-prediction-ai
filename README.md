# Gender Prediction & Age Estimation using Deep Learning

A complete end-to-end AI project for predicting gender and estimating age from facial images using Convolutional Neural Networks (CNN).

## 📋 Table of Contents

- [Problem Statement](#problem-statement)
- [Dataset](#dataset)
- [Model Architecture](#model-architecture)
- [Project Structure](#project-structure)
- [Installation](#installation)
- [Usage](#usage)
- [Results](#results)
- [Features](#features)
- [Technologies Used](#technologies-used)
- [Contributing](#contributing)
- [License](#license)

## 🎯 Problem Statement

This project aims to build a deep learning model that can:
- **Classify gender** (Male/Female) from facial images
- **Estimate age** (in years) from facial images

The model uses a single CNN architecture with dual outputs to perform both tasks simultaneously, making it efficient and practical for real-world applications.

## 📊 Dataset

### UTKFace Dataset

The project uses the **UTKFace** dataset, which contains over 20,000 face images with annotations of age, gender, and ethnicity.

**Dataset Format:**
- Filename format: `[age]_[gender]_[race]_[date&time].jpg`
  - Age: 0-116
  - Gender: 0 (Male), 1 (Female)
  - Race: 0-4
- Images are cropped and aligned faces

**Dataset Download:**

The UTKFace dataset can be downloaded from the following sources:

- **Official Website:** [UTKFace Dataset](https://susanqq.github.io/UTKFace/)
- **GitHub Repository:** [UTKFace on GitHub](https://github.com/aicip/UTKFace) (aligned & cropped faces + in-the-wild faces + landmarks)
- **Hugging Face:** [UTKFace_demographics_V1](https://huggingface.co/datasets/Subh775/UTKFace_demographics_V1) (easier streaming/loading)
- **Kaggle Mirror:** [UTKFace on Kaggle](https://www.kaggle.com/datasets/jangedoo/utkface-new)

**Dataset Structure:**
After downloading, extract the images to `data/UTKFace/` directory. The preprocessing script will automatically process them.

**Usage License:** Non-commercial research/educational use only.

## 🏗️ Model Architecture

### CNN Architecture

The model uses a **dual-output CNN architecture**:

1. **Base Network:**
   - Option 1: Custom CNN (from scratch)
     - 4 convolutional blocks with BatchNorm and Dropout
     - Global Average Pooling
   - Option 2: Transfer Learning
     - MobileNetV2 or ResNet50 as base
     - Pre-trained on ImageNet

2. **Shared Dense Layers:**
   - Dense(512) → BatchNorm → Dropout(0.5)
   - Dense(256) → BatchNorm → Dropout(0.5)

3. **Output Layers:**
   - **Gender Output:** Dense(1) with Sigmoid activation (Binary Classification)
   - **Age Output:** Dense(1) with Linear activation (Regression)

### Loss Functions

- **Gender:** Binary Crossentropy
- **Age:** Mean Absolute Error (MAE)

### Metrics

- **Gender:** Accuracy
- **Age:** MAE, MSE, RMSE

## 📁 Project Structure

```
gender-age-prediction-ai/
│
├── data/                          # Dataset directory
│   ├── UTKFace/                   # Raw UTKFace images
│   └── processed/                 # Preprocessed numpy arrays
│       ├── train/
│       ├── val/
│       └── test/
│
├── models/                        # Trained models
│   ├── best_model.h5             # Best model (checkpoint)
│   ├── final_model.h5            # Final trained model
│   ├── training_log.csv          # Training history
│   └── training_history.png      # Training curves
│
├── notebooks/                     # Jupyter notebooks (optional)
│
├── src/                          # Source code
│   ├── data_preprocessing.py     # Data loading and preprocessing
│   ├── model.py                  # Model architecture
│   ├── train.py                  # Training script
│   ├── evaluate.py               # Evaluation script
│   └── predict.py                # Inference script
│
├── app.py                        # Streamlit web application
├── requirements.txt              # Python dependencies
└── README.md                     # This file
```

## 🚀 Installation

### Prerequisites

- Python 3.8 or higher
- pip or conda

### Step 1: Clone the Repository

```bash
git clone <repository-url>
cd gender-age-prediction-ai
```

### Step 2: Create Virtual Environment (Recommended)

```bash
# Using venv
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Or using conda
conda create -n gender-age-ai python=3.9
conda activate gender-age-ai
```

### Step 3: Install Dependencies

```bash
pip install -r requirements.txt
```

## 📖 Usage

### 1. Data Preprocessing

First, download and preprocess the UTKFace dataset:

```bash
python src/data_preprocessing.py
```

**Manual Dataset Setup:**
1. Download UTKFace dataset from [official website](https://susanqq.github.io/UTKFace/)
2. Extract images to `data/UTKFace/` directory
3. Run the preprocessing script

The script will:
- Load images from `data/UTKFace/`
- Extract age and gender labels from filenames
- Resize images to 200x200
- Normalize pixel values to [0, 1]
- Split data into train/validation/test sets (70/10/20)
- Save processed data as numpy arrays

### 2. Training

Train the model with default settings:

```bash
python src/train.py
```

**Training with Custom Parameters:**

```bash
python src/train.py \
    --data_dir data \
    --model_dir models \
    --batch_size 32 \
    --epochs 50 \
    --learning_rate 0.001 \
    --image_size 200 200
```

**Using Transfer Learning:**

```bash
python src/train.py \
    --use_transfer_learning \
    --base_model mobilenet \
    --batch_size 16 \
    --epochs 30
```

**Available Options:**
- `--data_dir`: Data directory (default: `data`)
- `--model_dir`: Model save directory (default: `models`)
- `--use_transfer_learning`: Enable transfer learning
- `--base_model`: Base model (`mobilenet` or `resnet`)
- `--batch_size`: Batch size (default: 32)
- `--epochs`: Number of epochs (default: 50)
- `--learning_rate`: Learning rate (default: 0.001)
- `--image_size`: Image size as width height (default: 200 200)

**Training Callbacks:**
- **EarlyStopping:** Stops training if validation loss doesn't improve for 10 epochs
- **ModelCheckpoint:** Saves best model based on validation loss
- **ReduceLROnPlateau:** Reduces learning rate when validation loss plateaus
- **CSVLogger:** Logs training history to CSV

### 3. Evaluation

Evaluate the trained model on test set:

```bash
python src/evaluate.py --model_path models/best_model.h5
```

**Custom Evaluation:**

```bash
python src/evaluate.py \
    --model_path models/best_model.h5 \
    --data_dir data \
    --image_size 200 200 \
    --save_dir models
```

The evaluation script will:
- Load test data
- Make predictions
- Calculate metrics (accuracy, MAE, RMSE)
- Generate visualizations:
  - Confusion matrix for gender classification
  - Age predictions vs true values scatter plot
  - Error distribution histogram

### 4. Inference

#### Single Image Prediction

```bash
python src/predict.py \
    --model_path models/best_model.h5 \
    --image_path path/to/image.jpg \
    --output_path output.jpg
```

#### Real-time Webcam Prediction

```bash
python src/predict.py \
    --model_path models/best_model.h5 \
    --webcam
```

Press `q` to quit the webcam window.

### 5. Web Application (Streamlit)

Launch the Streamlit web app:

```bash
streamlit run app.py
```

The app will open in your browser at `http://localhost:8501`

**Features:**
- Upload images for prediction
- View predictions with visualizations
- Download results
- User-friendly interface

## 📈 Results

### Expected Performance

With proper training on UTKFace dataset:

- **Gender Classification:**
  - Accuracy: ~85-95%
  - Works well for clear frontal face images

- **Age Estimation:**
  - MAE: ~5-8 years
  - Within 5 years: ~60-70%
  - Within 10 years: ~80-90%

*Note: Actual results depend on dataset quality, training parameters, and model architecture.*

### Training Curves

After training, check `models/training_history.png` for:
- Gender accuracy and loss curves
- Age MAE and loss curves
- Learning rate schedule

### Evaluation Metrics

After evaluation, check `models/` for:
- `confusion_matrix.png`: Gender classification confusion matrix
- `age_predictions.png`: Scatter plot of predicted vs true age
- `error_distribution.png`: Distribution of age prediction errors

## ✨ Features

- ✅ **Dual-Task Learning:** Single model for both gender and age prediction
- ✅ **Flexible Architecture:** Support for custom CNN and transfer learning
- ✅ **Comprehensive Evaluation:** Multiple metrics and visualizations
- ✅ **Real-time Inference:** Webcam support for live predictions
- ✅ **Web Application:** Streamlit app for easy deployment
- ✅ **Production Ready:** Clean code structure with error handling
- ✅ **Well Documented:** Extensive comments and docstrings

## 🛠️ Technologies Used

- **Deep Learning:**
  - TensorFlow 2.x
  - Keras
  - Transfer Learning (MobileNetV2, ResNet50)

- **Computer Vision:**
  - OpenCV
  - PIL/Pillow

- **Data Processing:**
  - NumPy
  - scikit-learn

- **Visualization:**
  - Matplotlib
  - Seaborn

- **Deployment:**
  - Streamlit

## 🔧 Customization

### Changing Image Size

Update image size in preprocessing and model:

```python
# In data_preprocessing.py
preprocessor = UTKFaceDataPreprocessor(image_size=(224, 224))

# In train.py
train_model(image_size=(224, 224))
```

### Using Different Base Models

For transfer learning, choose between:
- `mobilenet`: Faster, smaller model
- `resnet`: More accurate, larger model

### Adjusting Model Architecture

Modify `src/model.py` to:
- Add more convolutional layers
- Change dropout rates
- Adjust dense layer sizes
- Add regularization

## 🐛 Troubleshooting

### Common Issues

1. **Out of Memory Error:**
   - Reduce batch size: `--batch_size 16`
   - Use smaller image size: `--image_size 128 128`
   - Enable mixed precision training

2. **Model Not Found:**
   - Ensure model is trained first
   - Check model path in scripts

3. **Dataset Not Found:**
   - Download UTKFace dataset manually
   - Place images in `data/UTKFace/`
   - Run preprocessing script

4. **Webcam Not Working:**
   - Check camera permissions
   - Try different camera index in OpenCV
   - Use command-line webcam mode instead

## 📝 Code Structure

### Module Descriptions

- **`data_preprocessing.py`:** Handles dataset download, loading, preprocessing, and splitting
- **`model.py`:** Defines CNN architecture with dual outputs
- **`train.py`:** Training script with callbacks and logging
- **`evaluate.py`:** Evaluation script with metrics and visualizations
- **`predict.py`:** Inference script for single images and webcam
- **`app.py`:** Streamlit web application

## 🤝 Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

1. Fork the repository
2. Create your feature branch (`git checkout -b feature/AmazingFeature`)
3. Commit your changes (`git commit -m 'Add some AmazingFeature'`)
4. Push to the branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

## 📄 License

This project is open source and available under the [MIT License](LICENSE).

## 🙏 Acknowledgments

- UTKFace dataset creators
- TensorFlow and Keras teams
- OpenCV community
- All open-source contributors

## 📧 Contact

For questions or issues, please open an issue on GitHub.

---

**Built with ❤️ using TensorFlow, Keras, and OpenCV**
