"""
Example Usage Script

This script demonstrates how to use the Gender and Age Prediction modules programmatically.
"""

import os
import numpy as np
from src.data_preprocessing import UTKFaceDataPreprocessor
from src.model import build_model
from src.predict import GenderAgePredictor


def example_data_preprocessing():
    """Example: Preprocess dataset"""
    print("=" * 50)
    print("Example 1: Data Preprocessing")
    print("=" * 50)
    
    preprocessor = UTKFaceDataPreprocessor(
        data_dir="data",
        image_size=(200, 200)
    )
    
    # Load and preprocess images
    images, ages, genders = preprocessor.load_and_preprocess_images()
    
    # Split data
    data_splits = preprocessor.split_data(images, ages, genders)
    
    # Save processed data
    preprocessor.save_processed_data(data_splits)
    
    print(f"Train samples: {len(data_splits['train']['images'])}")
    print(f"Val samples: {len(data_splits['val']['images'])}")
    print(f"Test samples: {len(data_splits['test']['images'])}")


def example_model_building():
    """Example: Build model"""
    print("\n" + "=" * 50)
    print("Example 2: Model Building")
    print("=" * 50)
    
    # Build custom CNN model
    model = build_model(
        input_shape=(200, 200, 3),
        use_transfer_learning=False,
        learning_rate=0.001
    )
    
    print("Model created successfully!")
    print(f"Total parameters: {model.count_params():,}")
    
    # Build model with transfer learning
    model_tl = build_model(
        input_shape=(200, 200, 3),
        use_transfer_learning=True,
        base_model_name="mobilenet",
        learning_rate=0.001
    )
    
    print("Transfer learning model created successfully!")
    print(f"Total parameters: {model_tl.count_params():,}")


def example_prediction():
    """Example: Make predictions"""
    print("\n" + "=" * 50)
    print("Example 3: Prediction")
    print("=" * 50)
    
    model_path = "models/best_model.h5"
    
    if not os.path.exists(model_path):
        print(f"Model not found at {model_path}")
        print("Please train the model first using: python src/train.py")
        return
    
    # Initialize predictor
    predictor = GenderAgePredictor(
        model_path=model_path,
        image_size=(200, 200)
    )
    
    print("Predictor initialized successfully!")
    print("\nTo make predictions:")
    print("1. Single image: python src/predict.py --image_path image.jpg")
    print("2. Webcam: python src/predict.py --webcam")
    print("3. Web app: streamlit run app.py")


def main():
    """Run all examples"""
    print("\n" + "=" * 50)
    print("Gender & Age Prediction AI - Example Usage")
    print("=" * 50)
    
    # Example 1: Data preprocessing
    # Uncomment to run:
    # example_data_preprocessing()
    
    # Example 2: Model building
    example_model_building()
    
    # Example 3: Prediction
    example_prediction()
    
    print("\n" + "=" * 50)
    print("Examples completed!")
    print("=" * 50)


if __name__ == "__main__":
    main()
