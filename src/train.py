"""
Training Script for Gender and Age Prediction Model

This script handles:
- Loading preprocessed data
- Training the model with callbacks
- Saving trained models
- Logging training history
"""

import os
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau, CSVLogger
import matplotlib.pyplot as plt
from typing import Dict

from model import build_model
from data_preprocessing import UTKFaceDataPreprocessor


def train_model(data_dir: str = "data",
               model_dir: str = "models",
               use_transfer_learning: bool = False,
               base_model_name: str = "mobilenet",
               batch_size: int = 32,
               epochs: int = 50,
               learning_rate: float = 0.001,
               image_size: tuple = (200, 200)) -> Dict:
    """
    Train the gender and age prediction model
    
    Args:
        data_dir: Directory containing processed data
        model_dir: Directory to save trained models
        use_transfer_learning: Whether to use transfer learning
        base_model_name: Base model name for transfer learning
        batch_size: Batch size for training
        epochs: Number of training epochs
        learning_rate: Learning rate
        image_size: Image size (width, height)
    
    Returns:
        Training history dictionary
    """
    # Create model directory
    os.makedirs(model_dir, exist_ok=True)
    
    # Load preprocessed data
    print("Loading preprocessed data...")
    preprocessor = UTKFaceDataPreprocessor(data_dir=data_dir, image_size=image_size)
    data = preprocessor.load_processed_data()
    
    X_train = data['train']['images']
    y_gender_train = data['train']['genders']
    y_age_train = data['train']['ages']
    
    X_val = data['val']['images']
    y_gender_val = data['val']['genders']
    y_age_val = data['val']['ages']
    
    print(f"Training samples: {len(X_train)}")
    print(f"Validation samples: {len(X_val)}")
    print(f"Image shape: {X_train.shape[1:]}")
    
    # Build model
    print("\nBuilding model...")
    model = build_model(
        input_shape=X_train.shape[1:],
        use_transfer_learning=use_transfer_learning,
        base_model_name=base_model_name,
        learning_rate=learning_rate
    )
    
    print("\nModel Architecture:")
    model.summary()
    
    # Define callbacks
    callbacks = [
        EarlyStopping(
            monitor='val_loss',
            patience=10,
            restore_best_weights=True,
            verbose=1
        ),
        ModelCheckpoint(
            filepath=os.path.join(model_dir, 'best_model.h5'),
            monitor='val_loss',
            save_best_only=True,
            verbose=1
        ),
        ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.5,
            patience=5,
            min_lr=1e-7,
            verbose=1
        ),
        CSVLogger(
            filename=os.path.join(model_dir, 'training_log.csv'),
            append=False
        )
    ]
    
    # Train model
    print("\nStarting training...")
    history = model.fit(
        X_train,
        {
            'gender_output': y_gender_train,
            'age_output': y_age_train
        },
        validation_data=(
            X_val,
            {
                'gender_output': y_gender_val,
                'age_output': y_age_val
            }
        ),
        batch_size=batch_size,
        epochs=epochs,
        callbacks=callbacks,
        verbose=1
    )
    
    # Save final model
    final_model_path = os.path.join(model_dir, 'final_model.h5')
    model.save(final_model_path)
    print(f"\nFinal model saved to {final_model_path}")
    
    # Plot training history
    plot_training_history(history, model_dir)
    
    return history.history


def plot_training_history(history, save_dir: str) -> None:
    """
    Plot and save training history curves
    
    Args:
        history: Training history object
        save_dir: Directory to save plots
    """
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    
    # Gender accuracy
    axes[0, 0].plot(history.history['gender_output_accuracy'], label='Train')
    axes[0, 0].plot(history.history['val_gender_output_accuracy'], label='Validation')
    axes[0, 0].set_title('Gender Classification Accuracy')
    axes[0, 0].set_xlabel('Epoch')
    axes[0, 0].set_ylabel('Accuracy')
    axes[0, 0].legend()
    axes[0, 0].grid(True)
    
    # Gender loss
    axes[0, 1].plot(history.history['gender_output_loss'], label='Train')
    axes[0, 1].plot(history.history['val_gender_output_loss'], label='Validation')
    axes[0, 1].set_title('Gender Classification Loss')
    axes[0, 1].set_xlabel('Epoch')
    axes[0, 1].set_ylabel('Loss')
    axes[0, 1].legend()
    axes[0, 1].grid(True)
    
    # Age MAE
    axes[0, 2].plot(history.history['age_output_mae'], label='Train')
    axes[0, 2].plot(history.history['val_age_output_mae'], label='Validation')
    axes[0, 2].set_title('Age Estimation MAE')
    axes[0, 2].set_xlabel('Epoch')
    axes[0, 2].set_ylabel('MAE')
    axes[0, 2].legend()
    axes[0, 2].grid(True)
    
    # Age loss
    axes[1, 0].plot(history.history['age_output_loss'], label='Train')
    axes[1, 0].plot(history.history['val_age_output_loss'], label='Validation')
    axes[1, 0].set_title('Age Estimation Loss')
    axes[1, 0].set_xlabel('Epoch')
    axes[1, 0].set_ylabel('Loss')
    axes[1, 0].legend()
    axes[1, 0].grid(True)
    
    # Combined loss
    axes[1, 1].plot(history.history['loss'], label='Train')
    axes[1, 1].plot(history.history['val_loss'], label='Validation')
    axes[1, 1].set_title('Total Loss')
    axes[1, 1].set_xlabel('Epoch')
    axes[1, 1].set_ylabel('Loss')
    axes[1, 1].legend()
    axes[1, 1].grid(True)
    
    # Age MSE
    axes[1, 2].plot(history.history['age_output_mse'], label='Train')
    axes[1, 2].plot(history.history['val_age_output_mse'], label='Validation')
    axes[1, 2].set_title('Age Estimation MSE')
    axes[1, 2].set_xlabel('Epoch')
    axes[1, 2].set_ylabel('MSE')
    axes[1, 2].legend()
    axes[1, 2].grid(True)
    
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'training_history.png'), dpi=300, bbox_inches='tight')
    print(f"Training history plot saved to {os.path.join(save_dir, 'training_history.png')}")
    plt.close()


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='Train Gender and Age Prediction Model')
    parser.add_argument('--data_dir', type=str, default='data', help='Data directory')
    parser.add_argument('--model_dir', type=str, default='models', help='Model directory')
    parser.add_argument('--use_transfer_learning', action='store_true', help='Use transfer learning')
    parser.add_argument('--base_model', type=str, default='mobilenet', choices=['mobilenet', 'resnet'],
                       help='Base model for transfer learning')
    parser.add_argument('--batch_size', type=int, default=32, help='Batch size')
    parser.add_argument('--epochs', type=int, default=50, help='Number of epochs')
    parser.add_argument('--learning_rate', type=float, default=0.001, help='Learning rate')
    parser.add_argument('--image_size', type=int, nargs=2, default=[200, 200], help='Image size (width height)')
    
    args = parser.parse_args()
    
    train_model(
        data_dir=args.data_dir,
        model_dir=args.model_dir,
        use_transfer_learning=args.use_transfer_learning,
        base_model_name=args.base_model,
        batch_size=args.batch_size,
        epochs=args.epochs,
        learning_rate=args.learning_rate,
        image_size=tuple(args.image_size)
    )
