"""
Evaluation Script for Gender and Age Prediction Model

This script handles:
- Loading trained model
- Evaluating on test set
- Computing metrics (accuracy, MAE, confusion matrix)
- Generating visualizations
"""

import os
import numpy as np
import tensorflow as tf
from tensorflow import keras
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, classification_report
import seaborn as sns
from typing import Dict, Tuple

from data_preprocessing import UTKFaceDataPreprocessor


def evaluate_model(model_path: str,
                  data_dir: str = "data",
                  image_size: tuple = (200, 200),
                  save_dir: str = "models") -> Dict:
    """
    Evaluate the trained model on test set
    
    Args:
        model_path: Path to trained model
        data_dir: Directory containing processed data
        image_size: Image size (width, height)
        save_dir: Directory to save evaluation results
    
    Returns:
        Dictionary with evaluation metrics
    """
    # Load model
    print(f"Loading model from {model_path}...")
    model = keras.models.load_model(model_path)
    
    # Load test data
    print("Loading test data...")
    preprocessor = UTKFaceDataPreprocessor(data_dir=data_dir, image_size=image_size)
    data = preprocessor.load_processed_data()
    
    X_test = data['test']['images']
    y_gender_test = data['test']['genders']
    y_age_test = data['test']['ages']
    
    print(f"Test samples: {len(X_test)}")
    
    # Make predictions
    print("Making predictions...")
    predictions = model.predict(X_test, verbose=1)
    gender_pred = predictions[0].flatten()
    age_pred = predictions[1].flatten()
    
    # Convert gender predictions to binary (threshold = 0.5)
    gender_pred_binary = (gender_pred >= 0.5).astype(int)
    
    # Calculate metrics
    print("\nCalculating metrics...")
    
    # Gender metrics
    gender_accuracy = np.mean(gender_pred_binary == y_gender_test)
    gender_cm = confusion_matrix(y_gender_test, gender_pred_binary)
    
    # Age metrics
    age_mae = np.mean(np.abs(age_pred - y_age_test))
    age_mse = np.mean((age_pred - y_age_test) ** 2)
    age_rmse = np.sqrt(age_mse)
    
    # Age within 5 years accuracy
    age_within_5 = np.mean(np.abs(age_pred - y_age_test) <= 5)
    age_within_10 = np.mean(np.abs(age_pred - y_age_test) <= 10)
    
    metrics = {
        'gender_accuracy': gender_accuracy,
        'gender_confusion_matrix': gender_cm,
        'age_mae': age_mae,
        'age_mse': age_mse,
        'age_rmse': age_rmse,
        'age_within_5_years': age_within_5,
        'age_within_10_years': age_within_10,
        'gender_predictions': gender_pred_binary,
        'age_predictions': age_pred,
        'gender_true': y_gender_test,
        'age_true': y_age_test
    }
    
    # Print results
    print("\n" + "="*50)
    print("EVALUATION RESULTS")
    print("="*50)
    print(f"\nGender Classification:")
    print(f"  Accuracy: {gender_accuracy:.4f} ({gender_accuracy*100:.2f}%)")
    print(f"\nConfusion Matrix:")
    print(f"  True Negatives (Male): {gender_cm[0, 0]}")
    print(f"  False Positives: {gender_cm[0, 1]}")
    print(f"  False Negatives: {gender_cm[1, 0]}")
    print(f"  True Positives (Female): {gender_cm[1, 1]}")
    
    print(f"\nAge Estimation:")
    print(f"  MAE (Mean Absolute Error): {age_mae:.2f} years")
    print(f"  MSE (Mean Squared Error): {age_mse:.2f}")
    print(f"  RMSE (Root Mean Squared Error): {age_rmse:.2f} years")
    print(f"  Within 5 years: {age_within_5:.4f} ({age_within_5*100:.2f}%)")
    print(f"  Within 10 years: {age_within_10:.4f} ({age_within_10*100:.2f}%)")
    print("="*50)
    
    # Generate visualizations
    print("\nGenerating visualizations...")
    plot_confusion_matrix(gender_cm, save_dir)
    plot_age_predictions(y_age_test, age_pred, save_dir)
    plot_error_distribution(y_age_test, age_pred, save_dir)
    
    # Classification report
    print("\nGender Classification Report:")
    print(classification_report(y_gender_test, gender_pred_binary, 
                              target_names=['Male', 'Female']))
    
    return metrics


def plot_confusion_matrix(cm: np.ndarray, save_dir: str) -> None:
    """Plot and save confusion matrix"""
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=['Male', 'Female'],
                yticklabels=['Male', 'Female'])
    plt.title('Gender Classification Confusion Matrix')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'confusion_matrix.png'), dpi=300, bbox_inches='tight')
    print(f"Confusion matrix saved to {os.path.join(save_dir, 'confusion_matrix.png')}")
    plt.close()


def plot_age_predictions(y_true: np.ndarray, y_pred: np.ndarray, save_dir: str) -> None:
    """Plot age predictions vs true values"""
    plt.figure(figsize=(10, 8))
    plt.scatter(y_true, y_pred, alpha=0.5, s=10)
    plt.plot([y_true.min(), y_true.max()], [y_true.min(), y_true.max()], 'r--', lw=2)
    plt.xlabel('True Age')
    plt.ylabel('Predicted Age')
    plt.title('Age Prediction: True vs Predicted')
    plt.grid(True, alpha=0.3)
    
    # Add MAE text
    mae = np.mean(np.abs(y_pred - y_true))
    plt.text(0.05, 0.95, f'MAE: {mae:.2f} years', 
             transform=plt.gca().transAxes, 
             verticalalignment='top',
             bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'age_predictions.png'), dpi=300, bbox_inches='tight')
    print(f"Age predictions plot saved to {os.path.join(save_dir, 'age_predictions.png')}")
    plt.close()


def plot_error_distribution(y_true: np.ndarray, y_pred: np.ndarray, save_dir: str) -> None:
    """Plot distribution of age prediction errors"""
    errors = y_pred - y_true
    
    plt.figure(figsize=(10, 6))
    plt.hist(errors, bins=50, edgecolor='black', alpha=0.7)
    plt.xlabel('Prediction Error (years)')
    plt.ylabel('Frequency')
    plt.title('Distribution of Age Prediction Errors')
    plt.axvline(x=0, color='r', linestyle='--', linewidth=2, label='Zero Error')
    plt.axvline(x=np.mean(errors), color='g', linestyle='--', linewidth=2, 
                label=f'Mean Error: {np.mean(errors):.2f}')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'error_distribution.png'), dpi=300, bbox_inches='tight')
    print(f"Error distribution plot saved to {os.path.join(save_dir, 'error_distribution.png')}")
    plt.close()


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='Evaluate Gender and Age Prediction Model')
    parser.add_argument('--model_path', type=str, default='models/best_model.h5', 
                       help='Path to trained model')
    parser.add_argument('--data_dir', type=str, default='data', help='Data directory')
    parser.add_argument('--image_size', type=int, nargs=2, default=[200, 200], 
                       help='Image size (width height)')
    parser.add_argument('--save_dir', type=str, default='models', help='Directory to save results')
    
    args = parser.parse_args()
    
    evaluate_model(
        model_path=args.model_path,
        data_dir=args.data_dir,
        image_size=tuple(args.image_size),
        save_dir=args.save_dir
    )
