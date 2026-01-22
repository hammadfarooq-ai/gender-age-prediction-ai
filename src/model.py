"""
CNN Model Architecture for Gender and Age Prediction

This module defines:
- CNN model with dual outputs (gender classification + age regression)
- Support for transfer learning (MobileNetV2, ResNet50)
"""

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, Model
from tensorflow.keras.applications import MobileNetV2, ResNet50
from typing import Tuple, Optional


def build_cnn_model(input_shape: Tuple[int, int, int] = (200, 200, 3),
                   use_transfer_learning: bool = False,
                   base_model_name: str = "mobilenet") -> Model:
    """
    Build CNN model with dual outputs for gender and age prediction
    
    Args:
        input_shape: Input image shape (height, width, channels)
        use_transfer_learning: Whether to use transfer learning
        base_model_name: Base model name ('mobilenet' or 'resnet')
    
    Returns:
        Compiled Keras model
    """
    inputs = layers.Input(shape=input_shape)
    
    if use_transfer_learning:
        # Transfer learning with pre-trained models
        if base_model_name == "mobilenet":
            base_model = MobileNetV2(
                input_shape=input_shape,
                include_top=False,
                weights='imagenet'
            )
        elif base_model_name == "resnet":
            base_model = ResNet50(
                input_shape=input_shape,
                include_top=False,
                weights='imagenet'
            )
        else:
            raise ValueError(f"Unknown base model: {base_model_name}")
        
        # Freeze base model layers (optional - can unfreeze for fine-tuning)
        base_model.trainable = False
        
        x = base_model(inputs, training=False)
        x = layers.GlobalAveragePooling2D()(x)
    else:
        # Custom CNN architecture from scratch
        x = layers.Conv2D(32, (3, 3), activation='relu', padding='same')(inputs)
        x = layers.BatchNormalization()(x)
        x = layers.MaxPooling2D((2, 2))(x)
        x = layers.Dropout(0.25)(x)
        
        x = layers.Conv2D(64, (3, 3), activation='relu', padding='same')(x)
        x = layers.BatchNormalization()(x)
        x = layers.MaxPooling2D((2, 2))(x)
        x = layers.Dropout(0.25)(x)
        
        x = layers.Conv2D(128, (3, 3), activation='relu', padding='same')(x)
        x = layers.BatchNormalization()(x)
        x = layers.MaxPooling2D((2, 2))(x)
        x = layers.Dropout(0.25)(x)
        
        x = layers.Conv2D(256, (3, 3), activation='relu', padding='same')(x)
        x = layers.BatchNormalization()(x)
        x = layers.MaxPooling2D((2, 2))(x)
        x = layers.Dropout(0.25)(x)
        
        x = layers.GlobalAveragePooling2D()(x)
    
    # Shared dense layers
    x = layers.Dense(512, activation='relu')(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(0.5)(x)
    
    x = layers.Dense(256, activation='relu')(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(0.5)(x)
    
    # Gender output (binary classification)
    gender_output = layers.Dense(1, activation='sigmoid', name='gender_output')(x)
    
    # Age output (regression)
    age_output = layers.Dense(1, activation='linear', name='age_output')(x)
    
    # Create model
    model = Model(inputs=inputs, outputs=[gender_output, age_output])
    
    return model


def compile_model(model: Model, learning_rate: float = 0.001) -> Model:
    """
    Compile the model with appropriate losses and metrics
    
    Args:
        model: Keras model
        learning_rate: Learning rate for optimizer
    
    Returns:
        Compiled model
    """
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
        loss={
            'gender_output': 'binary_crossentropy',
            'age_output': 'mae'  # Mean Absolute Error for age regression
        },
        loss_weights={
            'gender_output': 1.0,
            'age_output': 1.0
        },
        metrics={
            'gender_output': ['accuracy'],
            'age_output': ['mae', 'mse']
        }
    )
    
    return model


def build_model(input_shape: Tuple[int, int, int] = (200, 200, 3),
               use_transfer_learning: bool = False,
               base_model_name: str = "mobilenet",
               learning_rate: float = 0.001) -> Model:
    """
    Build and compile model in one step
    
    Args:
        input_shape: Input image shape
        use_transfer_learning: Whether to use transfer learning
        base_model_name: Base model name
        learning_rate: Learning rate
    
    Returns:
        Compiled Keras model
    """
    model = build_cnn_model(
        input_shape=input_shape,
        use_transfer_learning=use_transfer_learning,
        base_model_name=base_model_name
    )
    
    model = compile_model(model, learning_rate=learning_rate)
    
    return model


if __name__ == "__main__":
    # Test model creation
    model = build_model(
        input_shape=(200, 200, 3),
        use_transfer_learning=False,
        learning_rate=0.001
    )
    
    print("Model Summary:")
    model.summary()
    
    print("\nModel created successfully!")
