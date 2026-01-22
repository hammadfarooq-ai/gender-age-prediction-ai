"""
Data Preprocessing Module for Gender and Age Prediction

This module handles:
- Downloading UTKFace dataset
- Extracting age and gender labels from filenames
- Image preprocessing (resizing, normalization)
- Data splitting into train/validation/test sets
"""

import os
import urllib.request
import zipfile
import numpy as np
import cv2
from sklearn.model_selection import train_test_split
from typing import Tuple, List
import shutil


class UTKFaceDataPreprocessor:
    """Preprocessor for UTKFace dataset"""
    
    def __init__(self, data_dir: str = "data", image_size: Tuple[int, int] = (200, 200)):
        """
        Initialize the preprocessor
        
        Args:
            data_dir: Directory to store dataset
            image_size: Target image size (width, height)
        """
        self.data_dir = data_dir
        self.raw_data_dir = os.path.join(data_dir, "UTKFace")
        self.processed_data_dir = os.path.join(data_dir, "processed")
        self.image_size = image_size
        
        # Create directories
        os.makedirs(self.data_dir, exist_ok=True)
        os.makedirs(self.raw_data_dir, exist_ok=True)
        os.makedirs(self.processed_data_dir, exist_ok=True)
    
    def download_dataset(self, url: str = None) -> None:
        """
        Download UTKFace dataset
        
        Args:
            url: URL to download dataset from (if None, uses default)
        """
        if url is None:
            # UTKFace dataset URL (you may need to update this)
            url = "https://susanqq.github.io/UTKFace/"
            print(f"Please download UTKFace dataset manually from: {url}")
            print("Or provide a direct download URL to the zip file.")
            return
        
        zip_path = os.path.join(self.data_dir, "UTKFace.zip")
        
        if os.path.exists(zip_path):
            print(f"Dataset already downloaded at {zip_path}")
            return
        
        print(f"Downloading dataset from {url}...")
        try:
            urllib.request.urlretrieve(url, zip_path)
            print("Download complete!")
            
            # Extract zip file
            print("Extracting dataset...")
            with zipfile.ZipFile(zip_path, 'r') as zip_ref:
                zip_ref.extractall(self.raw_data_dir)
            print("Extraction complete!")
        except Exception as e:
            print(f"Error downloading dataset: {e}")
            print("Please download manually and place images in data/UTKFace/")
    
    def parse_filename(self, filename: str) -> Tuple[int, int, int]:
        """
        Parse UTKFace filename format: [age]_[gender]_[race]_[date&time].jpg
        
        Args:
            filename: Image filename
            
        Returns:
            Tuple of (age, gender, race)
            gender: 0 = male, 1 = female
        """
        try:
            parts = filename.split('_')
            if len(parts) >= 3:
                age = int(parts[0])
                gender = int(parts[1])
                race = int(parts[2])
                return age, gender, race
            else:
                return None, None, None
        except (ValueError, IndexError):
            return None, None, None
    
    def load_and_preprocess_images(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Load images from UTKFace dataset and preprocess them
        
        Returns:
            Tuple of (images, ages, genders)
        """
        images = []
        ages = []
        genders = []
        
        image_files = [f for f in os.listdir(self.raw_data_dir) 
                      if f.endswith('.jpg') or f.endswith('.png')]
        
        print(f"Found {len(image_files)} images. Processing...")
        
        for idx, filename in enumerate(image_files):
            if idx % 1000 == 0:
                print(f"Processed {idx}/{len(image_files)} images...")
            
            # Parse filename
            age, gender, race = self.parse_filename(filename)
            
            if age is None or gender is None:
                continue
            
            # Skip invalid data
            if age < 0 or age > 116 or gender not in [0, 1]:
                continue
            
            # Load and preprocess image
            image_path = os.path.join(self.raw_data_dir, filename)
            try:
                image = cv2.imread(image_path)
                if image is None:
                    continue
                
                # Convert BGR to RGB
                image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
                
                # Resize image
                image = cv2.resize(image, self.image_size)
                
                # Normalize to [0, 1]
                image = image.astype(np.float32) / 255.0
                
                images.append(image)
                ages.append(age)
                genders.append(gender)
            except Exception as e:
                print(f"Error processing {filename}: {e}")
                continue
        
        print(f"Successfully processed {len(images)} images")
        
        return np.array(images), np.array(ages), np.array(genders)
    
    def split_data(self, images: np.ndarray, ages: np.ndarray, genders: np.ndarray,
                   test_size: float = 0.2, val_size: float = 0.1, random_state: int = 42) -> dict:
        """
        Split data into train, validation, and test sets
        
        Args:
            images: Image array
            ages: Age array
            genders: Gender array
            test_size: Proportion of test set
            val_size: Proportion of validation set (from remaining after test split)
            random_state: Random seed
            
        Returns:
            Dictionary with train/val/test splits
        """
        # First split: train+val and test
        X_temp, X_test, y_age_temp, y_age_test, y_gender_temp, y_gender_test = train_test_split(
            images, ages, genders, test_size=test_size, random_state=random_state
        )
        
        # Second split: train and val
        val_size_adjusted = val_size / (1 - test_size)
        X_train, X_val, y_age_train, y_age_val, y_gender_train, y_gender_val = train_test_split(
            X_temp, y_age_temp, y_gender_temp, test_size=val_size_adjusted, random_state=random_state
        )
        
        return {
            'train': {
                'images': X_train,
                'ages': y_age_train,
                'genders': y_gender_train
            },
            'val': {
                'images': X_val,
                'ages': y_age_val,
                'genders': y_gender_val
            },
            'test': {
                'images': X_test,
                'ages': y_age_test,
                'genders': y_gender_test
            }
        }
    
    def save_processed_data(self, data: dict) -> None:
        """Save processed data as numpy arrays"""
        for split_name, split_data in data.items():
            split_dir = os.path.join(self.processed_data_dir, split_name)
            os.makedirs(split_dir, exist_ok=True)
            
            np.save(os.path.join(split_dir, 'images.npy'), split_data['images'])
            np.save(os.path.join(split_dir, 'ages.npy'), split_data['ages'])
            np.save(os.path.join(split_dir, 'genders.npy'), split_data['genders'])
        
        print(f"Processed data saved to {self.processed_data_dir}")
    
    def load_processed_data(self) -> dict:
        """Load processed data from numpy arrays"""
        data = {}
        for split_name in ['train', 'val', 'test']:
            split_dir = os.path.join(self.processed_data_dir, split_name)
            if not os.path.exists(split_dir):
                raise FileNotFoundError(f"Processed data not found at {split_dir}")
            
            data[split_name] = {
                'images': np.load(os.path.join(split_dir, 'images.npy')),
                'ages': np.load(os.path.join(split_dir, 'ages.npy')),
                'genders': np.load(os.path.join(split_dir, 'genders.npy'))
            }
        
        return data


if __name__ == "__main__":
    # Example usage
    preprocessor = UTKFaceDataPreprocessor(data_dir="data", image_size=(200, 200))
    
    # Download dataset (if URL provided)
    # preprocessor.download_dataset()
    
    # Load and preprocess images
    images, ages, genders = preprocessor.load_and_preprocess_images()
    
    # Split data
    data_splits = preprocessor.split_data(images, ages, genders)
    
    # Save processed data
    preprocessor.save_processed_data(data_splits)
    
    print("\nData preprocessing complete!")
    print(f"Train samples: {len(data_splits['train']['images'])}")
    print(f"Val samples: {len(data_splits['val']['images'])}")
    print(f"Test samples: {len(data_splits['test']['images'])}")
