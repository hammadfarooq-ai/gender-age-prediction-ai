"""
Inference Script for Gender and Age Prediction

This script handles:
- Single image prediction
- Real-time webcam prediction with face detection
"""

import os
import cv2
import numpy as np
import tensorflow as tf
from tensorflow import keras
from typing import Tuple, Optional
import argparse


class GenderAgePredictor:
    """Predictor class for gender and age estimation"""
    
    def __init__(self, model_path: str, image_size: Tuple[int, int] = (200, 200)):
        """
        Initialize predictor
        
        Args:
            model_path: Path to trained model
            image_size: Target image size for prediction
        """
        if not os.path.exists(model_path):
            raise FileNotFoundError(
                f"Model not found at {model_path}. "
                "Please train the model first using: python src/train.py"
            )
        self.model = keras.models.load_model(model_path)
        self.image_size = image_size
        
        # Load face detector (Haar Cascade)
        cascade_path = cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
        self.face_cascade = cv2.CascadeClassifier(cascade_path)
        
        if self.face_cascade.empty():
            print("Warning: Could not load face detector. Face detection may not work.")
    
    def preprocess_image(self, image: np.ndarray) -> np.ndarray:
        """
        Preprocess image for prediction
        
        Args:
            image: Input image (BGR or RGB)
        
        Returns:
            Preprocessed image
        """
        # Convert BGR to RGB if needed
        if len(image.shape) == 3 and image.shape[2] == 3:
            # Check if it's BGR (OpenCV format)
            if image.dtype == np.uint8:
                image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        # Resize image
        image = cv2.resize(image, self.image_size)
        
        # Normalize to [0, 1]
        image = image.astype(np.float32) / 255.0
        
        # Add batch dimension
        image = np.expand_dims(image, axis=0)
        
        return image
    
    def predict(self, image: np.ndarray) -> Tuple[float, float]:
        """
        Predict gender and age from image
        
        Args:
            image: Preprocessed image
        
        Returns:
            Tuple of (gender_probability, age)
            gender_probability: 0 = male, 1 = female
        """
        predictions = self.model.predict(image, verbose=0)
        gender_prob = predictions[0][0][0]
        age = predictions[1][0][0]
        
        return gender_prob, age
    
    def predict_from_path(self, image_path: str) -> Tuple[str, float, float]:
        """
        Predict gender and age from image file
        
        Args:
            image_path: Path to image file
        
        Returns:
            Tuple of (gender_label, gender_prob, age)
        """
        # Load image
        image = cv2.imread(image_path)
        if image is None:
            raise ValueError(f"Could not load image from {image_path}")
        
        # Detect face
        faces = self.detect_faces(image)
        
        if len(faces) == 0:
            print("No face detected. Using full image.")
            face_image = image
        else:
            # Use the largest face
            largest_face = max(faces, key=lambda f: f[2] * f[3])
            x, y, w, h = largest_face
            face_image = image[y:y+h, x:x+w]
        
        # Preprocess and predict
        processed_image = self.preprocess_image(face_image)
        gender_prob, age = self.predict(processed_image)
        
        gender_label = "Female" if gender_prob >= 0.5 else "Male"
        
        return gender_label, gender_prob, age
    
    def detect_faces(self, image: np.ndarray) -> list:
        """
        Detect faces in image
        
        Args:
            image: Input image (BGR format)
        
        Returns:
            List of face bounding boxes (x, y, w, h)
        """
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        faces = self.face_cascade.detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=5,
            minSize=(30, 30)
        )
        return faces.tolist()
    
    def predict_webcam(self) -> None:
        """Real-time prediction from webcam"""
        cap = cv2.VideoCapture(0)
        
        if not cap.isOpened():
            print("Error: Could not open webcam")
            return
        
        print("Press 'q' to quit")
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            # Detect faces
            faces = self.detect_faces(frame)
            
            # Process each face
            for (x, y, w, h) in faces:
                # Extract face region
                face_roi = frame[y:y+h, x:x+w]
                
                # Predict
                processed_image = self.preprocess_image(face_roi)
                gender_prob, age = self.predict(processed_image)
                
                gender_label = "Female" if gender_prob >= 0.5 else "Male"
                confidence = gender_prob if gender_prob >= 0.5 else 1 - gender_prob
                
                # Draw bounding box
                cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
                
                # Prepare text
                label = f"{gender_label}, {age:.0f} years"
                confidence_text = f"Conf: {confidence:.2f}"
                
                # Draw text background
                cv2.rectangle(frame, (x, y-50), (x+w, y), (0, 255, 0), -1)
                
                # Draw text
                cv2.putText(frame, label, (x, y-25), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)
                cv2.putText(frame, confidence_text, (x, y-5), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)
            
            # Display frame
            cv2.imshow('Gender and Age Prediction', frame)
            
            # Break on 'q' key
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
        
        cap.release()
        cv2.destroyAllWindows()
    
    def predict_image_with_visualization(self, image_path: str, output_path: Optional[str] = None) -> np.ndarray:
        """
        Predict and visualize results on image
        
        Args:
            image_path: Path to input image
            output_path: Path to save output image (optional)
        
        Returns:
            Image with predictions drawn
        """
        # Load image
        image = cv2.imread(image_path)
        if image is None:
            raise ValueError(f"Could not load image from {image_path}")
        
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        image_display = image.copy()
        
        # Detect faces
        faces = self.detect_faces(image)
        
        if len(faces) == 0:
            print("No face detected. Using full image for prediction.")
            processed_image = self.preprocess_image(image)
            gender_prob, age = self.predict(processed_image)
            gender_label = "Female" if gender_prob >= 0.5 else "Male"
            confidence = gender_prob if gender_prob >= 0.5 else 1 - gender_prob
            
            # Draw text on full image
            label = f"{gender_label}, {age:.0f} years (Conf: {confidence:.2f})"
            cv2.putText(image_display, label, (10, 30), 
                       cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        else:
            # Process each face
            for (x, y, w, h) in faces:
                # Extract face region
                face_roi = image[y:y+h, x:x+w]
                
                # Predict
                processed_image = self.preprocess_image(face_roi)
                gender_prob, age = self.predict(processed_image)
                
                gender_label = "Female" if gender_prob >= 0.5 else "Male"
                confidence = gender_prob if gender_prob >= 0.5 else 1 - gender_prob
                
                # Draw bounding box
                cv2.rectangle(image_display, (x, y), (x+w, y+h), (0, 255, 0), 2)
                
                # Prepare text
                label = f"{gender_label}, {age:.0f} years"
                confidence_text = f"Conf: {confidence:.2f}"
                
                # Draw text background
                cv2.rectangle(image_display, (x, y-60), (x+w, y), (0, 255, 0), -1)
                
                # Draw text
                cv2.putText(image_display, label, (x, y-30), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2)
                cv2.putText(image_display, confidence_text, (x, y-5), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)
        
        if output_path:
            cv2.imwrite(output_path, image_display)
            print(f"Output saved to {output_path}")
        
        return image_display


def main():
    parser = argparse.ArgumentParser(description='Predict Gender and Age from Images')
    parser.add_argument('--model_path', type=str, default='models/best_model.h5',
                       help='Path to trained model')
    parser.add_argument('--image_path', type=str, default=None,
                       help='Path to input image')
    parser.add_argument('--output_path', type=str, default=None,
                       help='Path to save output image')
    parser.add_argument('--webcam', action='store_true',
                       help='Use webcam for real-time prediction')
    parser.add_argument('--image_size', type=int, nargs=2, default=[200, 200],
                       help='Image size (width height)')
    
    args = parser.parse_args()
    
    # Initialize predictor
    predictor = GenderAgePredictor(
        model_path=args.model_path,
        image_size=tuple(args.image_size)
    )
    
    if args.webcam:
        # Webcam mode
        predictor.predict_webcam()
    elif args.image_path:
        # Single image mode
        gender_label, gender_prob, age = predictor.predict_from_path(args.image_path)
        
        print("\n" + "="*50)
        print("PREDICTION RESULTS")
        print("="*50)
        print(f"Gender: {gender_label}")
        print(f"Gender Confidence: {gender_prob:.4f}")
        print(f"Age: {age:.1f} years")
        print("="*50)
        
        # Visualize if output path provided
        if args.output_path:
            predictor.predict_image_with_visualization(args.image_path, args.output_path)
    else:
        print("Please provide either --image_path or --webcam flag")


if __name__ == "__main__":
    main()
