"""
Streamlit Web Application for Gender and Age Prediction

This app allows users to:
- Upload images and get predictions
- Use webcam for real-time prediction
- View prediction results with visualizations
"""

import streamlit as st
import cv2
import numpy as np
import tensorflow as tf
from tensorflow import keras
from PIL import Image
import os
from src.predict import GenderAgePredictor


# Page configuration
st.set_page_config(
    page_title="Gender & Age Prediction AI",
    page_icon="👤",
    layout="wide"
)

# Custom CSS
st.markdown("""
    <style>
    .main-header {
        font-size: 3rem;
        font-weight: bold;
        text-align: center;
        color: #1f77b4;
        margin-bottom: 2rem;
    }
    .prediction-box {
        background-color: #f0f2f6;
        padding: 1.5rem;
        border-radius: 10px;
        margin: 1rem 0;
    }
    </style>
""", unsafe_allow_html=True)


@st.cache_resource
def load_model(model_path: str):
    """Load model with caching"""
    if not os.path.exists(model_path):
        st.error(f"Model not found at {model_path}. Please train the model first.")
        return None
    return GenderAgePredictor(model_path=model_path, image_size=(200, 200))


def main():
    # Header
    st.markdown('<h1 class="main-header">👤 Gender & Age Prediction AI</h1>', 
                unsafe_allow_html=True)
    
    st.markdown("---")
    
    # Sidebar
    st.sidebar.title("⚙️ Settings")
    model_path = st.sidebar.text_input(
        "Model Path", 
        value="models/best_model.h5",
        help="Path to the trained model file"
    )
    
    # Load model
    predictor = load_model(model_path)
    
    if predictor is None:
        st.stop()
    
    # Main content
    st.sidebar.markdown("---")
    mode = st.sidebar.radio(
        "Select Mode",
        ["📷 Upload Image", "🎥 Webcam"]
    )
    
    if mode == "📷 Upload Image":
        st.header("Upload Image for Prediction")
        
        uploaded_file = st.file_uploader(
            "Choose an image...",
            type=['jpg', 'jpeg', 'png'],
            help="Upload a facial image to predict gender and age"
        )
        
        if uploaded_file is not None:
            # Display uploaded image
            image = Image.open(uploaded_file)
            st.image(image, caption="Uploaded Image", use_container_width=True)
            
            # Save uploaded file temporarily
            temp_path = "temp_upload.jpg"
            image.save(temp_path)
            
            # Make prediction
            if st.button("🔮 Predict", type="primary"):
                try:
                    with st.spinner("Processing image..."):
                        gender_label, gender_prob, age = predictor.predict_from_path(temp_path)
                        
                        # Display results
                        col1, col2, col3 = st.columns(3)
                        
                        with col1:
                            st.metric("Gender", gender_label)
                        
                        with col2:
                            confidence = gender_prob if gender_prob >= 0.5 else 1 - gender_prob
                            st.metric("Confidence", f"{confidence:.2%}")
                        
                        with col3:
                            st.metric("Age", f"{age:.1f} years")
                        
                        # Visualization
                        st.subheader("Visualization")
                        result_image = predictor.predict_image_with_visualization(
                            temp_path, 
                            output_path=None
                        )
                        st.image(result_image, caption="Prediction Results", use_container_width=True)
                        
                        # Download button
                        result_path = "prediction_result.jpg"
                        cv2.imwrite(result_path, cv2.cvtColor(result_image, cv2.COLOR_RGB2BGR))
                        with open(result_path, "rb") as file:
                            st.download_button(
                                label="📥 Download Result",
                                data=file,
                                file_name="prediction_result.jpg",
                                mime="image/jpeg"
                            )
                
                except Exception as e:
                    st.error(f"Error during prediction: {str(e)}")
                finally:
                    # Clean up
                    if os.path.exists(temp_path):
                        os.remove(temp_path)
                    if os.path.exists("prediction_result.jpg"):
                        os.remove("prediction_result.jpg")
    
    elif mode == "🎥 Webcam":
        st.header("Real-time Webcam Prediction")
        st.info("⚠️ Webcam feature requires running Streamlit with camera access. "
                "For best results, use the command-line webcam mode: "
                "`python src/predict.py --webcam`")
        
        # Alternative: Use OpenCV to capture and display
        st.markdown("""
        ### Instructions:
        1. Run the command-line script for webcam prediction:
        ```bash
        python src/predict.py --webcam --model_path models/best_model.h5
        ```
        2. Press 'q' to quit the webcam window
        """)


if __name__ == "__main__":
    main()
