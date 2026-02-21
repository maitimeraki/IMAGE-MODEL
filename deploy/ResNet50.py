from typing import Any
from matplotlib.pyplot import axis
import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image
import plotly.express as px
import plotly.graph_objects as go
import asyncio

# Page configuration
st.set_page_config(
    page_title="CIFAR-10 Classifier",
    page_icon="🖼️",
    layout="wide"
)

# Custom CSS for modern styling
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 1rem;
    }
    .prediction-card {
        background-color: #f8f9fa;
        padding: 1.5rem;
        border-radius: 10px;
        border-left: 4px solid #1f77b4;
        margin: 1rem 0;
    }
    .confidence-bar {
        height: 20px;
        background: linear-gradient(90deg, #ff6b6b, #4ecdc4);
        border-radius: 10px;
        margin: 5px 0;
    }
</style>
""", unsafe_allow_html=True)

class CIFAR10Predictor:
    def __init__(self, model_path):
        self.model_path = model_path
        self.model = None
        self.class_names = ['airplane', 'automobile', 'bird', 'cat', 'deer', 
                           'dog', 'frog', 'horse', 'ship', 'truck']
        # self.input_size = (32, 32)
        
    async def load_model(self):
        """Load the saved model"""
        try:
            self.model = tf.keras.models.load_model(self.model_path)
            st.success("✅ Model loaded successfully!")
            return True
        except Exception as e:
            st.error(f"❌ Error loading model: {e}")
            return False
    
    def preprocess_image(self, image):

        import tensorflow as tf
        # from tensorflow.keras.perprocessing import image as keras_image
        """Preprocess the image for prediction"""
        # Resize to 32x32 (CIFAR-10 input size)
        # image = image.resize(self.input_size)
        
        # # Convert to array and normalize
        # image_array = np.array(image) / 255.0
        
        # # Handle different image formats
        # if len(image_array.shape) == 2:  # Grayscale
        #     image_array = np.stack([image_array] * 3, axis=-1)
        # elif image_array.shape[2] == 4:  # RGBA to RGB
        #     image_array = image_array[:, :, :3]
        
        # # Add batch dimension
        # image_array = np.expand_dims(image_array, axis=0)
        img =  tf.keras.preprocessing.image.load_img(image, target_size=(224,224))
        img_array =  tf.keras.preprocessing.image.img_to_array(img)
        img_array = np.expand_dims(img_array, axis = 0)  # Create batch axis
        img_array =  tf.keras.applications.resnet50.preprocess_input(img_array)
        return img_array
    
    def predict(self, image)-> tuple[Any, Any, Any]:
        """Make prediction on the image"""
        if self.model is None:
            st.error("Model not loaded!")
            return None, None, None
        
        # Preprocess image
        processed_image = self.preprocess_image(image)
        
        # Make prediction
        predictions = self.model.predict(processed_image, verbose=0)
        predicted_class =  np.argmax(predictions[0])
        confidence = np.max(predictions[0])
        
        return predicted_class, confidence, predictions

async def main():
    # Header
    st.markdown('<h1 class="main-header">🖼️ CIFAR-10 Image Classifier</h1>', 
                unsafe_allow_html=True)
    st.markdown("### Upload an image to classify it into one of 10 categories")
    
    # Initialize predictor
    MODEL_PATH = "/mnt/c/Users/Anupam/Desktop/NEURAL NETWORKS/IMAGE-MODEL/save-model/ResNet50_CIFAR10.h5"  # Change this to your model path
    
    # Sidebar for model info
    with st.sidebar:
        st.header("Model Information")
        st.info("""
        This model classifies images into 10 categories:
        - ✈️ Airplane
        - 🚗 Automobile  
        - 🐦 Bird
        - 🐱 Cat
        - 🦌 Deer
        - 🐶 Dog
        - 🐸 Frog
        - 🐴 Horse
        - 🚢 Ship
        - 🚚 Truck
        """)
        
        st.markdown("---")
        st.subheader("Model Details")
        st.text("Architecture: ResNet50")
        st.text("Input Size: 32x32 pixels")
        st.text("Classes: 10")
    
    # Main content area
    col1, col2 = st.columns([1, 1])
    
    with col1:
        st.subheader("📤 Upload Image")
        import tempfile
        
        # File uploader
        uploaded_file = st.file_uploader(
            "Choose an image file",
            type=['jpg', 'jpeg', 'png', 'bmp'],
            help="Upload an image to classify"
        )
            
        
        # Or use sample images
        st.markdown("---")
        st.subheader("🎲 Try Sample Images")
        
        sample_option = st.selectbox(
            "Select a sample category:",
            ["Select..."] + ['airplane', 'automobile', 'bird', 'cat', 'deer', 
                           'dog', 'frog', 'horse', 'ship', 'truck']
        )
        
        # Load sample image based on selection
        if sample_option != "Select...":
            try:
                # For demo purposes, we'll use a placeholder
                # In practice, you would have sample images stored
                st.info(f"Sample {sample_option} image selected")
                # You would load an actual sample image here
            except:
                st.warning("Sample images not available in this demo")
    
    with col2:
        st.subheader("🔍 Prediction Results")
        
        # Initialize predictor
        predictor = CIFAR10Predictor(MODEL_PATH)
        
        # Load model (only once)
        if 'model_loaded' not in st.session_state:
            loaded = await predictor.load_model()
            if loaded:
                st.session_state.model_loaded = True
                st.session_state.predictor = predictor
            else:
                st.error("Failed to load model. Please check the model path.")
                return
        
        predictor = st.session_state.predictor
        
        # Display prediction results
        if uploaded_file is not None:
            # Load and display image
            # image = Image.open(uploaded_file)
            with tempfile.NamedTemporaryFile(delete=False) as tmp_file:
                tmp_file.write(uploaded_file.read())
                tmp_file_path = tmp_file.name
            
            st.success(f"File temporarily saved as: {tmp_file_path}")
            st.caption("⚠️ This file will be deleted when the app stops")
            
            with col1:
                image = Image.open(tmp_file_path)
                st.image(image, caption="Uploaded Image", use_column_width=True)
                
                # Image info
                st.markdown("**Image Details:**")
                st.text(f"Size: {image.size}")
                st.text(f"Mode: {image.mode}")
            
            with col2:
                # Make prediction
                with st.spinner("🔄 Analyzing image..."):
                    predicted_class, confidence, predictions = predictor.predict(tmp_file_path)
                
                if predicted_class is not None:
                    # Display main prediction
                    st.markdown('<div class="prediction-card">', unsafe_allow_html=True)
                    
                    # Prediction result with emoji
                    emoji_map = {
                        'airplane': '✈️',
                        'automobile': '🚗',
                        'bird': '🐦',
                        'cat': '🐱',
                        'deer': '🦌',
                        'dog': '🐶',
                        'frog': '🐸',
                        'horse': '🐴',
                        'ship': '🚢',
                        'truck': '🚚'
                    }
                    
                    emoji = emoji_map.get(predictor.class_names[predicted_class], '🔍')
                    
                    st.markdown(f"### {emoji} {predictor.class_names[predicted_class].upper()}")
                    
                    # Confidence score with visual bar
                    st.markdown(f"**Confidence: {confidence:.2%}**")
                    bar_width = min(int(confidence * 100), 100)
                    st.markdown(
                        f'<div class="confidence-bar" style="width: {bar_width}%;"></div>',
                        unsafe_allow_html=True
                    )
                    
                    st.markdown('</div>', unsafe_allow_html=True)
                    
                    # Detailed confidence scores
                    st.subheader("📊 Detailed Predictions")
                    
                    # Create confidence bars for all classes
                    fig = go.Figure()
                    
                    colors = ['#4ecdc4' if i == predicted_class else '#ff6b6b' 
                             for i in range(len(predictor.class_names))]
                    if len(predictions.shape)>1:
                        predictions = predictions.flatten() # or predictions[0]
                    else:
                        predictions = predictions
                    
                    fig.add_trace(go.Bar(
                        x=predictions if len(predictions.shape) == 1 else predictions[0],
                        y=predictor.class_names,
                        orientation='h',
                        marker_color=colors,
                         text=[f'{score:.2%}' for score in (predictions if len(predictions.shape) == 1 else predictions[0])],
                        textposition='auto',
                    ))
                    
                    fig.update_layout(
                        title="Confidence Scores by Class",
                        xaxis_title="Confidence",
                        yaxis_title="Class",
                        height=400,
                        showlegend=False,
                        xaxis=dict(range=[0, 1])
                    )
                    
                    st.plotly_chart(fig, use_column_width=True)
                    
                    # Interpretation
                    if confidence > 0.8:
                        st.success("🎯 High confidence prediction!")
                    elif confidence > 0.5:
                        st.warning("⚠️ Moderate confidence prediction")
                    else:
                        st.error("❓ Low confidence - image might be unclear or outside training domain")
        
        else:
            # Placeholder when no image is uploaded
            st.info("👆 Upload an image or select a sample to see predictions here")
            
            # Quick stats about the model
            st.markdown("---")
            st.subheader("ℹ️ Model Ready")
            st.success("Model is loaded and ready for predictions!")
            st.text("Supported formats: JPG, JPEG, PNG, BMP")
            st.text("Optimal size: 32x32 pixels")
            st.text("Colors: RGB or Grayscale")

    # Footer
    st.markdown("---")
    st.markdown(
        "<div style='text-align: center; color: #666;'>"
        "CIFAR-10 Image Classification Demo | Built with Streamlit & TensorFlow"
        "</div>",
        unsafe_allow_html=True
    )

if __name__ == "__main__":
    asyncio.run(main())
    # main() --- IGNORE ---