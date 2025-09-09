import streamlit as st
import tensorflow as tf
import numpy as np
from tensorflow.keras.preprocessing import image
from PIL import Image

# Load your trained model
@st.cache_resource
def load_model():
    model = tf.keras.models.load_model("plant_disease_model.h5")  # update with your model filename
    return model

model = load_model()

# Define class names (update with your dataset's classes)
CLASS_NAMES = [
    "Healthy",
    "Powdery",
    "Rust"

]

st.title("🌿 Plant Leaf Disease Detection")
st.write("Upload a leaf image to detect its disease using the trained CNN model.")

# Upload image
uploaded_file = st.file_uploader("Choose a leaf image...", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    # Show uploaded image
    img = Image.open(uploaded_file)
    st.image(img, caption="Uploaded Image", use_container_width=True)

    # Get expected input size from the model
    input_shape = model.input_shape[1:3]

    # Preprocess image
    img = img.resize(input_shape)
    img_array = image.img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0) / 255.0

    # Predict
    prediction = model.predict(img_array)
    predicted_class = CLASS_NAMES[np.argmax(prediction)]
    confidence = np.max(prediction) * 100

    # Show result
    st.success(f"Prediction: **{predicted_class}**")
    st.info(f"Confidence: {confidence:.2f}%")