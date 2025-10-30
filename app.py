import streamlit as st
import tensorflow as tf
from tensorflow.keras.preprocessing import image
import numpy as np
import os
from PIL import Image

# -----------------------------
# 🧠 Load the trained model
# -----------------------------
MODEL_PATH = "plant_disease_cnn_model.keras"
model = tf.keras.models.load_model(MODEL_PATH)

# Class names (same order as in training)
CLASS_NAMES = [
    'Apple___Black_rot',
    'Apple___healthy',
    'Corn___Common_rust',
    'Corn___healthy',
    'Potato___Early_blight',
    'Potato___healthy',
    'Potato___Late_blight',
    'Tomato___Bacterial_spot',
    'Tomato___healthy'
]

# -----------------------------
# 🌿 Streamlit UI
# -----------------------------
st.set_page_config(page_title="🌿 Plant Disease Classifier", layout="centered")

st.title("🌱 Plant Disease Detection using CNN")
st.write("Upload a leaf image to identify its disease.")

uploaded_file = st.file_uploader("Choose a plant leaf image...", type=["jpg", "jpeg", "png"])

# -----------------------------
# 🖼️ Image preprocessing + prediction
# -----------------------------
def predict_disease(img):
    img = img.resize((128, 128))
    x = image.img_to_array(img) / 255.0
    x = np.expand_dims(x, axis=0)
    pred = model.predict(x)
    predicted_class = CLASS_NAMES[np.argmax(pred)]
    confidence = np.max(pred) * 100
    return predicted_class, confidence

# -----------------------------
# 🔍 Display prediction
# -----------------------------
if uploaded_file is not None:
    img = Image.open(uploaded_file)
    st.image(img, caption="Uploaded Image", use_column_width=True)
    
    st.write("🔎 **Analyzing...**")
    predicted_class, confidence = predict_disease(img)
    
    st.success(f"**Predicted Class:** {predicted_class}")
    st.info(f" **Confidence:** {confidence:.2f}%")
    
    # Optional advice based on disease
    if "healthy" in predicted_class.lower():
        st.balloons()
        st.write("The plant looks healthy! Keep monitoring regularly.")
    else:
        st.warning("⚠️ The plant seems infected. Take preventive or curative measures.")
        st.write("💡 Suggestion:")
        if "blight" in predicted_class.lower():
            st.write("- Use copper-based fungicides and remove affected leaves.")
        elif "rot" in predicted_class.lower():
            st.write("- Avoid overwatering and improve soil drainage.")
        elif "rust" in predicted_class.lower():
            st.write("- Apply sulfur or neem oil spray.")
        elif "spot" in predicted_class.lower():
            st.write("- Use clean seeds and apply protective fungicides.")
        else:
            st.write("- Consult a local agricultural expert for targeted treatment.")

st.write("---")
st.caption("Built with  using TensorFlow & Streamlit")

