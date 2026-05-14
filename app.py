import streamlit as st
import numpy as np
from tensorflow.keras.preprocessing import image
from tensorflow.keras.models import load_model

# Load model
model = load_model("maize_model.h5")

# Class labels (IMPORTANT: same order as training)
classes = ['Blight', 'Common_Rust', 'Gray_Leaf_Spot', 'Healthy']

# Recommendations
recommendations = {
    "Blight": "Use Mancozeb",
    "Common_Rust": "Use Propiconazole",
    "Gray_Leaf_Spot": "Use Chlorothalonil",
    "Healthy": "No pesticide needed"
}

# UI Title
st.title("🌽 Maize Leaf Disease Detection")

# Upload image
uploaded_file = st.file_uploader("Upload a leaf image", type=["jpg", "png", "jpeg"])

if uploaded_file is not None:
    # Show image
    img = image.load_img(uploaded_file, target_size=(224,224))
    st.image(img, caption="Uploaded Image", use_column_width=True)

    # Preprocess image
    img_array = image.img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0) / 255.0

    # Prediction
    prediction = model.predict(img_array)
    predicted_class = classes[np.argmax(prediction)]

    # Output
    st.subheader(f"🌿 Disease: {predicted_class}")
    st.subheader(f"💊 Recommendation: {recommendations[predicted_class]}")