import streamlit as st
import numpy as np
from PIL import Image
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import img_to_array

# -----------------------------
# 1. CONFIGURATION
# -----------------------------

IMG_HEIGHT = 224  # <-- Change if your training image size is different
IMG_WIDTH = 224   # <-- Change if needed

CLASS_NAMES = ["dyed resection margins",
    "esophagitis",
    "normal",
    "polyps",
    "ulcerative colitis", 
]

MODEL_PATH = "deepcnn_vgg19_best.h5"   # your model file name


# -----------------------------
# 2. LOAD MODEL
# -----------------------------
@st.cache_resource
def load_trained_model():
    return load_model(MODEL_PATH)

model = load_trained_model()


# -----------------------------
# 3. PREPROCESS IMAGE
# -----------------------------
def preprocess_image(image: Image.Image):
    image = image.convert("RGB")
    image = image.resize((IMG_WIDTH, IMG_HEIGHT))
    img_array = img_to_array(image)
    img_array = img_array / 255.0     # if you used rescale=1./255 during training
    img_array = np.expand_dims(img_array, axis=0)
    return img_array


# -----------------------------
# 4. STREAMLIT UI
# -----------------------------
st.title("Gastric Endoscopy Image Classifier")
st.write("Upload an endoscopic image to classify \n(normal / polyps / ulcerative colitis / dyed resection margins / esophagitis)")

file = st.file_uploader("Upload Image", type=["jpg", "jpeg", "png"])

if file is not None:
    image = Image.open(file)
    st.image(image, caption="Uploaded Image", use_container_width=True)

    if st.button("Predict"):
        with st.spinner("Predicting..."):
            processed_img = preprocess_image(image)
            preds = model.predict(processed_img)

        predicted_idx = np.argmax(preds[0])
        prediction = CLASS_NAMES[predicted_idx]
        confidence = float(np.max(preds[0])) * 100

        st.success(f"Prediction: **{prediction}**")
        st.write(f"Confidence: **{confidence:.2f}%**")
