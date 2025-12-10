import streamlit as st
import tensorflow as tf
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
import numpy as np
from PIL import Image

#Page Configuration
st.set_page_config(page_title="Potato Disease Classifier using Lightweight Custom CNN", layout="centered")

#Load the trained model
# @st.cache_resource
def load_trained_model():
    model = load_model('model/my_model.h5')  
    return model

model = load_trained_model()

#Class labels (change if yours differ)
class_names = ['Potato___Early_blight', 'Potato___Late_blight', 'Potato___healthy']

#Title and instructions
st.title("Potato Disease Classifier using Lightweight Custom CNN")
st.markdown("""
Upload an image of a potato leaf, and the model will predict whether it's healthy or has early or late blight.
""")

#Upload image of the leaf
uploaded_file = st.file_uploader("Choose an image...", type=["jpg", "png", "jpeg"])

#Define image size used during training
IMAGE_SIZE = 256  

def preprocess_image(img):
    img = img.resize((IMAGE_SIZE, IMAGE_SIZE))
    img_array = image.img_to_array(img)
    img_array = img_array / 255.0  # Normalize if you used Rescaling
    img_array = np.expand_dims(img_array, axis=0)
    return img_array

if uploaded_file is not None:
    img = Image.open(uploaded_file)
    # st.image(img, caption='Uploaded Image', use_column_width=True)
    col1, col2, col3 = st.columns([1,2,1])  # Narrow middle column for compact display
    with col2:
        st.image(img, caption='Uploaded Image', width=250)


    if st.button('Predict'):
        with st.spinner('Analyzing...'):
            img_array = preprocess_image(img)
            prediction = model.predict(img_array)
            predicted_class = class_names[np.argmax(prediction)]
            # confidence = np.max(prediction) * 100
            # confidence = round(100*(np.max(prediction[0])),2)

            st.success(f"**Prediction:** {predicted_class}")
            # st.info(f"**Confidence:** {confidence:.2f}%")
