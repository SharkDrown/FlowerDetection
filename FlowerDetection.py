import streamlit as st
import tensorflow as tf
from PIL import Image
import numpy as np
from tensorflow.keras.applications.resnet50 import preprocess_input
st.set_page_config(page_title="Flower Recognition")

st.title("Ứng dụng Nhận diện Hoa")
st.write("Tải ảnh hoa Hồng, hoa Ly hoặc hoa Cúc để hệ thống nhận diện.")
@st.cache_resource
def load_my_model():
    return tf.keras.models.load_model('best_flower_model.h5')

model = load_my_model()
class_names = ['Daisy (Cúc)', 'Lily (Ly)', 'Rose (Hồng)']

uploaded_file = st.file_uploader("Chọn một tấm ảnh...", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    image = Image.open(uploaded_file)
    st.image(image, caption='Ảnh bạn đã tải lên', use_container_width=True)
    st.write("Đang phân tích...")
    img_resized = image.resize((224, 224))
    img_array = np.array(img_resized)
    if img_array.shape[-1] == 4:
        img_array = img_array[:,:,:3]
        
    img_batch = np.expand_dims(img_array, axis=0).astype('float32')
    img_preprocessed = preprocess_input(img_batch)
    predictions = model.predict(img_preprocessed)
    score = predictions[0]
    result_idx = np.argmax(score)
    confidence = score[result_idx] * 100
    st.subheader(f"Kết quả: **{class_names[result_idx]}**")
    st.progress(int(confidence))
    st.write(f"Độ tin cậy: **{confidence:.2f}%**")
    
    if confidence < 60:
        st.warning("Độ tin cậy hơi thấp, nhóm hãy thử góc chụp rõ hơn nhé!")