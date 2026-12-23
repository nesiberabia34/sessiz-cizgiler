import streamlit as st
import numpy as np
import tensorflow as tf
from PIL import Image

st.set_page_config(page_title="Sessiz Çizgiler", page_icon="🎨", layout="centered")

st.markdown(
    """
    <style>
    .stApp { background-color: #fdf6f9; }
    h1 { color: #5D0E2B; }
    </style>
    """,
    unsafe_allow_html=True,
)

st.title("🎨 Sessiz Çizgiler")
st.write(
    "Okul rehberlik servisleri için geliştirilmiş **ön tarama asistanı** prototipidir.  \n"
    "*Not: Bu sistem klinik teşhis aracı değildir; psikolog veya rehber öğretmenin yerine geçmez.*"
)

@st.cache_resource
def model_yukle():
    return tf.keras.models.load_model("sessiz_cizgiler_model.keras")

model = model_yukle()

yuklenen = st.file_uploader("Bir çocuk çizimi yükle (PNG / JPG)", type=["png", "jpg", "jpeg"])

if yuklenen is not None:
    goruntu = Image.open(yuklenen).convert("RGB")
    st.image(goruntu, caption="Yüklenen Çizim", use_container_width=True)

    if st.button("Analiz Et", type="primary", use_container_width=True):
        with st.spinner("Analiz ediliyor..."):
            img = goruntu.resize((224, 224))
            arr = np.expand_dims(np.array(img, dtype=np.float32), axis=0)
            uzgun = float(model.predict(arr, verbose=0)[0][0])
            mutlu = 1.0 - uzgun

        st.subheader("Duygu Olasılıkları")
        st.write(f"**Sadness (Üzgün):** %{uzgun*100:.1f}")
        st.progress(uzgun)
        st.write(f"**Happiness (Mutlu):** %{mutlu*100:.1f}")
        st.progress(mutlu)