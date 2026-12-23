import streamlit as st
import numpy as np
import tensorflow as tf
from PIL import Image
import random
import os

st.set_page_config(page_title="Sessiz Çizgiler", page_icon="🎨", layout="centered")



st.title("🎨 Sessiz Çizgiler")
st.write(
    "Okul rehberlik servisleri için geliştirilmiş **ön tarama asistanı** prototipidir.  \n"
    "*Not: Bu sistem klinik teşhis aracı değildir; psikolog veya rehber öğretmenin yerine geçmez.*"
)

@st.cache_resource
def model_yukle():
    return tf.keras.models.load_model("sessiz_cizgiler_model.keras")

model = model_yukle()

# Klasördeki örnek resimleri otomatik bul (uzantısı png/jpg/jpeg olanlar)
# Mutlu (-MH / -FH) ve Üzgün (-MS / -FS) dosyalarını ayrı ayrı listele
tum_resimler = [f for f in os.listdir(".") if f.lower().endswith((".png", ".jpg", ".jpeg"))]
mutlu_dosyalar = [f for f in tum_resimler if "h." in f.lower()]
uzgun_dosyalar = [f for f in tum_resimler if "s." in f.lower()]
tum_dosyalar = mutlu_dosyalar + uzgun_dosyalar

st.subheader("Çizim Seç veya Yükle")

col1, col2 = st.columns([2, 1])
with col1:
    yuklenen = st.file_uploader("Kendi çizimini yükle (PNG / JPG)", type=["png", "jpg", "jpeg"])
with col2:
    st.write("")
    st.write("")
    if st.button("🎲 Rastgele Örnek", use_container_width=True):
        if tum_dosyalar:
            # Bir mutlu bir üzgün sırayla ama rastgele seç
            sira = st.session_state.get("sira", "mutlu")
            if sira == "mutlu" and mutlu_dosyalar:
                st.session_state["secili_resim"] = random.choice(mutlu_dosyalar)
                st.session_state["sira"] = "uzgun"
            elif uzgun_dosyalar:
                st.session_state["secili_resim"] = random.choice(uzgun_dosyalar)
                st.session_state["sira"] = "mutlu"
            else:
                st.session_state["secili_resim"] = random.choice(tum_dosyalar)
        else:
            st.warning("Henüz repo içinde örnek resim bulunamadı.")

# Hangi resmin gösterileceğine karar ver
goruntu = None
baslik = ""

if yuklenen is not None:
    goruntu = Image.open(yuklenen).convert("RGB")
    baslik = "Yüklenen Çizim"
elif "secili_resim" in st.session_state and os.path.exists(st.session_state["secili_resim"]):
    goruntu = Image.open(st.session_state["secili_resim"]).convert("RGB")
    baslik = f"Örnek Çizim ({st.session_state['secili_resim']})"

if goruntu is not None:
    st.image(goruntu, caption=baslik, use_container_width=True)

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
