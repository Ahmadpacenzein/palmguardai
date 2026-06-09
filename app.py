import streamlit as st
from ultralytics import YOLO
from PIL import Image
import tempfile
import os

st.set_page_config(
page_title="PalmGuard AI",
page_icon="",
layout="wide"
)

st.markdown("""

<style>
.stApp{
    background:#0d0e10;
}

.block-container{
    max-width:1400px;
    padding-top:2rem;
}

.title{
    font-size:48px;
    font-weight:700;
    color:#54e98a;
}

.subtitle{
    color:#a0a0a0;
    font-size:18px;
}

.card{
    background:#17191d;
    border:1px solid rgba(255,255,255,.08);
    border-radius:16px;
    padding:20px;
    text-align:center;
}

.result{
    background:#17191d;
    border:1px solid #54e98a;
    border-radius:16px;
    padding:20px;
}

.metric-title{
    color:#9ca3af;
    font-size:13px;
}

.metric-value{
    color:#54e98a;
    font-size:26px;
    font-weight:700;
}
</style>

""", unsafe_allow_html=True)

@st.cache_resource
def load_model():
    model_path = "best.pt"
    
    if not os.path.exists(model_path):
        st.info("📥 Mengunduh model YOLOv8m-cls untuk pertama kali. Tunggu sebentar...")
        model = YOLO("yolov8m-cls.pt")
        model.save(model_path)
        st.success("✅ Model berhasil diunduh!")
        return model
    
    return YOLO(model_path)

model = load_model()

# Initialize session state
if 'diagnosis_result' not in st.session_state:
    st.session_state.diagnosis_result = None
if 'diagnosis_image' not in st.session_state:
    st.session_state.diagnosis_image = None

def perform_prediction(image_path_or_file):
    """Fungsi untuk melakukan prediksi pada gambar"""
    try:
        if isinstance(image_path_or_file, str):
            # Jika path string
            results = model.predict(source=image_path_or_file, verbose=False)
            img = Image.open(image_path_or_file)
        else:
            # Jika file upload
            img = Image.open(image_path_or_file)
            with tempfile.NamedTemporaryFile(delete=False, suffix=".jpg") as tmp:
                img.save(tmp.name)
                results = model.predict(source=tmp.name, verbose=False)
                os.remove(tmp.name)
        
        probs = results[0].probs
        class_id = probs.top1
        confidence = float(probs.top1conf)
        class_name = model.names[class_id]
        
        return {
            'class_name': class_name,
            'confidence': confidence,
            'image': img
        }
    except Exception as e:
        return None

recommendation = {
"Dryness":
"Tingkatkan irigasi dan monitoring kelembaban tanah.",
"Fungal disease":
"Lakukan aplikasi fungisida dan isolasi area terinfeksi.",
"Magnesium Deficiency":
"Tambahkan pupuk magnesium dan evaluasi unsur hara tanah.",
"Scale insect":
"Lakukan pengendalian hama menggunakan insektisida yang sesuai."
}

st.markdown(
'<div class="title"> PalmGuard AI</div>',
unsafe_allow_html=True
)

st.markdown(
'<div class="subtitle">Oil Palm Disease Detector</div>',
unsafe_allow_html=True
)

st.write("")

c1, c2, c3 = st.columns(3)

with c1:
    st.markdown(""" <div class="card"> <div class="metric-title">KAPASITAS DETEKSI</div> <div class="metric-value">4 Penyakit</div> </div>
""", unsafe_allow_html=True)

with c2:
    st.markdown(""" <div class="card"> <div class="metric-title">MODEL</div> <div class="metric-value">YOLOv8m-cls</div> </div>
""", unsafe_allow_html=True)

with c3:
    st.markdown(""" <div class="card"> <div class="metric-title">AKURASI</div> <div class="metric-value">77.78%</div> </div>
""", unsafe_allow_html=True)

st.write("")

left, right = st.columns(2)

with left:
    st.subheader(" Pilih Sumber Gambar")
    
    tab1, tab2, tab3 = st.tabs([" Upload", " Kamera", " Contoh"])
    
    with tab1:
        uploaded_file = st.file_uploader(
            "Upload Gambar Daun Sawit",
            type=["jpg", "jpeg", "png"]
        )
        
        if uploaded_file:
            result = perform_prediction(uploaded_file)
            if result:
                st.session_state.diagnosis_result = result
    
    with tab2:
        camera_image = st.camera_input("Ambil foto dari kamera")
        
        if camera_image:
            result = perform_prediction(camera_image)
            if result:
                st.session_state.diagnosis_result = result
    
    with tab3:
        st.subheader("Contoh Sample Daun")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.image("assets/sample/img_015678.jpg", use_container_width=True)
            if st.button("Gunakan foto pertama"):
                result = perform_prediction("assets/sample/img_015678.jpg")
                if result:
                    st.session_state.diagnosis_result = result
        
        with col2:
            st.image("assets/sample/IMG_876591.jpg", use_container_width=True)
            if st.button("Gunakan foto kedua"):
                result = perform_prediction("assets/sample/IMG_876591.jpg")
                if result:
                    st.session_state.diagnosis_result = result

with right:
    st.subheader(" Hasil Diagnosis")
    
    if st.session_state.diagnosis_result:
        result = st.session_state.diagnosis_result
        class_name = result['class_name']
        confidence = result['confidence']
        img = result['image']
        
        # Tampilkan gambar
        st.image(img, use_container_width=True, caption="Gambar Diagnosis")
        
        st.divider()
        
        # Hasil diagnosis
        st.success(f"✅ Hasil Diagnosis: **{class_name}**")
        
        # Progress bar
        st.progress(confidence, text=f"Confidence: {confidence*100:.2f}%")
        
        # Rekomendasi
        st.subheader("💡 Rekomendasi")
        st.write(recommendation.get(class_name, "-"))
        
    else:
        st.info("👆 Upload gambar atau pilih contoh di sebelah kiri untuk melihat hasil diagnosis")
st.write("")
st.write("")
st.caption("PalmGuard AI © 2026")
