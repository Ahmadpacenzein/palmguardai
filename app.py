import streamlit as st
from ultralytics import YOLO
from transformers import CLIPProcessor, CLIPModel
from PIL import Image
import torch
import io
import tempfile
import time
import os
import traceback
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent


def app_path(path):
    path = Path(path)
    if path.is_absolute():
        return path
    return BASE_DIR / path

st.set_page_config(
    page_title="PalmGuard AI",
    page_icon="🌴",
    layout="wide",
    initial_sidebar_state="collapsed"
)

st.markdown("""
<style>

#MainMenu{
    visibility:hidden;
}

header{
    visibility:hidden;
}

footer{
    visibility:hidden;
}

.stApp{
    background:linear-gradient(180deg,#0b0d11,#151b22);
}

.block-container{
    max-width:1400px;
    padding-top:1.8rem;
}

.title{
    font-size:50px;
    font-weight:700;
    color:#57e389;
}

.subtitle{
    color:#9ca3af;
    font-size:18px;
}

.card{
    background:rgba(28,33,41,.75);
    border:1px solid rgba(255,255,255,.08);
    border-radius:18px;
    padding:18px;
    backdrop-filter:blur(14px);
}

.result-card{
    background:rgba(28,33,41,.82);
    border:1px solid #57e389;
    border-radius:18px;
    padding:22px;
}

.metric-title{
    color:#9ca3af;
    font-size:13px;
}

.metric-value{
    color:#57e389;
    font-size:27px;
    font-weight:bold;
}

.info-title{
    font-size:20px;
    font-weight:600;
    color:white;
}

hr{
    border-color:#313844;
}

</style>
""", unsafe_allow_html=True)


@st.cache_resource
def load_yolo():
    model_path = BASE_DIR / "best.pt"
    if not model_path.exists():
        raise FileNotFoundError(f"YOLO model not found: {model_path}")
    return YOLO(str(model_path))


@st.cache_resource
def load_clip():

    model = CLIPModel.from_pretrained(
        "openai/clip-vit-base-patch32"
    )

    processor = CLIPProcessor.from_pretrained(
        "openai/clip-vit-base-patch32"
    )

    return model, processor


recommendation = {

    "Dryness":
    "Tingkatkan irigasi dan lakukan monitoring kelembaban tanah secara berkala.",

    "Fungal disease":
    "Lakukan aplikasi fungisida dan isolasi tanaman yang terinfeksi.",

    "Magnesium Deficiency":
    "Tambahkan pupuk Magnesium sesuai dosis dan evaluasi unsur hara tanah.",

    "Scale insect":
    "Lakukan pengendalian hama menggunakan insektisida yang sesuai."
}


if "diagnosis" not in st.session_state:
    st.session_state.diagnosis = None


def confidence_level(score):

    if score >= 0.90:
        return "HIGH"

    elif score >= 0.70:
        return "MEDIUM"

    return "LOW"


def validate_input(image):
    clip_model, clip_processor = load_clip()

    labels = [

        "oil palm leaf",

        "oil palm tree",

        "green palm leaf",

        "banana leaf",

        "paper",

        "cat",

        "dog",

        "person",

        "car",

        "laptop"

    ]

    inputs = clip_processor(

        text=labels,

        images=image,

        return_tensors="pt",

        padding=True

    )

    outputs = clip_model(**inputs)

    probs = outputs.logits_per_image.softmax(dim=1)

    index = probs.argmax().item()

    label = labels[index]

    score = float(probs[0][index])

    valid = "palm" in label

    return valid, label, score


def predict_image(source):
    yolo_model = load_yolo()

    start = time.time()

    if isinstance(source, str):

        source_path = app_path(source)

        image = Image.open(source_path).convert("RGB")

        valid, clip_label, clip_score = validate_input(image)

        if not valid:

            return {

                "status":"invalid",

                "clip_label":clip_label,

                "clip_score":clip_score

            }

        results = yolo_model.predict(

            str(source_path),

            verbose=False

        )

    else:

        if hasattr(source, "getvalue"):
            image_bytes = io.BytesIO(source.getvalue())
            image = Image.open(image_bytes).convert("RGB")
        else:
            if hasattr(source, "seek"):
                source.seek(0)
            image = Image.open(source).convert("RGB")

        valid, clip_label, clip_score = validate_input(image)

        if not valid:

            return {

                "status":"invalid",

                "clip_label":clip_label,

                "clip_score":clip_score

            }

        tmp_fd, tmp_name = tempfile.mkstemp(suffix=".jpg")
        os.close(tmp_fd)

        try:
            image.save(tmp_name, format="JPEG")

            results = yolo_model.predict(

                tmp_name,

                verbose=False

            )
        finally:
            if tmp_name and os.path.exists(tmp_name):
                os.remove(tmp_name)

    probs = results[0].probs

    class_id = probs.top1

    confidence = float(

        probs.top1conf

    )

    elapsed = round(

        time.time() - start,

        3

    )

    return {

        "status":"success",

        "image":image,

        "class_name":yolo_model.names[class_id],

        "confidence":confidence,

        "reliability":confidence_level(confidence),

        "clip_label":clip_label,

        "clip_score":clip_score,

        "inference":elapsed

    }


def run_diagnosis(source):
    try:
        st.session_state.diagnosis = predict_image(source)
    except Exception as exc:
        st.session_state.diagnosis = None
        st.error(f"Diagnosis failed: {exc}")
        with st.expander("Error detail"):
            st.code(traceback.format_exc())


st.markdown("""
<div class="title">🌴 PalmGuard AI</div>
<div class="subtitle">
Smart Oil Palm Disease Detection Using Artificial Intelligence
</div>
""", unsafe_allow_html=True)

st.write("")

m1, m2, m3, m4 = st.columns(4)

with m1:

    st.markdown("""
    <div class="card">
    <div class="metric-title">MODEL</div>
    <div class="metric-value">YOLOv8m</div>
    </div>
    """, unsafe_allow_html=True)

with m2:

    st.markdown("""
    <div class="card">
    <div class="metric-title">ACCURACY</div>
    <div class="metric-value">77.78%</div>
    </div>
    """, unsafe_allow_html=True)

with m3:

    st.markdown("""
    <div class="card">
    <div class="metric-title">DISEASES</div>
    <div class="metric-value">4 Classes</div>
    </div>
    """, unsafe_allow_html=True)

with m4:

    st.markdown("""
    <div class="card">
    <div class="metric-title">INPUT VALIDATION</div>
    <div class="metric-value">CLIP AI</div>
    </div>
    """, unsafe_allow_html=True)

st.write("")

left, right = st.columns([1, 1.15])

with left:

    st.markdown("## 📤 Input Image")

    tab1, tab2, tab3 = st.tabs([
        "📁 Upload",
        "📸 Camera",
        "🖼 Sample"
    ])

    with tab1:

        uploaded = st.file_uploader(
            "Upload Oil Palm Leaf",
            type=["jpg", "jpeg", "png"]
        )

        if uploaded:

            with st.spinner("AI sedang menganalisis gambar..."):

                run_diagnosis(uploaded)

    with tab2:

        camera = st.camera_input(
            "Capture Image"
        )

        if camera:

            with st.spinner("AI sedang menganalisis gambar..."):

                run_diagnosis(camera)

    with tab3:

        st.markdown("### Sample Images")

        c1, c2 = st.columns(2)

        with c1:

            st.image(
                "assets/sample/img_015678.jpg",
                use_container_width=True
            )

            if st.button(
                "Use Sample 1",
                use_container_width=True
            ):

                with st.spinner("AI sedang menganalisis gambar..."):

                    run_diagnosis(
                        "assets/sample/img_015678.jpg"
                    )

        with c2:

            st.image(
                "assets/sample/IMG_876591.jpg",
                use_container_width=True
            )

            if st.button(
                "Use Sample 2",
                use_container_width=True
            ):

                with st.spinner("AI sedang menganalisis gambar..."):

                    run_diagnosis(
                        "assets/sample/IMG_876591.jpg"
                    )

    st.write("")

    st.markdown("""
    <div class="card">

    <div class="info-title">
    📋 Supported Detection
    </div>

    <br>

    ✅ Dryness (Kekeringan)

    <br><br>

    ✅ Fungal disease (Penyakit jamur)

    <br><br>

    ✅ Magnesium Deficiency (Kekurangan magnesium)

    <br><br>

    ✅ Scale insect (Hama kutu sisik)

    </div>
    """, unsafe_allow_html=True)

with right:

    st.markdown("## 🩺 AI Diagnosis Result")

    if st.session_state.diagnosis is None:

        st.info(
            "Silakan upload gambar, gunakan kamera, atau pilih sample untuk memulai diagnosis."
        )

    else:

        result = st.session_state.diagnosis

        if result["status"] == "invalid":

            st.error("❌ Input Ditolak")

            st.markdown(
                f"""
**Objek Terdeteksi :**

{result["clip_label"]}

**Confidence :**

{result["clip_score"]*100:.2f}%

Silakan upload gambar daun kelapa sawit.
"""
            )

        else:

            image = result["image"]

            st.image(
                image,
                use_container_width=True
            )

            st.write("")

            st.markdown("""
<div class="result-card">
""", unsafe_allow_html=True)

            st.success(
                f"Hasil Diagnosis : {result['class_name']}"
            )

            st.progress(result["confidence"])

            st.write(
                f"Confidence : {result['confidence']*100:.2f}%"
            )

            if result["confidence"] < 0.50:

                st.warning(
                    "Model kurang yakin terhadap hasil prediksi. Gunakan gambar daun yang lebih jelas."
                )

            st.write("")

            c1, c2 = st.columns(2)

            with c1:

                st.metric(
                    "Reliability",
                    result["reliability"]
                )

            with c2:

                st.metric(
                    "Inference",
                    f"{result['inference']} sec"
                )

            st.divider()

            st.subheader("🌿 Input Validation")

            st.success(
                f"Palm Leaf Detected ({result['clip_score']*100:.2f}%)"
            )

            st.divider()

            st.subheader("💡 Recommendation")

            st.write(
                recommendation[
                    result["class_name"]
                ]
            )

            st.divider()

            st.subheader("ℹ Model Information")

            info1, info2 = st.columns(2)

            with info1:

                st.metric(
                    "Model",
                    "YOLOv8m-cls"
                )

                st.metric(
                    "Accuracy",
                    "77.78%"
                )

            with info2:

                st.metric(
                    "Validation",
                    "CLIP AI"
                )

                st.metric(
                    "Classes",
                    "4"
                )

            st.markdown(
                "</div>",
                unsafe_allow_html=True
            )
            st.write("")
st.write("")

st.markdown("---")

st.caption(
    "PalmGuard AI © 2026 | Intelligent Oil Palm Disease Detection System"
)
