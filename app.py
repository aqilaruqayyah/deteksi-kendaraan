"""
Deteksi Kendaraan (bus, car, motorcycle, truck) dengan YOLOv8 + Streamlit
Praktikum Visi Komputer
"""
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image, ImageOps
from ultralytics import YOLO

MODEL_PATH = Path(__file__).parent / "best.pt"

# Nama kelas sesuai data.yaml dataset -> label Indonesia
LABEL_ID = {
    "bus": "Bus",
    "car": "Mobil",
    "motorcycle": "Motor",
    "truck": "Truk",
}

st.set_page_config(page_title="Deteksi Kendaraan", page_icon="🚗", layout="wide")


@st.cache_resource(show_spinner="Memuat model YOLOv8...")
def load_model() -> YOLO:
    if not MODEL_PATH.exists():
        st.error(
            f"File model tidak ditemukan: {MODEL_PATH.name}. "
            "Letakkan best.pt di folder yang sama dengan app.py."
        )
        st.stop()
    return YOLO(str(MODEL_PATH))


def detect(
    model: YOLO,
    image: Image.Image,
    conf: float,
    iou: float,
    imgsz: int,
):
    """Jalankan deteksi, kembalikan (gambar hasil RGB, DataFrame deteksi)."""
    result = model.predict(
        np.array(image),
        conf=conf,
        iou=iou,
        imgsz=imgsz,
        verbose=False,
    )[0]
    annotated = Image.fromarray(result.plot()[:, :, ::-1])  # BGR -> RGB

    rows = []
    for box in result.boxes:
        name = model.names[int(box.cls)]
        x1, y1, x2, y2 = [int(v) for v in box.xyxy[0].tolist()]
        rows.append(
            {
                "Kelas": LABEL_ID.get(name, name),
                "Confidence": round(float(box.conf), 3),
                "x1": x1,
                "y1": y1,
                "x2": x2,
                "y2": y2,
            }
        )

    return annotated, pd.DataFrame(
        rows,
        columns=["Kelas", "Confidence", "x1", "y1", "x2", "y2"],
    )


# ---------------------------- UI ----------------------------
# Styling tampilan saja; alur upload, prediksi, dan perhitungan tetap sama.
st.markdown(
    """
<style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&display=swap');

    html, body, [class*="css"] {
        font-family: 'DM Sans', sans-serif;
    }
    .stApp {
        background:
            radial-gradient(circle at 8% 0%, rgba(37, 99, 235, 0.09), transparent 27%),
            radial-gradient(circle at 95% 8%, rgba(14, 165, 233, 0.08), transparent 25%);
    }
    .block-container {
        padding-top: 2.2rem;
        padding-bottom: 3rem;
        max-width: 1250px;
    }
    .hero {
        padding: 1.7rem 1.9rem;
        border-radius: 22px;
        background: linear-gradient(120deg, #102a43 0%, #174c75 58%, #087e8b 100%);
        color: white;
        margin-bottom: 1.5rem;
        box-shadow: 0 12px 30px rgba(16, 42, 67, 0.16);
    }
    .hero-eyebrow {
        color: #b9e6f2;
        font-size: .78rem;
        font-weight: 700;
        letter-spacing: .13em;
        text-transform: uppercase;
        margin-bottom: .45rem;
    }
    .hero h1 {
        color: white;
        font-size: clamp(1.8rem, 4vw, 2.65rem);
        font-weight: 800;
        margin: 0;
        line-height: 1.15;
    }
    .hero p {
        color: #e1f2f7;
        margin: .65rem 0 0 0;
        font-size: 1rem;
    }
    div[data-testid="stSidebar"] {
        background: #f2f7fb;
        border-right: 1px solid rgba(100, 116, 139, .15);
    }
    div[data-testid="stFileUploader"] {
        border: 1.5px dashed #7aa9c5;
        border-radius: 16px;
        padding: .55rem;
        background: rgba(239, 248, 252, .72);
    }
    div[data-testid="stMetric"] {
        background: white;
        border: 1px solid #e5edf3;
        padding: 1rem 1.05rem;
        border-radius: 15px;
        box-shadow: 0 4px 14px rgba(15, 45, 70, .045);
    }
    div[data-testid="stMetricLabel"] {
        color: #526779;
        font-weight: 600;
    }
    div[data-testid="stMetricValue"] {
        color: #123b59;
        font-weight: 800;
    }
    .section-heading {
        color: #163b56;
        font-size: 1.25rem;
        font-weight: 800;
        margin: .35rem 0 .9rem 0;
    }
    .image-panel {
        background: white;
        border: 1px solid #e5edf3;
        border-radius: 17px;
        padding: 1rem;
        box-shadow: 0 5px 18px rgba(15, 45, 70, .045);
        margin-bottom: .6rem;
    }
    .image-panel-title {
        color: #244b66;
        font-weight: 700;
        margin-bottom: .65rem;
    }
    div[data-testid="stDataFrame"] {
        border: 1px solid #e5edf3;
        border-radius: 12px;
        overflow: hidden;
    }
    hr {
        border-color: rgba(100, 116, 139, .18);
    }
</style>

<div class="hero">
    <div class="hero-eyebrow">Praktikum Visi Komputer · YOLOv8</div>
    <h1>🚗 Vehicle Detection</h1>
    <p>Sistem deteksi kendaraan untuk mengenali bus, mobil, motor, dan truk pada gambar.</p>
</div>
""",
    unsafe_allow_html=True,
)

with st.sidebar:
    st.markdown("## ⚙️ Pengaturan Deteksi")
    st.caption("Atur tingkat keyakinan, penyaringan kotak, dan ukuran inferensi.")

    conf = st.slider(
        "Confidence threshold",
        0.05,
        0.95,
        0.25,
        0.05,
        help="Semakin tinggi, semakin sedikit tetapi semakin yakin deteksinya.",
    )

    iou = st.slider(
        "IoU threshold (NMS)",
        0.1,
        0.9,
        0.45,
        0.05,
        help="Mengatur penggabungan kotak yang saling tumpang tindih.",
    )

    imgsz = st.select_slider(
        "Ukuran inferensi",
        options=[320, 416, 512, 640, 832, 1024],
        value=640,
        help=(
            "Mengatur resolusi gambar saat proses deteksi. "
            "Ukuran lebih besar dapat menangkap detail lebih baik, "
            "tetapi membutuhkan komputasi lebih banyak."
        ),
    )

    st.markdown("---")
    st.markdown("**🚘 Kelas kendaraan**")
    st.markdown("Bus · Mobil · Motor · Truk")
    st.markdown("---")
    st.markdown("**🧠 Model**")
    st.markdown("YOLOv8 · Transfer learning dari COCO")
    st.caption("Unggah gambar untuk memulai proses deteksi.")

model = load_model()

st.markdown(
    '<div class="section-heading">📤 Upload Gambar</div>',
    unsafe_allow_html=True,
)
uploaded = st.file_uploader(
    "Pilih gambar kendaraan (JPG / PNG)",
    type=["jpg", "jpeg", "png"],
)

if uploaded is None:
    st.info("Silakan upload gambar yang berisi kendaraan untuk memulai deteksi.")
    st.stop()

image = ImageOps.exif_transpose(Image.open(uploaded)).convert("RGB")

with st.spinner("Mendeteksi kendaraan..."):
    annotated, df = detect(model, image, conf, iou, imgsz)

# Gambar asli & hasil berdampingan
st.markdown(
    '<div class="section-heading">🖼️ Hasil Visualisasi</div>',
    unsafe_allow_html=True,
)
col1, col2 = st.columns(2, gap="large")

with col1:
    st.markdown(
        '<div class="image-panel"><div class="image-panel-title">📷 Gambar Asli</div>',
        unsafe_allow_html=True,
    )
    st.image(image, use_container_width=True)
    st.markdown("</div>", unsafe_allow_html=True)

with col2:
    st.markdown(
        '<div class="image-panel"><div class="image-panel-title">🎯 Hasil Deteksi</div>',
        unsafe_allow_html=True,
    )
    st.image(annotated, use_container_width=True)
    st.markdown("</div>", unsafe_allow_html=True)

# Informasi hasil
st.markdown("---")
st.markdown(
    '<div class="section-heading">📊 Informasi Hasil Deteksi</div>',
    unsafe_allow_html=True,
)

if df.empty:
    st.warning(
        "Tidak ada kendaraan yang terdeteksi. "
        "Coba turunkan confidence threshold di sidebar."
    )
    st.stop()

counts = df["Kelas"].value_counts()
metric_cols = st.columns(5)
metric_cols[0].metric("Total Kendaraan", len(df))

for i, label in enumerate(LABEL_ID.values(), start=1):
    metric_cols[i].metric(label, int(counts.get(label, 0)))

left, right = st.columns([1, 1], gap="large")

with left:
    st.markdown("**📈 Jumlah Kendaraan per Kelas**")
    chart_df = pd.DataFrame(
        {"Jumlah": [int(counts.get(label, 0)) for label in LABEL_ID.values()]},
        index=list(LABEL_ID.values()),
    )
    st.bar_chart(chart_df)

with right:
    st.markdown("**📋 Detail Deteksi**")
    st.dataframe(
        df.sort_values("Confidence", ascending=False).reset_index(drop=True),
        use_container_width=True,
        height=300,
    )
    st.caption(f"Rata-rata confidence: {df['Confidence'].mean():.2f}")
