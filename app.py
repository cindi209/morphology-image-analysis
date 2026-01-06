import streamlit as st
import cv2
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt

# ================== KONFIGURASI PAGE ==================
st.set_page_config(
    page_title="Morphology Image Analysis",
    page_icon="🧬",
    layout="wide"
)

st.markdown("""
<h1 style="text-align:center;">🧬 Morphological Image Analysis</h1>
<p style="text-align:center; color:gray;">
Analisis citra dengan Dilasi, Erosi, Opening, dan Closing
</p>
<hr>
""", unsafe_allow_html=True)

# ================== FUNGSI ==================
def morphology_process(image, operation, kernel_size, iteration):
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    _, binary = cv2.threshold(gray, 127, 255, cv2.THRESH_BINARY)

    kernel = cv2.getStructuringElement(
        cv2.MORPH_RECT, (kernel_size, kernel_size)
    )

    if operation == "Dilasi":
        result = cv2.dilate(binary, kernel, iterations=iteration)
    elif operation == "Erosi":
        result = cv2.erode(binary, kernel, iterations=iteration)
    elif operation == "Opening":
        result = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)
    elif operation == "Closing":
        result = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)
    else:
        result = binary

    return gray, binary, result


def show_histogram(image, title):
    fig, ax = plt.subplots()
    ax.hist(image.ravel(), bins=256, range=(0, 256))
    ax.set_title(title)
    ax.set_xlabel("Intensity")
    ax.set_ylabel("Frequency")
    st.pyplot(fig)


# ================== UPLOAD IMAGE ==================
uploaded_file = st.file_uploader(
    "📤 Upload Gambar",
    type=["jpg", "png", "bmp"]
)

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")
    image_np = np.array(image)

    # ================== SIDEBAR ==================
    with st.sidebar:
        st.header("🔧 Pengaturan Morfologi")

        operation = st.radio(
            "Pilih Operasi",
            ["Dilasi", "Erosi", "Opening", "Closing"]
        )

        kernel_size = st.slider(
            "Ukuran Kernel (Ganjil)",
            min_value=3, max_value=31, step=2, value=5
        )

        iteration = st.slider(
            "Iterasi",
            min_value=1, max_value=5, value=1
        )

        show_hist = st.checkbox("Tampilkan Histogram", value=True)

    gray, binary, result = morphology_process(
        image_np, operation, kernel_size, iteration
    )

    # ================== VISUALISASI CITRA ==================
    st.subheader("📷 Visualisasi Citra")

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.caption("Original")
        st.image(image_np, use_container_width=True)

    with col2:
        st.caption("Grayscale")
        st.image(gray, use_container_width=True)

    with col3:
        st.caption("Binary")
        st.image(binary, use_container_width=True)

    with col4:
        st.caption(f"Hasil {operation}")
        st.image(result, use_container_width=True)

    # ================== HISTOGRAM ==================
    if show_hist:
        st.subheader("📊 Histogram Intensitas")

        h1, h2, h3 = st.columns(3)

        with h1:
            show_histogram(gray, "Histogram Grayscale")

        with h2:
            show_histogram(binary, "Histogram Binary")

        with h3:
            show_histogram(result, f"Histogram {operation}")

else:
    st.info("⬆️ Silakan upload gambar untuk memulai analisis.")
