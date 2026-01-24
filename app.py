import streamlit as st
import tempfile
import cv2
import torch

from inference import YOLOInference
from visualize import draw_boxes


# --------------------------------------------------
# Page config
# --------------------------------------------------
st.set_page_config(
    page_title="YOLOv8 Image Inference",
    layout="centered"
)

st.title("YOLOv8 Image Inference")


# --------------------------------------------------
# Sidebar – Inference Controls
# --------------------------------------------------
st.sidebar.header("Inference Settings")

conf = st.sidebar.slider(
    "Confidence Threshold",
    min_value=0.1,
    max_value=1.0,
    value=0.4,
    step=0.05
)

iou = st.sidebar.slider(
    "IoU Threshold",
    min_value=0.1,
    max_value=1.0,
    value=0.5,
    step=0.05
)

imgsz = st.sidebar.selectbox(
    "Image Size",
    options=[640, 768, 896, 1024],
    index=1
)

max_dets = st.sidebar.slider(
    "Max Detections",
    min_value=1,
    max_value=300,
    value=100,
    step=10
)

device = st.sidebar.selectbox(
    "Device",
    options=["auto", "cuda", "cpu"],
    index=0
)

half = st.sidebar.checkbox(
    "Use FP16 (GPU only)",
    value=True
)


# --------------------------------------------------
# Load model (cached)
# --------------------------------------------------
@st.cache_resource
def load_model(device_choice):
    device_arg = None if device_choice == "auto" else device_choice
    return YOLOInference("weights/best.pt", device=device_arg)


model = load_model(device)


# --------------------------------------------------
# File upload
# --------------------------------------------------
uploaded_file = st.file_uploader(
    "Upload an image",
    type=["jpg", "jpeg", "png"]
)


# --------------------------------------------------
# Inference
# --------------------------------------------------
if uploaded_file is not None:
    with tempfile.NamedTemporaryFile(delete=False, suffix=".jpg") as tmp:
        tmp.write(uploaded_file.read())
        image_path = tmp.name

    with st.spinner("Running inference..."):
        results = model.predict(
            image_path=image_path,
            conf=conf,
            iou=iou,
            imgsz=imgsz,
            max_dets=max_dets,
            half=half
        )

    output_img = draw_boxes(results)
    output_img = cv2.cvtColor(output_img, cv2.COLOR_BGR2RGB)

    st.image(
        output_img,
        caption="Detection Result",
        width=700
    )
