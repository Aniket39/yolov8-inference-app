import streamlit as st
import tempfile
import cv2
import os

from inference import YOLOInference
from visualize import draw_boxes

# Page config
st.set_page_config(page_title="YOLOv8 Inference App", layout="centered")
st.title("YOLOv8 Image Inference")

# Load model once
model = YOLOInference("weights/best.pt")

# Inference controls
conf = st.slider("Confidence Threshold", 0.1, 1.0, 0.4)
iou = st.slider("IoU Threshold", 0.1, 1.0, 0.5)
max_dets = st.slider("Max Detections", 1, 300, 100)

# Upload image
uploaded_file = st.file_uploader(
    "Upload an image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:
    # ---- IMPORTANT FIX: preserve file extension ----
    file_ext = os.path.splitext(uploaded_file.name)[1]

    with tempfile.NamedTemporaryFile(delete=False, suffix=file_ext) as tmp:
        tmp.write(uploaded_file.read())
        image_path = tmp.name

    # Run inference
    results = model.predict(
        image_path=image_path,
        conf=conf,
        iou=iou,
        max_dets=max_dets
    )

    # Draw bounding boxes
    output_img = draw_boxes(results)
    output_img = cv2.cvtColor(output_img, cv2.COLOR_BGR2RGB)

    # Display result
    st.image(
        output_img,
        caption="Detection Result",
        use_column_width=True
    )
