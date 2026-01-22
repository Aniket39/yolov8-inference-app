from inference import YOLOInference
from visualize import draw_boxes

# Load model
model = YOLOInference("weights/best.pt")

# Run inference
results = model.predict(
    image_path="sample_images/test1.jpg",
    conf=0.4,
    iou=0.5,
    max_dets=100
)

# Draw and save output
draw_boxes(results, save_path="outputs/output.jpg")

print("Inference completed successfully")
