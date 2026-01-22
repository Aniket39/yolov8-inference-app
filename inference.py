from ultralytics import YOLO

class YOLOInference:
    def __init__(self, model_path):
        """
        Load YOLOv8 model
        """
        self.model = YOLO(model_path)

    def predict(self, image_path, conf=0.4, iou=0.5, max_dets=100):
        """
        Run inference on a single image
        """
        results = self.model.predict(
            source=image_path,
            conf=conf,
            iou=iou,
            max_det=max_dets,
            verbose=False
        )
        return results
