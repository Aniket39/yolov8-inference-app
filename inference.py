from ultralytics import YOLO
import torch


class YOLOInference:
    def __init__(self, model_path, device=None):
        """
        Load YOLOv8 model

        Args:
            model_path (str): path to best.pt
            device (str): 'cpu', 'cuda', or None (auto)
        """
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = YOLO(model_path)
        self.model.to(self.device)

    def predict(
        self,
        image_path,
        conf=0.4,
        iou=0.5,
        imgsz=768,
        max_dets=100,
        half=False,
        classes=None
    ):
        """
        Run inference on a single image

        Args:
            image_path (str): input image path
            conf (float): confidence threshold
            iou (float): IoU threshold
            imgsz (int): inference image size
            max_dets (int): max detections
            half (bool): FP16 inference (GPU only)
            classes (list[int] | None): filter class IDs
        """

        # FP16 safety
        if half and self.device == "cpu":
            half = False

        results = self.model.predict(
            source=image_path,
            conf=conf,
            iou=iou,
            imgsz=imgsz,
            max_det=max_dets,
            device=self.device,
            half=half,
            classes=classes,
            verbose=False
        )

        return results
