from ultralytics import YOLO
import logging

logger = logging.getLogger(__name__)

class WasteDetectionModel:
    def __init__(self, model_path: str = "yolov8n.pt"):
        """ Initialize the YOLOv8 model. """
        self.model_path = model_path
        self._load_model()
    
    def _load_model(self):
        logger.info(f"Loading YOLOv8 model from {self.model_path}")
        try:
            self.model = YOLO(self.model_path)
            logger.info("Model loaded successfully.")
        except Exception as e:
            logger.error(f"Failed to load model: {e}")
            raise
    
    def predict(self, frame, conf=0.5):
        """ Run inference on a single frame. """
        results = self.model(frame, conf=conf, verbose=False)
        return results

    def track(self, frame, conf=0.5, persist=True, tracker="botsort.yaml"):
        """ Run detection and object tracking. """
        results = self.model.track(frame, conf=conf, persist=persist, tracker=tracker, verbose=False)
        return results
