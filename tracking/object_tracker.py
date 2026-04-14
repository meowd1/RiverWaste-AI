from models.waste_detection_model import WasteDetectionModel

class ObjectTracker:
    def __init__(self, model_path: str = "yolov8n.pt", tracker_type: str = "bytetrack.yaml"):
        self.model = WasteDetectionModel(model_path)
        self.tracker_type = tracker_type
        
    def track_objects(self, frame, conf=0.5):
        """
        Uses YOLOv8 built-in tracking (which uses ByteTrack or BoT-SORT).
        """
        results = self.model.track(frame, conf=conf, persist=True, tracker=self.tracker_type)
        
        detections = []
        if len(results) > 0 and results[0].boxes is not None:
            boxes = results[0].boxes
            for box in boxes:
                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                cls = int(box.cls[0].cpu().numpy())
                conf_val = float(box.conf[0].cpu().numpy())
                
                track_id = -1
                if box.id is not None:
                    track_id = int(box.id[0].cpu().numpy())
                
                detections.append({
                    "bbox": [x1, y1, x2, y2],
                    "class_id": cls,
                    "confidence": conf_val,
                    "track_id": track_id
                })
        
        return detections, results[0].plot()
