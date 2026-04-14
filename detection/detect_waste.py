import cv2
import threading
import time
from tracking.object_tracker import ObjectTracker
from flow_analysis.optical_flow import OpticalFlowAnalyzer
from config.settings import settings
from utils.video_utils import annotate_frame
from utils.db_utils import SessionLocal, save_detection

class WasteDetectionPipeline:
    def __init__(self):
        self.tracker = ObjectTracker(model_path=settings.MODEL_PATH)
        self.flow_analyzer = OpticalFlowAnalyzer()
        self.is_running = False
        self.current_frame = None
        self.latest_results = {}
        self.thread = None
        self.detected_track_ids = set()

    def start(self, source=0):
        if self.is_running:
            return
        
        self.is_running = True
        self.thread = threading.Thread(target=self._run_pipeline, args=(source,))
        self.thread.start()

    def stop(self):
        self.is_running = False
        if self.thread:
            self.thread.join()

    def _run_pipeline(self, source):
        cap = cv2.VideoCapture(source)
        db = SessionLocal()
        
        while self.is_running and cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
            
            # 1. Detect & Track
            detections, _ = self.tracker.track_objects(frame, conf=settings.CONFIDENCE_THRESHOLD)
            
            flow_infos = {}
            for det in detections:
                track_id = det["track_id"]
                class_id = det["class_id"]
                bbox = det["bbox"]
                
                # Assign class based on MVP mapping or general
                waste_type = settings.COCO_WASTE_MAPPING.get(class_id, "unknown")
                if waste_type == "unknown":
                    continue # Ignore classes not in MVP
                
                # 2. Flow Analysis
                direction, speed = self.flow_analyzer.analyze_flow(frame, bbox)
                flow_infos[track_id] = (direction, speed)
                
                # 3. Save to DB if not previously detected (or periodically)
                if track_id not in self.detected_track_ids and track_id != -1:
                    save_detection(db, track_id, waste_type, direction, speed)
                    self.detected_track_ids.add(track_id)
            
            # 4. Annotate Frame
            annotated_frame = annotate_frame(frame, detections, flow_infos, settings.COCO_WASTE_MAPPING)

            self.current_frame = annotated_frame
            self.latest_results = {
                "detections": len(detections),
                "tracked_objects": list(self.detected_track_ids)
            }
            
            time.sleep(0.03) # Cap at ~30 FPS

        cap.release()
        db.close()
        self.is_running = False

    def get_latest_frame(self):
        return self.current_frame
