from fastapi import FastAPI, Response, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
import cv2
import json
from detection.detect_waste import WasteDetectionPipeline
from utils.db_utils import SessionLocal, DetectionRecord, init_db
from config.settings import settings
from sqlalchemy import func

app = FastAPI(title=settings.PROJECT_NAME)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

pipeline = WasteDetectionPipeline()

@app.on_event("startup")
def on_startup():
    init_db()

@app.post("/start_detection")
def start_detection(source: str = "0"):
    # Source can be "0" for webcam or a path to a video file
    try:
        src = int(source)
    except ValueError:
        src = source
    
    pipeline.start(source=src)
    return {"status": "Detection started", "source": source}

@app.post("/stop_detection")
def stop_detection():
    pipeline.stop()
    return {"status": "Detection stopped"}

@app.get("/get_statistics")
def get_statistics():
    db = SessionLocal()
    
    # Total counts
    total_count = db.query(DetectionRecord).count()
    
    # Counts by category
    counts_by_category = db.query(DetectionRecord.waste_type, func.count(DetectionRecord.id)).group_by(DetectionRecord.waste_type).all()
    categories = {cat: count for cat, count in counts_by_category}
    
    # Counts by direction
    counts_by_direction = db.query(DetectionRecord.flow_direction, func.count(DetectionRecord.id)).group_by(DetectionRecord.flow_direction).all()
    directions = {dir_: count for dir_, count in counts_by_direction}
    
    db.close()
    
    return {
        "total_detected": total_count,
        "by_category": categories,
        "by_direction": directions,
        "is_running": pipeline.is_running
    }

@app.get("/get_latest_frame")
def get_latest_frame():
    frame = pipeline.get_latest_frame()
    if frame is None:
        return Response(status_code=404, content="No frame available")
        
    _, buffer = cv2.imencode('.jpg', frame)
    return Response(content=buffer.tobytes(), media_type="image/jpeg")
