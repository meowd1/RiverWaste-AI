from sqlalchemy import create_engine, Column, Integer, String, Float, DateTime
from sqlalchemy.orm import declarative_base, sessionmaker
from config.settings import settings
import datetime

Base = declarative_base()

class DetectionRecord(Base):
    __tablename__ = "detections"
    
    id = Column(Integer, primary_key=True, index=True)
    timestamp = Column(DateTime, default=datetime.datetime.utcnow)
    track_id = Column(Integer)
    waste_type = Column(String, index=True)
    flow_direction = Column(String)
    flow_speed = Column(Float)

engine = create_engine(settings.DATABASE_URL, connect_args={"check_same_thread": False})
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)

def init_db():
    Base.metadata.create_all(bind=engine)

def save_detection(db, track_id: int, waste_type: str, flow_dir: str, flow_spd: float):
    record = DetectionRecord(
        track_id=track_id,
        waste_type=waste_type,
        flow_direction=flow_dir,
        flow_speed=flow_spd
    )
    db.add(record)
    db.commit()
    db.refresh(record)
    return record
