import os
from pydantic_settings import BaseSettings

class Settings(BaseSettings):
    PROJECT_NAME: str = "RiverWaste-AI"
    DATABASE_URL: str = "sqlite:///./river_waste.db"
    MODEL_PATH: str = "yolov8n.pt"
    CONFIDENCE_THRESHOLD: float = 0.5
    
    # Pre-trained COCO classes mapping to MVP waste categories
    COCO_WASTE_MAPPING: dict = {
        39: "plastic_bottle", # bottle
        40: "plastic_bottle", # wine glass
        41: "plastic_bottle", # cup
        42: "organic_waste",  # fork
        43: "organic_waste",  # knife
        44: "organic_waste",  # spoon
        45: "organic_waste",  # bowl
        46: "organic_waste",  # banana
        47: "organic_waste",  # apple
        63: "e_waste",        # laptop
        64: "e_waste",        # mouse
        65: "e_waste",        # remote
        66: "e_waste",        # keyboard
        67: "e_waste",        # cell phone
        24: "plastic_bag",    # backpack (proxy)
        28: "plastic_bag",    # umbrella (proxy)
    }

    # Custom trained classes map for replacing YOLO
    CUSTOM_CLASSES: dict = {
        0: "plastic_bottle",
        1: "plastic_bag",
        2: "metal_can",
        3: "e_waste",
        4: "organic_waste"
    }

    class Config:
        env_file = ".env"

settings = Settings()
