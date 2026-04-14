# RiverWaste-AI

An AI-powered environmental monitoring system that detects and tracks waste flowing in water bodies such as rivers, canals, or drains using computer vision and deep learning.

## Features
- **Object Detection**: Uses YOLOv8 to detect different types of waste (plastic bottles, cans, bags, etc.).
- **Object Tracking**: Uses ByteTrack/DeepSORT (via Ultralytics) to monitor objects across frames.
- **Flow Analysis**: OpenCV's Farneback method estimates waste flow direction and speed.
- **Backend API**: FastAPI server for robust, modular access to the pipeline.
- **Dashboard**: Real-time Streamlit dashboard showing video feed and statistics.

## Project Structure
```text
river-waste-ai/
│
├── dataset/             # Place for raw datasets
├── models/              # YOLOv8 wrappers
├── detection/           # Main video processing pipeline
├── tracking/            # Object tracking modules
├── flow_analysis/       # Optical flow calculations
├── backend/             # FastAPI App
├── dashboard/           # Streamlit App
├── utils/               # Database and video helpers
├── config/              # Pydantic settings config
├── requirements.txt     # Python dependencies
└── README.md
```

## Setup & Installation

1. Create a virtual environment (optional but recommended):
   ```bash
   conda create -n riverwaste python=3.10
   conda activate riverwaste
   ```

2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

## How to Run

1. Start the FastAPI backend server:
   ```bash
   # From the project root
   uvicorn backend.api_server:app --reload
   ```

2. Start the Streamlit Dashboard (in a new terminal):
   ```bash
   # From the project root
   streamlit run dashboard/dashboard_app.py
   ```

3. Open the Dashboard in your browser (usually `http://localhost:8501`), enter your video source (`0` for webcam, or a path to a `.mp4` file), and click **Start Detection**.

## Customizing the Model

Currently, the project uses the pretrained COCO `yolov8n.pt` and maps certain COCO classes (like bottles, cups) to the MVP waste categories.

To train a custom dataset:
1. Place your annotated dataset in `dataset/`.
2. Train a new YOLOv8 model using standard Ultralytics procedures: `yolo task=detect mode=train data=dataset.yaml model=yolov8n.pt epochs=100`
3. Update `config/settings.py` to point `MODEL_PATH` to `runs/detect/train/weights/best.pt`.
4. Update definitions in `config/settings.py` to match your custom class IDs.

## Future Improvements (Placeholders)
- Drone camera integration
- IoT camera feeds support
- Cloud deployment (Docker/Kubernetes manifests)
- Waste heatmap generation and historical tracking
