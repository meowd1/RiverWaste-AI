import cv2
import logging

logger = logging.getLogger(__name__)

def annotate_frame(frame, detections, flow_infos, class_names):
    """
    Overlays bounding boxes, IDs, and flow info on the video frame.
    """
    annotated = frame.copy()
    
    for det in detections:
        x1, y1, x2, y2 = map(int, det["bbox"])
        track_id = det["track_id"]
        class_id = det["class_id"]
        
        # Mapping to custom class name if available
        label_name = class_names.get(class_id, f"Object {class_id}")
        
        # Get flow info for this track_id
        flow_dir, flow_spd = ("unknown", 0.0)
        if track_id in flow_infos:
            flow_dir, flow_spd = flow_infos[track_id]
        
        label = f"ID:{track_id} {label_name} | {flow_dir} ({flow_spd:.2f})"
        
        cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(annotated, label, (x1, max(y1 - 10, 0)), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
                    
    return annotated
