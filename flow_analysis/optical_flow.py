import cv2
import numpy as np

class OpticalFlowAnalyzer:
    def __init__(self):
        self.prev_gray = None

    def analyze_flow(self, current_frame, bbox=None):
        """
        Computes dense optical flow (Farneback) on the whole frame
        and averages it within the bounding box of a tracked object.
        Returns the direction (vector) and speed (magnitude).
        """
        gray = cv2.cvtColor(current_frame, cv2.COLOR_BGR2GRAY)
        
        if self.prev_gray is None:
            self.prev_gray = gray
            return "unknown", 0.0

        flow = cv2.calcOpticalFlowFarneback(
            self.prev_gray, gray, None, 
            0.5, 3, 15, 3, 5, 1.2, 0
        )
        self.prev_gray = gray

        if bbox is None:
            # Flow for the entire frame
            u = np.mean(flow[..., 0])
            v = np.mean(flow[..., 1])
        else:
            x1, y1, x2, y2 = map(int, bbox)
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(gray.shape[1], x2), min(gray.shape[0], y2)
            
            roi_flow = flow[y1:y2, x1:x2]
            if roi_flow.size == 0:
                return "unknown", 0.0
                
            u = np.mean(roi_flow[..., 0])
            v = np.mean(roi_flow[..., 1])

        # Calculate speed (magnitude) and direction (angle)
        magnitude = np.sqrt(u**2 + v**2)
        angle = np.arctan2(v, u) * 180 / np.pi
        
        # Determine human-readable direction
        direction = "static"
        if magnitude > 0.5: # threshold
            if -45 <= angle <= 45:
                direction = "right"
            elif 45 < angle <= 135:
                direction = "down"
            elif -135 <= angle < -45:
                direction = "up"
            else:
                direction = "left"
                
        return direction, float(magnitude)
