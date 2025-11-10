import cv2
import numpy as np

class DecisionModule:
    def __init__(self, lane_threshold=50, distance_threshold=30):
        self.lane_threshold = lane_threshold
        self.distance_threshold = distance_threshold

    def check_lane_departure(self, frame, lanes):
        if lanes is None:
            return frame
        height, width = frame.shape[:2]
        vehicle_mid = width // 2

        lane_mid = width // 2  # placeholder
        offset = abs(vehicle_mid - lane_mid)

        if offset > self.lane_threshold:
            cv2.putText(frame, "Lane Departure!", (50, 50),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 3)
        return frame
    
    def check_collision(self, frame, detections):
        for det in detections:
            conf = det[4]
            if conf < 0.5:
                continue
            x1, y1, x2, y2 = map(int, det[:4])
            height = y2 - y1
            distance = 1000 / (height + 1e-5)  # heuristic
            if distance < self.distance_threshold:
                cv2.putText(frame, "Collision Risk!", (x1, y1 - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), 2)
        return frame