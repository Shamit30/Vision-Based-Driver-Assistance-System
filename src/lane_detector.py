import cv2
import numpy as np


class LaneDetector:
    def __init__(self):
        pass
    
    def detect_lanes(self, frame):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        blur = cv2.GaussianBlur(gray, (5, 5),0)
        edges = cv2.Canny(blur, 50, 150)

        mask = np.zeros_like(edges)
        height, width = edges.shape
        polygon = np.array([[
            (0, height),
            (width, height),
            (width // 2, height // 2)
        ]], np.int32)
        cv2.fillPoly(mask, polygon, 255)
        cropped_edges = cv2.bitwise_and(edges, mask)
        lines = cv2.HoughLinesP(cropped_edges, 1, np.pi/180, threshold=50,
                                minLineLength=50, maxLineGap=150)
        line_img = np.zeros_like(frame)
        if lines is not None:
            for line in lines:
                x1, y1, x2, y2 = line[0]
                cv2.line(line_img, (x1, y1), (x2, y2), (0, 255, 0), 3)

        combined = cv2.addWeighted(frame, 0.8, line_img, 1, 0)
        return combined, lines



