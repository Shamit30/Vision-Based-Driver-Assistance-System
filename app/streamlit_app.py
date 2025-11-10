import streamlit as st
import cv2
import numpy as np
from PIL import Image
from ultralytics import YOLO
from src.lane_detector import LaneDetector
from src.decision_module import DecisionModule
from src.config import CONFIG

st.set_page_config(page_title="ADAS Vision System", layout="wide")
st.title("Vision based driver assistant system")
st.markdown("Upload an image and see detected **lanes**, **vehicles**, and **collision risks**.")

@st.cache_resource
def load_models():
    detector = YOLO(CONFIG["object_model_path"])
    lane_detector = LaneDetector()
    decision_module = DecisionModule(CONFIG["lane_departure_threshold"], CONFIG["alert_distance_threshold"])
    return detector, lane_detector, decision_module

detector, lane_detector, decision_module = load_models()    

uploaded_file = st.file_uploader("Upload an image", type=["jpg", "png", "jpeg"])

if uploaded_file is not None:
    image = Image.open(uploaded_file)
    image_cv = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)

    st.subheader("Processing...")
    with st.spinner("Analyzing frame..."):
        lane_frame, lanes = lane_detector.detect_lanes(image_cv)

        results = detector(image_cv)
        detections = results[0].boxes.data.cpu().numpy()
        annotated = results[0].plot()

        final_frame = decision_module.check_lane_departure(annotated, lanes)
        final_frame = decision_module.check_collision(final_frame, detections)

    final_rgb = cv2.cvtColor(final_frame, cv2.COLOR_BGR2RGB)
    st.image(final_rgb, caption="ADAS Detection Result", use_container_width=True)
else:
    st.info("👆 Upload an image to start ADAS analysis.")