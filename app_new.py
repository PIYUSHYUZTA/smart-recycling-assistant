import streamlit as st
import cv2
from ultralytics import YOLO
import numpy as np

# Use a pre-trained YOLOv8 model for demonstration
try:
    model = YOLO('yolov8n.pt')  # This will download the pre-trained model automatically
except Exception as e:
    st.error(f"Error loading model: {e}")
    st.stop()

st.title("AI-Powered Smart Recycling Assistant")
st.write("Point your webcam at any object, and the AI will detect and classify it in real-time.")

# Add a button to start/stop the webcam
run = st.checkbox('Start Webcam')

# Create a placeholder for the video frame
FRAME_WINDOW = st.image([])

# Initialize webcam
cap = cv2.VideoCapture(0)

while run:
    ret, frame = cap.read()
    if not ret:
        st.write("Failed to grab frame from webcam. Please check your camera connection.")
        break

    # Perform inference on the frame
    results = model(frame)
    
    # Annotate the frame with detection results
    annotated_frame = results[0].plot()
    
    # Convert the annotated frame from BGR to RGB for Streamlit display
    annotated_frame_rgb = cv2.cvtColor(annotated_frame, cv2.COLOR_BGR2RGB)
    
    # Display the annotated frame
    FRAME_WINDOW.image(annotated_frame_rgb)
else:
    st.write('Webcam is stopped.')
    # Release the webcam resource when the loop is not running
    cap.release()