import streamlit as st
import cv2
from ultralytics import YOLO
import numpy as np

# Load your custom-trained YOLOv8 model
try:
    model = YOLO('runs/detect/train2/weights/best.pt')
except Exception as e:
    st.error(f"Error loading model: {e}")
    st.stop()

st.title("AI-Powered Smart Recycling Assistant")
st.write("Upload an image of a waste item or use webcam for real-time detection.")

option = st.radio("Choose input method:", ("Upload Image", "Webcam"))

if option == "Upload Image":
    uploaded_file = st.file_uploader("Choose an image...", type=["jpg", "jpeg", "png"])
    if uploaded_file is not None:
        # Convert the file to an opencv image
        file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
        image = cv2.imdecode(file_bytes, 1)
        
        # Perform inference
        results = model(image)
        
        # Annotate the image
        annotated_image = results[0].plot()
        
        # Convert BGR to RGB
        annotated_image_rgb = cv2.cvtColor(annotated_image, cv2.COLOR_BGR2RGB)
        
        # Display the result
        st.image(annotated_image_rgb, caption="Detected Objects", use_column_width=True)
        
        # Show detections
        if results[0].boxes:
            st.write("Detections:")
            for box in results[0].boxes:
                class_id = int(box.cls[0])
                class_name = model.names[class_id]
                confidence = box.conf[0]
                st.write(f"- {class_name}: {confidence:.2f}")

elif option == "Webcam":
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
