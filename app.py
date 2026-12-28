import os

os.environ["YOLO_AUTOINSTALL"] = "false"  # otherwise Ultralytics installs an extra package when a photo can't be read

import streamlit as st
import cv2
from PIL import Image
from ultralytics import YOLO
import numpy as np

from waste_model import WasteClassifier


@st.cache_resource
def load_models():
    """Load both models once and keep them: YOLOv8 finds objects, the classifier names the kind of waste."""
    return YOLO('runs/detect/train2/weights/best.pt'), WasteClassifier()


try:
    model, classifier = load_models()
except Exception as e:
    st.error(f"Error loading model: {e}")
    st.stop()

st.title("AI-Powered Smart Recycling Assistant")
st.write("Upload an image of a waste item or use webcam for real-time detection.")

option = st.radio("Choose input method:", ("Upload Image", "Webcam"))

if option == "Upload Image":
    uploaded_file = st.file_uploader("Choose an image...", type=["jpg", "jpeg", "png"])
    if uploaded_file is not None:
        # Name the kind of waste
        try:
            ranking, sure = classifier(Image.open(uploaded_file))
        except (OSError, Image.DecompressionBombError):  # not a photo, damaged or far too large
            st.error("This file can't be read as a photo. Please try another one.")
            st.stop()
        kind, confidence = ranking[0]
        st.subheader("Kind of waste")
        if sure:
            st.success(f"**{kind}** ({confidence:.0%} confidence)")
        else:
            st.warning(
                f"**Not sure.** My best guesses are {kind} ({confidence:.0%}) and {ranking[1][0]} ({ranking[1][1]:.0%}). "
                "Try a photo that shows a single item from above on a plain background."
            )
        st.caption("The model knows nine kinds of waste and always picks one of them, even if the photo shows something else.")

        # Convert the file to an opencv image
        uploaded_file.seek(0)
        file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
        image = cv2.imdecode(file_bytes, 1)
        
        # Perform inference
        results = model(image)
        
        # Annotate the image
        annotated_image = results[0].plot()
        
        # Convert BGR to RGB
        annotated_image_rgb = cv2.cvtColor(annotated_image, cv2.COLOR_BGR2RGB)
        
        # Display the result
        st.subheader("Objects in the photo")
        st.image(annotated_image_rgb, caption="Detected Objects")
        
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
