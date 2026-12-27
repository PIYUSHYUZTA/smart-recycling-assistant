# Smart Recycling Assistant

> Show it a photo or your webcam, and it names the everyday objects it can see.

![Python](https://img.shields.io/badge/Python-3776AB?style=flat-square&logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?style=flat-square&logo=streamlit&logoColor=white)
![Ultralytics YOLOv8](https://img.shields.io/badge/Ultralytics%20YOLOv8-111F68?style=flat-square&logo=ultralytics&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-5C3EE8?style=flat-square&logo=opencv&logoColor=white)

This Streamlit app finds objects in a picture with a YOLOv8 model, draws a box around each one and shows how sure it is. It is a first step toward an app that helps people sort their waste.

Today it recognizes 80 kinds of everyday objects, including bottles, cups, bananas and books. It doesn't tell you which bin they belong in yet.

## Key features

- Detects objects in JPG and PNG photos that you upload
- Detects objects live through your computer's webcam
- Draws a labeled box around each object and lists its confidence score
- Includes trained weights, so you can use it without training anything
- Uses the smallest YOLOv8 model, so it doesn't need a graphics card

## Screenshot

![Smart Recycling Assistant screenshot](docs/screenshot.png)

<!-- Placeholder image: replace docs/screenshot.png with a real screenshot and keep the same file name. -->

## Quick start

**You need:** [Python](https://www.python.org/downloads/) 3.11 to 3.13, [Git](https://git-scm.com) and about 2 GB of free disk space.

1. Get the code:

   ```bash
   git clone https://github.com/PIYUSHYUZTA/smart-recycling-assistant.git
   cd smart-recycling-assistant
   ```

2. Install it. This downloads about 300 MB (more on Linux), so the time depends on your connection.

   Windows:

   ```powershell
   python -m venv venv
   venv\Scripts\python -m pip install -r requirements.txt
   ```

   macOS or Linux:

   ```bash
   python3 -m venv venv
   venv/bin/python -m pip install -r requirements.txt
   ```

3. Start the app. Press Ctrl+C in the terminal when you want to stop it.

   Windows:

   ```powershell
   venv\Scripts\python -m streamlit run app.py
   ```

   macOS or Linux:

   ```bash
   venv/bin/python -m streamlit run app.py
   ```

4. If the terminal asks for an email address, press Enter to skip it. The app opens in your browser at <http://localhost:8501>.

## How to use it

**With a photo**

1. Keep **Upload Image** selected and choose a JPG or PNG file. The `datasets/valid/images` folder has 20 pictures to try, such as `000000000643.jpg`, where it finds a bottle, a bowl and a book.
2. The app shows your photo with a box around each object. The list below it gives the name and a confidence score from 0 to 1.

**With a webcam**

1. Select **Webcam** and tick **Start Webcam**.
2. Hold an object in front of the camera.
3. Untick **Start Webcam** to stop.

## About the model

The weights in `runs/detect/train2/weights/best.pt` come from YOLOv8n, fine-tuned on COCO128, a public sample of 128 photos (108 for training, 20 for validation).

| Measure | Result on the 20 validation photos |
| --- | --- |
| Precision | 0.67 |
| Recall | 0.55 |
| mAP50 | 0.60 |
| mAP50-95 | 0.46 |

Treat these numbers as optimistic. The set is very small, and the base model had already seen these photos during its original training.

## Tech stack

- **Model:** YOLOv8n with Ultralytics and PyTorch
- **Images and webcam:** OpenCV, NumPy
- **App:** Python, Streamlit

## Troubleshooting

- **A yellow note says `use_column_width` was removed:** you can ignore it. It comes from newer Streamlit versions and doesn't affect detection.
- **The page shows "An Application Control policy has blocked this file":** Smart App Control on Windows 11 doesn't recognize the newest PyTorch release yet. Install an earlier one with `venv\Scripts\python -m pip install torch==2.9.1 torchvision==0.24.1`, then start the app again.
- **The first photo takes a while:** the model loads on first use. The next photos are much faster.
- **"Failed to grab frame from webcam":** close other apps that use the camera, then tick **Start Webcam** again.

## What's next

- Train on photos of real waste, with classes such as plastic, paper, glass and metal
- Show which bin each object belongs in

## Author

Piyush Nawani · [GitHub](https://github.com/PIYUSHYUZTA) · [LinkedIn](https://www.linkedin.com/in/piyush-nawani-b60030249)
