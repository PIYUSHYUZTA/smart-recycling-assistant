# Smart Recycling Assistant

> Show it a photo of waste, and it says what kind it is: plastic, paper, glass, metal or one of five more.

![Python](https://img.shields.io/badge/Python-3776AB?style=flat-square&logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?style=flat-square&logo=scikitlearn&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?style=flat-square&logo=streamlit&logoColor=white)
![YOLOv8](https://img.shields.io/badge/YOLOv8-111F68?style=flat-square&logo=ultralytics&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-5C3EE8?style=flat-square&logo=opencv&logoColor=white)

**[Try it online](https://smart-recycling-assistant.streamlit.app)**: upload a photo of waste and see the answer in your browser, without installing anything. After 12 hours without visitors, the app falls asleep. If that has happened, click **Yes, get this app back up!** and wait about a minute.

This Streamlit app looks at a photo with two models. A classifier that I trained on 2,253 photos of real waste names the kind of waste, or says that it isn't sure. A YOLOv8 model also finds everyday objects and draws a box around each one.

On photos of waste it had never seen, the classifier got **82%** right. [How I measured that](#how-good-is-it) matters as much as the number.

## Key features

- Tells nine kinds of waste apart: cardboard, food, glass, metal, paper, plastic, textiles, vegetation and other trash
- Shows its confidence and says "not sure" instead of guessing
- Finds 80 kinds of everyday objects in photos and, on your own computer, live through your webcam
- Includes both trained models, so you can use it without training anything
- Runs without a graphics card

## Screenshot

<img src="docs/screenshot.jpg" width="640" alt="The app's result for a photo of a wine bottle: glass with 99% confidence. Below, the photo with a box around the bottle, labelled bottle 0.89">

## Quick start

To use the webcam or change the code, run the app on your own computer.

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

1. Choose a JPG or PNG file. On your own computer, keep **Upload Image** selected for this. It works best with a single item, photographed from above on a plain background.
2. At the top you see the kind of waste and the confidence. Below, the app shows your photo with a box around each everyday object it found.

**With a webcam, only on your own computer**

1. Select **Webcam** and tick **Start Webcam**.
2. Hold an object in front of the camera. The app draws a box around it. The kind of waste is only shown for uploaded photos.
3. Untick **Start Webcam** to stop.

## How good is it?

I trained two models on the same photos and compared them on the same 696 test photos, which neither had seen before.

| Model | Accuracy | Macro F1 |
| --- | --- | --- |
| Always answering "Plastic" | 20.1% | 0.04 |
| Baseline: colours and edges with logistic regression | 57.6% | 0.55 |
| **MobileNetV3, fine-tuned (used in the app)** | **82.0%** | **0.82** |

Macro F1 gives every kind the same weight, no matter how many photos it has. The test photos are only a sample: with others of the same type, the network would probably land between 77% and 87%.

<img src="docs/confusion_matrix.png" width="560" alt="Confusion matrix of the network for the 696 test photos. 571 are on the diagonal and therefore right. The largest mix-up: 17 photos of metal were taken for plastic">

**How to read it:** each row is what the photo really shows, each column is what the network said. The dark diagonal holds the right answers. The biggest mix-up is in the row "Metal" and the column "Plastic": 17 photos of metal were taken for plastic.

Most mistakes have a visible reason:

- **Metal and plastic:** probably the shape. A deodorant can looks like a plastic bottle, a small aluminium dish like a plastic cup. I tested this by cutting the 17 photos into tiles and shuffling them. Without the shape, the network called these items metal in more than half of the cases.
- **Vegetation and food:** the kinds overlap. Lettuce counts as food, a similar leaf from the garden as vegetation.
- **Paper and cardboard:** brown paper bags have the colour of cardboard.
- **Vegetation and cardboard:** the network had never seen a heap of grass clippings, because my strict split had removed all similar photos.

When the app is sure, you can rely on it more: it was sure about 64% of the test photos, and 96% of those answers were right.

### What makes the test fair

- **Repeated items are kept apart.** Many photos show the same item, such as one bottle from four sides. If I split the photos at random, a "model" that only copies the closest training photo already gets 91% right. So I drew whole blocks of about 20 photos in a row, left a gap between the parts and removed look-alikes from the training photos. Now copying gets 76%. A few repeats are still hidden, but far fewer than before.
- **Published results can't be compared directly.** The authors of the photos reached [89.2%](https://www.mdpi.com/2078-2489/14/12/633) and a newer study [91.3%](https://link.springer.com/article/10.1007/s10791-026-10531-0), but both split the photos at random. With a random split, my network gets 88.0% of the validation photos right, with my split 85.6%.
- **The background gives hints.** Each kind was photographed in different light. A model that sees only the four corners of a photo, mostly without the waste, still gets 45% right. During training I change the tint of the light at random, so it gives less away. Under a simulated warm lamp, the network still gets 80% of the test photos right.

### What it can't do

- All photos come from one landfill, taken from above on concrete. At home it will probably make more mistakes.
- It always picks one of its nine kinds. For 5 of 128 everyday photos without waste, it was sure anyway.
- It doesn't tell you which bin to use, because the rules differ from place to place.

## Repeat the training

Everything is in [notebooks/waste_classifier.ipynb](notebooks/waste_classifier.ipynb), with an explanation for each step. Training takes about 30 to 60 minutes on a laptop processor.

1. Follow the quick start, then install the extra packages.

   Windows:

   ```powershell
   venv\Scripts\python -m pip install -r requirements-training.txt
   ```

   macOS or Linux:

   ```bash
   venv/bin/python -m pip install -r requirements-training.txt
   ```

2. Download the photos from the [RealWaste page](https://archive.ics.uci.edu/dataset/908/realwaste) (656.6 MB) and unpack them into `data/realwaste`, so that there is a folder `data/realwaste/realwaste-main/RealWaste`.
3. Download 128 everyday photos (7 MB). The notebook uses them to check how often the network is sure about a photo without any waste.

   Windows:

   ```powershell
   venv\Scripts\python setup_dataset.py
   ```

   macOS or Linux:

   ```bash
   venv/bin/python setup_dataset.py
   ```

4. Open the notebook in VS Code or Jupyter, choose the Python from `venv` and run all cells. The first run also downloads the two pre-trained networks (about 110 MB).

[notebooks/split.csv](notebooks/split.csv) lists which photo was used for training, validation or testing.

## About the object detection

The weights in `runs/detect/train2/weights/best.pt` come from YOLOv8n, fine-tuned on [COCO128](https://docs.ultralytics.com/datasets/detect/coco128/), a public sample of 128 photos (108 for training, 20 for validation).

| Measure | Result on the 20 validation photos |
| --- | --- |
| Precision | 0.67 |
| Recall | 0.55 |
| mAP50 | 0.60 |
| mAP50-95 | 0.46 |

Treat these numbers as optimistic. The set is very small, and the base model had already seen these photos during its original training.

## How the online version works

The app runs on [Streamlit Community Cloud](https://streamlit.io/cloud), which is free for public apps. When I push a change to `main`, it updates itself.

The server has no graphics card, no screen and no camera, so it gets its own package list. `pyproject.toml` asks for smaller builds of PyTorch (without graphics card support) and OpenCV (for computers without a screen), and `uv.lock` fixes the exact version of every package. On your own computer you install `requirements.txt` instead.

To know where it runs, the app looks at the address of the page. If it isn't `localhost`, the app hides the webcam mode. It doesn't save uploaded photos.

For nine test photos, one of each kind, the online version gave the same answers as my computer, each in about two seconds.

## Tech stack

- **Classifier:** MobileNetV3 with PyTorch and torchvision, scikit-learn for the baseline, DINOv2 to find look-alike photos
- **Object detection:** YOLOv8n with Ultralytics
- **Images and webcam:** OpenCV, Pillow, NumPy
- **App:** Python, Streamlit, hosted on Streamlit Community Cloud

## Troubleshooting

- **The page shows "An Application Control policy has blocked this file":** Smart App Control on Windows 11 doesn't recognize the newest PyTorch release yet. Install an earlier one with `venv\Scripts\python -m pip install torch==2.9.1 torchvision==0.24.1`, then start the app again.
- **The first photo takes a while:** the models load on first use. The next photos are much faster.
- **"Failed to grab frame from webcam":** close other apps that use the camera, then tick **Start Webcam** again.

## What's next

- Test it with photos from my own kitchen
- Add more photos of metal packaging and garden waste, two common sources of mistakes
- Show which bin each kind belongs in

## Contributing

Bug reports, ideas and pull requests are welcome. [CONTRIBUTING.md](CONTRIBUTING.md) explains how to start. If you're looking for a first task, try an issue marked [good first issue](https://github.com/PIYUSHYUZTA/smart-recycling-assistant/labels/good%20first%20issue).

## Credits

The photos are from **RealWaste** by Sam Single, Saeid Iranmanesh and Raad Raad, collected at the Whyte's Gully Waste and Resource Recovery facility in Wollongong, Australia. The photos in the notebook and in the screenshot come from this dataset too.

- Dataset: Single, S., Iranmanesh, S., & Raad, R. (2023). RealWaste [Dataset]. UCI Machine Learning Repository. <https://doi.org/10.24432/C5SS4G>
- Paper: [RealWaste: A Novel Real-Life Data Set for Landfill Waste Classification Using Deep Learning](https://www.mdpi.com/2078-2489/14/12/633), Information, 2023
- License: the UCI page says CC BY 4.0, the authors' own README says CC BY-NC-SA 4.0. To be safe, use the photos and the classifier for non-commercial purposes only.

## License

The code is under the [GNU AGPL 3.0](LICENSE), because the object detection builds on Ultralytics YOLO, which has the same license. If you share a changed version or run one online for others, offer them its source code under this license too.

The photos and the trained waste classifier are for non-commercial use only. The [credits](#credits) explain why.

## Author

Piyush Nawani · [GitHub](https://github.com/PIYUSHYUZTA) · [LinkedIn](https://www.linkedin.com/in/piyush-nawani-b60030249)
