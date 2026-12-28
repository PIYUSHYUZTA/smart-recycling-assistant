"""The waste classifier: the notebook trains it, the app uses it.

Both import this file, so a photo is prepared in exactly the same way in both places.
"""
from pathlib import Path

import torch
from PIL import Image, ImageOps
from torch import nn
from torchvision import models
from torchvision.transforms import v2

KINDS = [
    "Cardboard", "Food Organics", "Glass", "Metal", "Miscellaneous Trash",
    "Paper", "Plastic", "Textile Trash", "Vegetation",
]
MODEL_FILE = Path(__file__).parent / "models" / "waste_classifier.pt"
PHOTO_SIZE = 256


def square_photo(photo):
    """Turn a photo upright, cut out the square in its middle and shrink it to 256 x 256 pixels."""
    photo = ImageOps.exif_transpose(photo).convert("RGB")
    return ImageOps.fit(photo, (PHOTO_SIZE, PHOTO_SIZE), Image.Resampling.BILINEAR)


# Pixel values from 0 to 1 and 224 x 224 pixels, then shifted and scaled the way the pre-trained network expects them.
to_network = v2.Compose([
    v2.ToImage(),
    v2.ToDtype(torch.float32, scale=True),
    v2.Resize(224, antialias=True),
    v2.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])


def build_network(pretrained=False):
    """MobileNetV3 with a new last layer that has one output for each kind of waste."""
    weights = models.MobileNet_V3_Large_Weights.IMAGENET1K_V2 if pretrained else None
    network = models.mobilenet_v3_large(weights=weights, progress=False)
    network.classifier[-1] = nn.Linear(network.classifier[-1].in_features, len(KINDS))
    return network


class WasteClassifier:
    """Names the kind of waste on a photo and says whether it is sure."""

    def __init__(self, file=MODEL_FILE):
        saved = torch.load(file, map_location="cpu", weights_only=True)
        self.network = build_network()
        self.network.load_state_dict(saved["weights"])
        self.network.eval()
        self.temperature = saved["temperature"]  # corrects the confidence, see the notebook
        self.sure_from = saved["sure_from"]  # below this confidence the answer is "not sure"

    @torch.inference_mode()
    def __call__(self, photo):
        """Return [(kind, confidence), ...] with the most likely kind first, and True if the model is sure."""
        scores = self.network(to_network(square_photo(photo)).unsqueeze(0))[0]
        confidence = (scores / self.temperature).softmax(0)
        ranking = sorted(zip(KINDS, confidence.tolist()), key=lambda pair: -pair[1])
        return ranking, ranking[0][1] >= self.sure_from
