from pathlib import Path

import cv2
import joblib
import numpy as np
import torch
from skimage.feature import haar_like_feature, hog, local_binary_pattern
from skimage.transform import integral_image

import models

TRAINED_DIR = Path(__file__).parent / "trained"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ============================================================ Exercise 1: classical
# Each predict() returns (label, visualization) for one spot.


class EdgeClassifier:
    """Occupied if the spot contains enough Canny edges. No training."""

    def __init__(self, threshold1=100, threshold2=200, edge_sum_threshold=1000):
        self.threshold1 = threshold1
        self.threshold2 = threshold2
        self.edge_sum_threshold = edge_sum_threshold

    def predict(self, spot):
        edges = cv2.Canny(spot, self.threshold1, self.threshold2)
        edge_count = np.count_nonzero(edges)
        return int(edge_count > self.edge_sum_threshold), edges


class HOGClassifier:
    def __init__(self, weights="hog.joblib"):
        self.model = joblib.load(TRAINED_DIR / weights)

    def predict(self, spot):
        gray = cv2.resize(cv2.cvtColor(spot, cv2.COLOR_BGR2GRAY), (100, 150))
        features, visualization = hog(
            gray, orientations=8, pixels_per_cell=(16, 16), cells_per_block=(1, 1), visualize=True
        )
        return int(self.model.predict(features.reshape(1, -1))[0]), visualization


class LBPClassifier:
    def __init__(self, weights="lbp.joblib"):
        self.model = joblib.load(TRAINED_DIR / weights)

    def predict(self, spot):
        gray = cv2.resize(cv2.cvtColor(spot, cv2.COLOR_BGR2GRAY), (100, 150))
        lbp = local_binary_pattern(gray, P=16, R=2, method="uniform")
        histogram = np.histogram(lbp.ravel(), bins=np.arange(0, 10), density=True)[0]
        features = histogram / histogram.sum()
        return int(self.model.predict(features.reshape(1, -1))[0]), lbp


class HaarClassifier:
    def __init__(self, weights="haar.joblib"):
        self.model = joblib.load(TRAINED_DIR / weights)

    def predict(self, spot):
        gray = cv2.resize(cv2.cvtColor(spot, cv2.COLOR_BGR2GRAY), (30, 45))
        ii = integral_image(gray)
        features = haar_like_feature(
            ii, 0, 0, ii.shape[0], ii.shape[1], feature_type=["type-2-x", "type-2-y"]
        )
        return int(self.model.predict(features.reshape(1, -1))[0]), gray


# ============================================================ Exercises 2, 3, 6: neural networks


class NeuralClassifier:
    """Runs a trained network on a batch of spots and returns occupied probabilities."""

    def __init__(self, network, weights, height, width, grayscale=False):
        self.network = network.load(TRAINED_DIR / weights).to(DEVICE)
        self.size = (width, height)  # cv2 order
        self.grayscale = grayscale

    def _to_tensor(self, spot):
        if self.grayscale:
            img = cv2.cvtColor(spot, cv2.COLOR_BGR2GRAY)
        else:
            img = cv2.cvtColor(spot, cv2.COLOR_BGR2RGB)
        shrinking = img.shape[1] > self.size[0] or img.shape[0] > self.size[1]
        img = cv2.resize(img, self.size, interpolation=cv2.INTER_AREA if shrinking else cv2.INTER_LINEAR)
        if img.ndim == 2:
            img = img[:, :, None]
        return torch.from_numpy(img).permute(2, 0, 1).float() / 255.0

    @torch.no_grad()
    def predict_proba(self, spots):
        batch = torch.stack([self._to_tensor(s) for s in spots]).to(DEVICE)
        logits = self.network(batch).squeeze(1)
        return torch.sigmoid(logits).cpu().numpy()


CLASSICAL_CLASSIFIERS = {
    "edge": EdgeClassifier,
    "hog": HOGClassifier,
    "lbp": LBPClassifier,
    "haar": HaarClassifier,
}

NEURAL_CLASSIFIERS = {
    # Exercise 2: grayscale, Resize((40, 60))
    "fc_small": lambda: NeuralClassifier(
        models.SmallFullyConnectedNet(), "small_fully_connected_net.pth", 40, 60, grayscale=True
    ),
    "fc_medium": lambda: NeuralClassifier(
        models.MediumFullyConnectedNet(), "medium_fully_connected_net.pth", 40, 60, grayscale=True
    ),
    "fc_big": lambda: NeuralClassifier(
        models.BigFullyConnectedNet(), "big_fully_connected_net.pth", 40, 60, grayscale=True
    ),
    # Exercise 3: RGB, Resize((224, 224))
    "custom_vgg": lambda: NeuralClassifier(models.CustomVGG(), "custom_vgg.pth", 224, 224),
    "custom_depthwise_cnn": lambda: NeuralClassifier(
        models.CustomDepthwiseCNN(), "custom_depthwise_cnn.pth", 224, 224
    ),
    "finetuned_mobilenet_v3": lambda: NeuralClassifier(
        models.FinetunedMobileNetV3(pretrained=False), "finetuned_mobilenet_v3.pth", 224, 224
    ),
    "finetuned_efficientnet_b0": lambda: NeuralClassifier(
        models.FinetunedEfficientNetB0(pretrained=False), "finetuned_efficientnet_b0.pth", 224, 224
    ),
    # Exercise 6: RGB, Resize((224, 224))
    "custom_vit": lambda: NeuralClassifier(models.CustomVisionTransformer(), "custom_vit.pth", 224, 224),
}


# ============================================================ Exercises 4, 5: vehicle detectors
# Each detect() returns a list of (box [x1, y1, x2, y2], score) for the whole image.


class TorchvisionVehicleDetector:
    """Pretrained COCO detector (Faster R-CNN or SSDLite) from torchvision."""

    # COCO labels that tend to be what sits in a parking spot
    ALLOWED_LABELS = {
        2, 3, 4, 5, 6, 7, 9,  # vehicles
        10, 11, 13, 14,       # misc
        18, 19, 21,           # animals
        33, 62, 72, 82, 84,   # box-like objects
    }

    def __init__(self, architecture="faster_rcnn", threshold=0.5):
        from torchvision.models import detection

        if architecture == "faster_rcnn":
            self.model = detection.fasterrcnn_mobilenet_v3_large_fpn(
                weights=detection.FasterRCNN_MobileNet_V3_Large_FPN_Weights.DEFAULT
            )
        elif architecture == "ssd":
            self.model = detection.ssdlite320_mobilenet_v3_large(
                weights=detection.SSDLite320_MobileNet_V3_Large_Weights.DEFAULT
            )
        else:
            raise ValueError(f"Unknown architecture: {architecture}")
        self.model.to(DEVICE).eval()
        self.threshold = threshold

    @torch.no_grad()
    def detect(self, image):
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        tensor = torch.from_numpy(rgb).permute(2, 0, 1).float().div(255.0).to(DEVICE)
        output = self.model([tensor])[0]
        return [
            (box, score)
            for box, label, score in zip(
                output["boxes"].cpu().numpy(),
                output["labels"].cpu().numpy(),
                output["scores"].cpu().numpy(),
            )
            if label in self.ALLOWED_LABELS and score > self.threshold
        ]


class YOLOVehicleDetector:
    """Our own YOLO trained in training/yolo (single class: car)."""

    def __init__(self, weights="best_yolo.pt", threshold=0.5):
        from ultralytics import YOLO

        self.model = YOLO(TRAINED_DIR / weights)
        self.threshold = threshold

    def detect(self, image):
        result = self.model.predict(image, conf=self.threshold, device=DEVICE, verbose=False)[0]
        boxes = result.boxes
        return list(zip(boxes.xyxy.cpu().numpy(), boxes.conf.cpu().numpy()))


VEHICLE_DETECTORS = {
    "faster_rcnn": lambda threshold: TorchvisionVehicleDetector("faster_rcnn", threshold),
    "ssd": lambda threshold: TorchvisionVehicleDetector("ssd", threshold),
    "yolo": lambda threshold: YOLOVehicleDetector(threshold=threshold),
}
