"""Parking lot occupancy: classify every spot in data/test_images and score the results.

Prints accuracy and F1 for each selected classifier on its own and for their
majority vote, over all test images together.
"""
from pathlib import Path

import cv2
import numpy as np
from sklearn.metrics import accuracy_score, f1_score

import classifiers
from utils import draw_box, draw_spot, four_point_transform, load_labels, load_parking_map, overlaps

# ============================================================ configuration

# Confidence threshold per vehicle detector
DETECTOR_THRESHOLDS = {"faster_rcnn": 0.1, "ssd": 0.3, "yolo": 0.3}

# For each detector that finds a vehicle on a spot, the neural classifiers' "occupied"
# threshold drops by this much (from 0.5). Classical classifiers are not affected.
DETECTION_BOOST = 0.2

SHOW = True             # show the annotated parking lot
SHOW_DETECTIONS = True  # draw vehicle detector boxes
SHOW_FEATURES = False   # show edge/HOG/LBP/Haar visualizations for each spot

ROOT = Path(__file__).parent
TEST_DIR = ROOT / "data" / "test_images"
PARKING_MAP = ROOT / "data" / "parking_map_python.txt"

SPOT_SIZE = (100, 150)  # (width, height) every spot is warped to
OCCUPIED_COLOR = (0, 255, 0)
FREE_COLOR = (0, 0, 255)

# ============================================================


def ask_selection(classifier_options, detector_options):
    """Numbered menu: classifiers first, detectors after. Returns (classifiers, detectors)."""
    options = classifier_options + detector_options
    print("\nSpot classifiers:")
    for i, name in enumerate(classifier_options, start=1):
        print(f"  {i:2d}) {name}")
    print("Vehicle detectors:")
    for i, name in enumerate(detector_options, start=len(classifier_options) + 1):
        print(f"  {i:2d}) {name} (threshold {DETECTOR_THRESHOLDS[name]})")

    while True:
        answer = input("Select (numbers separated by spaces, or all): ").strip().lower()
        if answer == "all":
            chosen = options
        else:
            tokens = answer.split()
            if not tokens or not all(t.isdigit() and 1 <= int(t) <= len(options) for t in tokens):
                print(f"Enter numbers from 1 to {len(options)}.")
                continue
            chosen = [options[i - 1] for i in dict.fromkeys(int(t) for t in tokens)]

        return (
            [name for name in chosen if name in classifier_options],
            [name for name in chosen if name in detector_options],
        )


def get_cached(cache, name, factory):
    """Build a model once and reuse it across runs. Returns None if it cannot be loaded."""
    if name not in cache:
        try:
            print(f"Loading {name}...")
            cache[name] = factory()
        except FileNotFoundError as error:
            print(f"Skipping {name}: {error}")
            cache[name] = None
    return cache[name]


def evaluate(classical, neural, vehicle_detectors, parking_map, image_paths):
    names = list(classical) + list(neural)
    if names and len(names) % 2 == 0:
        print("Note: even number of classifiers, ties are broken by vehicle detection (else free)")

    all_labels = []
    all_votes = {name: [] for name in names}
    all_detections = {name: [] for name in vehicle_detectors}
    all_ensemble = []

    for image_path in image_paths:
        image = cv2.imread(str(image_path))
        canvas = image.copy()
        labels = load_labels(image_path.with_suffix(".txt"))
        if len(labels) != len(parking_map):
            raise ValueError(f"{image_path.name}: {len(labels)} labels for {len(parking_map)} spots")

        # Count how many detectors found a vehicle on each spot
        hits = np.zeros(len(parking_map), dtype=int)
        for detector_name, detector in vehicle_detectors.items():
            detections = detector.detect(image)
            detected = np.array([any(overlaps(spot, box) for box, _ in detections) for spot in parking_map])
            hits += detected
            all_detections[detector_name].extend(detected.astype(int))
            if SHOW_DETECTIONS:
                for box, score in detections:
                    draw_box(canvas, box, score)

        spots = [cv2.resize(four_point_transform(image, corners), SPOT_SIZE) for corners in parking_map]

        # Each classifier votes 0/1 for every spot
        votes = {}
        for name, classifier in classical.items():
            results = [classifier.predict(spot) for spot in spots]
            votes[name] = np.array([label for label, _ in results])
            if SHOW_FEATURES:
                for _, visualization in results:
                    cv2.imshow(name, cv2.normalize(visualization, None, 0, 255, cv2.NORM_MINMAX, cv2.CV_8U))
                    cv2.waitKey(1)

        threshold = 0.5 - DETECTION_BOOST * hits
        for name, classifier in neural.items():
            votes[name] = (classifier.predict_proba(spots) > threshold).astype(int)

        if names:
            # Majority vote; a tie counts as occupied only if a detector saw a vehicle there
            mean_vote = np.mean([votes[name] for name in names], axis=0)
            ensemble = ((mean_vote > 0.5) | ((mean_vote == 0.5) & (hits > 0))).astype(int)
        else:
            # Detectors only: occupied if any detector found a vehicle on the spot
            ensemble = (hits > 0).astype(int)

        all_labels.extend(labels)
        all_ensemble.extend(ensemble)
        for name in names:
            all_votes[name].extend(votes[name])

        print(
            f"{image_path.name}: accuracy {accuracy_score(labels, ensemble):.3f}, "
            f"F1 {f1_score(labels, ensemble, zero_division=1.0):.3f}"
        )

        if SHOW:
            for corners, occupied in zip(parking_map, ensemble):
                draw_spot(canvas, corners, OCCUPIED_COLOR if occupied else FREE_COLOR)
            cv2.imshow("Parking lot", canvas)
            cv2.waitKey(0)

    # Overall results over all spots of all images
    if vehicle_detectors:
        print(f"\nVehicle detectors: {', '.join(vehicle_detectors)}")
    print(f"\n{'model':28s} {'accuracy':>9s} {'F1':>7s}")
    rows = [(name, all_votes[name]) for name in names]
    rows += [(f"{name} (detector only)", all_detections[name]) for name in vehicle_detectors]
    if len(rows) > 1:
        rows.append(("ensemble", all_ensemble))
    for name, predictions in rows:
        accuracy = accuracy_score(all_labels, predictions)
        f1 = f1_score(all_labels, predictions, zero_division=1.0)
        print(f"{name:28s} {accuracy:9.3f} {f1:7.3f}")


def main():
    parking_map = load_parking_map(PARKING_MAP)
    image_paths = sorted(TEST_DIR.glob("*.jpg"))
    if not image_paths:
        raise FileNotFoundError(f"No test images in {TEST_DIR}")

    classifier_options = list(classifiers.CLASSICAL_CLASSIFIERS) + list(classifiers.NEURAL_CLASSIFIERS)
    detector_options = list(classifiers.VEHICLE_DETECTORS)
    cache = {}

    while True:
        chosen_classifiers, chosen_detectors = ask_selection(classifier_options, detector_options)

        classical, neural = {}, {}
        for name in chosen_classifiers:
            if name in classifiers.CLASSICAL_CLASSIFIERS:
                model = get_cached(cache, name, classifiers.CLASSICAL_CLASSIFIERS[name])
                target = classical
            else:
                model = get_cached(cache, name, classifiers.NEURAL_CLASSIFIERS[name])
                target = neural
            if model is not None:
                target[name] = model

        vehicle_detectors = {}
        for name in chosen_detectors:
            factory = lambda name=name: classifiers.VEHICLE_DETECTORS[name](DETECTOR_THRESHOLDS[name])
            detector = get_cached(cache, f"detector:{name}", factory)
            if detector is not None:
                vehicle_detectors[name] = detector

        if classical or neural or vehicle_detectors:
            evaluate(classical, neural, vehicle_detectors, parking_map, image_paths)
        else:
            print("Nothing could be loaded.")

        if input("\nRun another selection? [y/N]: ").strip().lower() != "y":
            break

    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
