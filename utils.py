import cv2
import numpy as np


def load_parking_map(path):
    """Read the parking map: one spot per line, 8 numbers = 4 (x, y) corners.

    Returns a list of (4, 2) float32 arrays.
    """
    spots = []
    with open(path) as file:
        for line in file:
            values = line.split()
            if values:
                spots.append(np.array(values, dtype=np.float32).reshape(4, 2))
    return spots


def load_labels(path):
    """Read ground truth: one line per spot, 1 = occupied, 0 = free."""
    with open(path) as file:
        return np.array([1 if line.strip() == "1" else 0 for line in file if line.strip()])


def order_points(pts):
    """Order 4 points as top-left, top-right, bottom-right, bottom-left."""
    rect = np.zeros((4, 2), dtype=np.float32)
    s = pts.sum(axis=1)
    rect[0] = pts[np.argmin(s)]
    rect[2] = pts[np.argmax(s)]
    diff = np.diff(pts, axis=1)
    rect[1] = pts[np.argmin(diff)]
    rect[3] = pts[np.argmax(diff)]
    return rect


def four_point_transform(image, corners):
    """Cut out the quadrilateral given by 4 corners and warp it to an upright rectangle."""
    rect = order_points(np.asarray(corners, dtype=np.float32))
    tl, tr, br, bl = rect
    max_width = int(max(np.linalg.norm(br - bl), np.linalg.norm(tr - tl)))
    max_height = int(max(np.linalg.norm(tr - br), np.linalg.norm(tl - bl)))
    dst = np.array(
        [[0, 0], [max_width - 1, 0], [max_width - 1, max_height - 1], [0, max_height - 1]],
        dtype=np.float32,
    )
    matrix = cv2.getPerspectiveTransform(rect, dst)
    return cv2.warpPerspective(image, matrix, (max_width, max_height))


def draw_spot(image, corners, color, thickness=1):
    pts = np.asarray(corners, dtype=np.int32).reshape(-1, 1, 2)
    cv2.polylines(image, [pts], isClosed=True, color=color, thickness=thickness, lineType=cv2.LINE_AA)
    return image


def draw_box(image, box, score, color=(255, 0, 0)):
    x1, y1, x2, y2 = map(int, box)
    cv2.rectangle(image, (x1, y1), (x2, y2), color, 2)
    cv2.putText(image, f"{score:.2f}", (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
    return image


def _to_xyxy(box):
    pts = np.asarray(box, dtype=np.float32).reshape(-1, 2)
    return pts[:, 0].min(), pts[:, 1].min(), pts[:, 0].max(), pts[:, 1].max()


def overlaps(spot, box, size_tolerance=0.5):
    """True if a spot (4 corners) and a detection box (x1, y1, x2, y2) overlap
    and their bounding-box areas are within `size_tolerance` ratio of each other."""
    ax1, ay1, ax2, ay2 = _to_xyxy(spot)
    bx1, by1, bx2, by2 = _to_xyxy(box)

    if min(ax2, bx2) <= max(ax1, bx1) or min(ay2, by2) <= max(ay1, by1):
        return False

    area_a = (ax2 - ax1) * (ay2 - ay1)
    area_b = (bx2 - bx1) * (by2 - by1)
    if area_a == 0 or area_b == 0:
        return False

    return min(area_a, area_b) / max(area_a, area_b) >= size_tolerance
