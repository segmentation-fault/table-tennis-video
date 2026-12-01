"""Table geometry: corner detection on a median background + image<->table homography.

Table frame (metres): x along the length, 0 = left end in the image, 2.74 = right end;
y across the width, 0 = far (camera-distant) side, 1.525 = near side. Net at x = 1.37.
"""
from __future__ import annotations

import cv2
import numpy as np

TABLE_L, TABLE_W = 2.74, 1.525
NET_X = TABLE_L / 2


def median_background(video: str, frames: list[int]) -> np.ndarray:
    cap = cv2.VideoCapture(video)
    imgs = []
    for f in frames:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(f))
        ok, img = cap.read()
        if ok:
            imgs.append(img)
    cap.release()
    return np.median(np.stack(imgs), axis=0).astype(np.uint8)


def detect_table_corners(img: np.ndarray, y_min: int = 595, y_max: int = 820) -> np.ndarray:
    """Return 4x2 corners ordered [far-left, far-right, near-right, near-left] (image px)."""
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, (95, 90, 60), (130, 255, 255))
    mask[:y_min] = 0
    mask[y_max:] = 0
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 41), np.uint8))  # bridge the net
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(mask)
    i = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
    comp = (lab == i).astype(np.uint8) * 255
    c = max(cv2.findContours(comp, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0], key=cv2.contourArea)
    hull = cv2.convexHull(c)
    quad = None
    for eps in np.linspace(0.002, 0.05, 100):
        ap = cv2.approxPolyDP(hull, eps * cv2.arcLength(hull, True), True)
        if len(ap) == 4:
            quad = ap.reshape(4, 2).astype(float)
            break
    if quad is None:
        raise RuntimeError("table quadrilateral not found")
    return order_corners(quad)


def order_corners(q: np.ndarray) -> np.ndarray:
    q = q[np.argsort(q[:, 1])]            # by y: first two = far edge
    far, near = q[:2], q[2:]
    far = far[np.argsort(far[:, 0])]
    near = near[np.argsort(near[:, 0])]
    return np.array([far[0], far[1], near[1], near[0]])


TABLE_PTS = np.array([[0, 0], [TABLE_L, 0], [TABLE_L, TABLE_W], [0, TABLE_W]], float)


class Table:
    def __init__(self, corners_px):
        self.corners = np.asarray(corners_px, float)
        self.H = cv2.getPerspectiveTransform(self.corners.astype(np.float32), TABLE_PTS.astype(np.float32))
        self.Hinv = np.linalg.inv(self.H)

    def to_table(self, pts_px) -> np.ndarray:
        p = np.asarray(pts_px, float).reshape(-1, 1, 2)
        return cv2.perspectiveTransform(p, self.H).reshape(-1, 2)

    def to_image(self, pts_m) -> np.ndarray:
        p = np.asarray(pts_m, float).reshape(-1, 1, 2)
        return cv2.perspectiveTransform(p, self.Hinv).reshape(-1, 2)

    def contains_px(self, pt, margin_px: float = 0.0) -> bool:
        return cv2.pointPolygonTest(self.corners.astype(np.float32), tuple(map(float, pt)), True) >= -margin_px

    @property
    def net_px(self) -> np.ndarray:
        """Image x of the net line at far and near edges."""
        return self.to_image([[NET_X, 0], [NET_X, TABLE_W]])

    def side(self, pt_px) -> str:
        """'L' or 'R' half (in image terms) for a point on the table plane."""
        return "L" if self.to_table([pt_px])[0, 0] < NET_X else "R"
