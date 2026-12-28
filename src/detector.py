"""Real-video detector adapter: YOLOv11 (ultralytics) + OpenCV.

Kept behind lazy imports so the tracker, simulator, metrics and tests run
with zero heavy dependencies. On real footage:

    pip install ultralytics opencv-python-headless
    python -m scripts.run_video match.mp4 --out tracked.mp4

Jersey appearance is extracted from the top half of each box (shirt, not
shorts/legs/grass) as a 4-bin hue histogram -- crude, but it is exactly
the signal that separates the two kits at a crossing, and it needs no
re-ID network or training data.
"""
from __future__ import annotations
from .geometry import Detection, nms


def jersey_histogram(frame_bgr, box, bins=4):
    """Normalised hue histogram of the shirt region. Needs opencv + numpy."""
    import cv2
    import numpy as np
    x1, y1, x2, y2 = (int(v) for v in box)
    h, w = frame_bgr.shape[:2]
    x1, x2 = max(0, x1), min(w, x2)
    y1, y2 = max(0, y1), min(h, y1 + max(1, (y2 - y1) // 2))
    crop = frame_bgr[y1:y2, x1:x2]
    if crop.size == 0:
        return ()
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    # Ignore low-saturation pixels (white lines, skin, grey) -- kit colour
    # is saturated; grass green lands in its own bin and is roughly
    # constant across players, so it dilutes rather than misleads.
    mask = hsv[:, :, 1] > 70
    hues = hsv[:, :, 0][mask]
    if hues.size < 20:
        return ()
    hist, _ = np.histogram(hues, bins=bins, range=(0, 180))
    total = hist.sum()
    return tuple(float(v / total) for v in hist) if total else ()


class YoloDetector:
    """YOLOv11 person detector. Default weights yolo11n.pt (COCO).

    COCO 'person' is a starting point, not a football model: expect
    misses on small/far-side players and no ball/referee distinction.
    Fine-tune on a labelled pitch dataset before claiming accuracy --
    this repo deliberately reports no real-footage mAP.
    """

    def __init__(self, weights="yolo11n.pt", conf=0.15, person_class=0):
        from ultralytics import YOLO  # lazy: heavy
        self.model = YOLO(weights)
        self.conf = conf
        self.person_class = person_class

    def detect(self, frame_bgr) -> list[Detection]:
        result = self.model.predict(frame_bgr, conf=self.conf,
                                    classes=[self.person_class],
                                    verbose=False)[0]
        dets = []
        for box, score in zip(result.boxes.xyxy.tolist(),
                              result.boxes.conf.tolist()):
            dets.append(Detection(
                box=tuple(float(v) for v in box), score=float(score),
                appearance=jersey_histogram(frame_bgr, box)))
        return nms(dets, iou_threshold=0.5)


class SaturatedBlobDetector:
    """Detector for the SYNTHETIC sample clip only -- not a person detector.

    ``scripts.make_sample_video`` draws players as solid, highly saturated
    kit-coloured bodies on a muted pitch, so a saturation threshold +
    contours recovers their boxes with plain OpenCV and no model download.
    That makes the tracker/annotation demo runnable end-to-end without
    footage or YOLO weights. It will not find real players in real
    footage; use :class:`YoloDetector` for that.

    ``score`` is a constant 0.95 placeholder (there is no confidence to
    report), chosen above the tracker's high-confidence threshold.
    """

    def __init__(self, min_area: int = 400, saturation: int = 140):
        self.min_area = min_area
        self.saturation = saturation

    def detect(self, frame_bgr) -> list[Detection]:
        import cv2
        hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
        mask = cv2.inRange(hsv, (0, self.saturation, 60), (180, 255, 255))
        # Close the white shirt-number hole and smooth the silhouette.
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        contours, _ = cv2.findContours(
            mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        dets = []
        for contour in contours:
            if cv2.contourArea(contour) < self.min_area:
                continue
            x, y, w, h = cv2.boundingRect(contour)
            box = (float(x), float(y), float(x + w), float(y + h))
            dets.append(Detection(
                box=box, score=0.95,
                appearance=jersey_histogram(frame_bgr, box)))
        # Deterministic order (left to right) so runs are reproducible.
        dets.sort(key=lambda d: d.box[0])
        return nms(dets, iou_threshold=0.5)
