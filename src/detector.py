"""Real-video detector adapter: YOLOv11 (ultralytics) + OpenCV.

Kept behind lazy imports so the tracker, simulator, metrics and tests run
with zero heavy dependencies. On real footage:

    pip install ultralytics opencv-python-headless
    python -m scripts.run_video match.mp4 --out tracked.mp4

Appearance is a multi-part descriptor (hair/head, torso, shorts,
legs/socks): each part contributes a hue histogram of its saturated
pixels plus a brightness histogram, so a white kit, black shorts or
blond hair still register. Teammates share a shirt, but shorts, socks,
skin and hair differ a little -- that little is what whole-video
re-identification (``src/tracker.py``) matches against its gallery.
It is still colour statistics, not a learned re-ID embedding.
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


# (top, bottom, weight) as fractions of box height. Torso dominates (the
# shirt), shorts/socks/hair break ties between teammates.
_PARTS = ((0.00, 0.16, 0.15), (0.16, 0.55, 0.45),
          (0.55, 0.78, 0.25), (0.78, 1.00, 0.15))


def _part_vector(hsv_crop):
    """12-dim part descriptor: 8 hue bins (70%) + 4 brightness bins (30%)."""
    import numpy as _np
    sat = hsv_crop[:, :, 1]
    hues = hsv_crop[:, :, 0][sat > 70]
    if hues.size >= 20:
        hue_hist, _ = _np.histogram(hues, bins=8, range=(0, 180))
        hue_hist = hue_hist / hue_hist.sum()
    else:
        hue_hist = _np.full(8, 1.0 / 8)  # no saturated colour: say so
    val_hist, _ = _np.histogram(hsv_crop[:, :, 2], bins=4, range=(0, 256))
    val_hist = val_hist / max(1, val_hist.sum())
    return list(0.7 * hue_hist) + list(0.3 * val_hist)


def appearance_descriptor(frame_bgr, box):
    """48-dim multi-part appearance descriptor for one player box.

    Central 70% of the box width only, so neighbouring players and grass
    at the box edges contaminate it less. Returns () for a degenerate
    box (appearance unknown -- the tracker treats that as neutral, never
    as a match). The vector sums to 1, so histogram-intersection distance
    in the tracker works unchanged.
    """
    import cv2
    x1, y1, x2, y2 = (int(v) for v in box)
    h, w = frame_bgr.shape[:2]
    x1, x2 = max(0, x1), min(w, x2)
    y1, y2 = max(0, y1), min(h, y2)
    if x2 - x1 < 4 or y2 - y1 < 8:
        return ()
    pad = int(0.15 * (x2 - x1))
    crop = frame_bgr[y1:y2, x1 + pad:x2 - pad]
    if crop.size == 0:
        return ()
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    height = hsv.shape[0]
    descriptor: list[float] = []
    for top, bottom, weight in _PARTS:
        part = hsv[int(top * height):max(int(top * height) + 1,
                                         int(bottom * height))]
        descriptor.extend(weight * v for v in _part_vector(part))
    total = sum(descriptor) or 1.0
    return tuple(float(v / total) for v in descriptor)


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
                appearance=appearance_descriptor(frame_bgr, box)))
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
                appearance=appearance_descriptor(frame_bgr, box)))
        # Deterministic order (left to right) so runs are reproducible.
        dets.sort(key=lambda d: d.box[0])
        return nms(dets, iou_threshold=0.5)
