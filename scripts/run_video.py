"""Track players in a real video: YOLOv11 + OpenCV + this tracker.

    pip install ultralytics opencv-python-headless
    python -m scripts.run_video match.mp4 --out tracked.mp4
"""
import argparse
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.detector import YoloDetector
from src.tracker import Tracker


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video")
    ap.add_argument("--out", default="tracked.mp4")
    ap.add_argument("--weights", default="yolo11n.pt")
    args = ap.parse_args()

    import cv2
    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        raise SystemExit(f"cannot open {args.video}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    writer = cv2.VideoWriter(args.out, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    detector, tracker, frame_no = YoloDetector(args.weights), Tracker(), 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame_no += 1
        for t in tracker.update(detector.detect(frame)):
            x1, y1, x2, y2 = (int(v) for v in t.box)
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(frame, f"#{t.track_id}", (x1, y1 - 6),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        writer.write(frame)
    cap.release(); writer.release()
    print(f"{frame_no} frames, {tracker.next_id - 1} identities, "
          f"{tracker.stitches} occlusion stitches -> {args.out}")


if __name__ == "__main__":
    main()
