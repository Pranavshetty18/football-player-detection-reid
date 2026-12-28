"""Track players in a video: detector -> tracker -> annotated video out.

Give it any video file on your laptop (drag the file into the terminal
to paste its path, quotes and ~ are handled):

    pip install -r requirements-video.txt
    python -m scripts.run_video "/path/to/match.mp4" --out tracked.mp4
    python -m scripts.run_video --input ~/Movies/match.mov

Persistent re-identification is ON by default: every identity is kept
in an appearance gallery for the whole video, so a player who leaves
the frame and comes back -- anywhere in the frame, minutes later --
gets the same #id back when the match is unambiguous. The terminal
prints every id with first/last frame and re-entry count, and a
``<output>-summary.json`` is written next to the annotated video.

No footage handy? Generate the synthetic sample clip and run the same
pipeline with the blob detector (plain OpenCV, no model download). The
blob detector only works on that synthetic clip -- it is not a person
detector; see ``SaturatedBlobDetector`` in ``src/detector.py``:

    python -m scripts.make_sample_video --out sample.mp4
    python -m scripts.run_video sample.mp4 --out tracked-sample.mp4 --detector blob

Options: ``--conf`` detector confidence floor, ``--max-frames`` stop
early, ``--trails N`` motion-trail length in frames (0 = off),
``--summary-json PATH`` write per-identity stats as JSON.
"""
from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.annotation import RunSummary, TrailBuffer, draw_tracks
from src.tracker import Tracker

INSTALL_HINT = "pip install -r requirements-video.txt"


class VideoError(RuntimeError):
    """A user-facing failure (bad input, unwritable output, ...)."""


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="python -m scripts.run_video",
        description="Detect + track players in a video and write an "
                    "annotated copy with a stable #id per player.")
    ap.add_argument("input", nargs="?", default=None,
                    help="input video file (mp4/avi/mov/...); any path on "
                         "your laptop -- drag the file into the terminal "
                         "to paste its path")
    ap.add_argument("--input", dest="input_opt", default=None, metavar="PATH",
                    help="same as the positional input path")
    ap.add_argument("--out", default="tracked.mp4",
                    help="annotated output video (default: tracked.mp4)")
    ap.add_argument("--weights", default="yolo11n.pt",
                    help="YOLO weights (default: yolo11n.pt, COCO person; "
                         "downloaded by ultralytics on first use)")
    ap.add_argument("--detector", choices=("yolo", "blob"), default="yolo",
                    help="yolo = YOLOv11 for real footage (default); "
                         "blob = saturated-colour blobs, synthetic "
                         "sample clip only")
    ap.add_argument("--conf", type=float, default=0.15,
                    help="detector confidence floor in (0, 1] "
                         "(default: 0.15; kept low so the tracker's "
                         "low-confidence rescue stage has detections "
                         "to work with -- raising it past ~0.5 disables "
                         "that stage)")
    ap.add_argument("--max-frames", type=int, default=None,
                    help="stop after this many frames (quick preview)")
    ap.add_argument("--trails", type=int, default=30,
                    help="motion-trail length in frames per player "
                         "(default: 30, 0 disables)")
    ap.add_argument("--summary-json", default=None, metavar="PATH",
                    help="write run stats JSON here (default: "
                         "<output-stem>-summary.json next to --out)")
    ap.add_argument("--no-persistent-reid", action="store_true",
                    help="disable whole-video re-identification (ids then "
                         "expire shortly after a player leaves the frame)")
    ap.add_argument("--reid-max-distance", type=float, default=0.28,
                    metavar="D",
                    help="max appearance-gallery distance to reclaim an "
                         "old id after re-entry, in [0, 1] (default: 0.28; "
                         "lower = stricter, fewer wrong merges)")
    ap.add_argument("--reid-margin", type=float, default=0.06, metavar="M",
                    help="best gallery match must beat the second-best "
                         "dormant identity by this much, in [0, 1] "
                         "(default: 0.06; protects identical-kit teammates)")
    return ap


def parse_args(argv=None):
    ap = build_parser()
    args = ap.parse_args(argv)
    if not 0.0 < args.conf <= 1.0:
        ap.error(f"--conf must be in (0, 1], got {args.conf}")
    if args.max_frames is not None and args.max_frames < 1:
        ap.error(f"--max-frames must be >= 1, got {args.max_frames}")
    if args.trails < 0:
        ap.error(f"--trails must be >= 0, got {args.trails}")
    if args.input and args.input_opt and args.input != args.input_opt:
        ap.error("give the input video once (positional or --input)")
    args.input = args.input_opt or args.input
    if not args.input:
        ap.error("no input video: python -m scripts.run_video "
                 '"/path/to/match.mp4" --out tracked.mp4')
    for name in ("reid_max_distance", "reid_margin"):
        value = getattr(args, name)
        if not 0.0 <= value <= 1.0:
            ap.error(f"--{name.replace('_', '-')} must be in [0, 1], "
                     f"got {value}")
    return args


def _import_cv2():
    try:
        import cv2
    except ImportError as exc:
        raise VideoError(
            f"OpenCV is not installed ({exc.name}). Run: {INSTALL_HINT}"
        ) from exc
    return cv2


def make_detector(args):
    """Build the requested detector, with install hints on failure."""
    if args.detector == "blob":
        from src.detector import SaturatedBlobDetector
        return SaturatedBlobDetector()
    try:
        from src.detector import YoloDetector
        return YoloDetector(args.weights, conf=args.conf)
    except ImportError as exc:
        raise VideoError(
            f"ultralytics is not installed ({exc.name}). "
            f"Run: {INSTALL_HINT}  (or use --detector blob on the "
            f"synthetic sample clip)") from exc
    except Exception as exc:  # bad weights path, failed download, ...
        raise VideoError(
            f"could not load YOLO weights {args.weights!r}: {exc}") from exc


def _preflight(in_path: Path, out: Path) -> None:
    """Cheap checks that must fail before loading a (heavy) detector."""
    in_path = in_path.expanduser()
    if not in_path.is_file():
        raise VideoError(f"input video not found: {in_path}")
    if in_path.resolve() == out.resolve():
        raise VideoError("--out must differ from the input video "
                         "(refusing to overwrite the source)")


def run_video(input_path, out_path, detector, *, tracker=None,
              max_frames=None, trail_len=30, summary_json=None,
              conf=None, detector_name=None, cv2_module=None) -> dict:
    """Process one video end-to-end; return the summary dict.

    ``detector`` is any object with ``detect(frame) -> list[Detection]``
    and ``cv2_module`` defaults to real OpenCV; both are injectable so
    tests can drive the whole pipeline with fakes and no heavy deps.
    Raises :class:`VideoError` with a plain-language message on any
    input/output problem instead of a traceback or a silent empty file.
    """
    in_path = Path(input_path).expanduser()
    out = Path(out_path).expanduser()
    _preflight(in_path, out)
    if max_frames is not None and max_frames < 1:
        raise VideoError(f"max_frames must be >= 1, got {max_frames}")
    if trail_len < 0:
        raise VideoError(f"trail_len must be >= 0, got {trail_len}")
    if out.parent != Path("."):
        out.parent.mkdir(parents=True, exist_ok=True)

    cv2 = cv2_module if cv2_module is not None else _import_cv2()
    cap = cv2.VideoCapture(str(in_path))
    if not cap.isOpened():
        cap.release()
        raise VideoError(
            f"could not open {in_path} as a video "
            "(unsupported codec or corrupt file?)")
    writer = None
    try:
        fps = cap.get(cv2.CAP_PROP_FPS)
        if not fps or math.isnan(fps) or fps <= 0:
            fps = 25.0  # some containers report 0; a sane default beats 0
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)

        tracker = tracker if tracker is not None else Tracker(
            persistent_reid=True, max_age=30)
        trails = TrailBuffer(max_points=trail_len)
        summary = RunSummary()
        frame_no = 0
        truncated = False
        while True:
            if max_frames is not None and frame_no >= max_frames:
                # Peek one frame so the flag is honest when --max-frames
                # happens to equal the video's exact length.
                truncated, _ = cap.read()
                break
            ok, frame = cap.read()
            if not ok:
                break
            frame_no += 1
            if writer is None:
                # Prefer the container's size; fall back to the first
                # frame's actual shape (some codecs report 0x0).
                if width <= 0 or height <= 0:
                    height, width = frame.shape[:2]
                writer = cv2.VideoWriter(
                    str(out), cv2.VideoWriter_fourcc(*"mp4v"), fps,
                    (width, height))
                if not writer.isOpened():
                    raise VideoError(
                        f"could not open {out} for writing "
                        "(check the directory exists and is writable; "
                        "the .mp4 extension selects the codec)")
            try:
                detections = detector.detect(frame)
            except Exception as exc:
                raise VideoError(
                    f"detector failed on frame {frame_no}: {exc}") from exc
            if conf is not None:
                detections = [d for d in detections if d.score >= conf]
            tracks = tracker.update(detections)
            trails.update(frame_no, tracks)
            draw_tracks(frame, tracks, cv2, trails=trails)
            writer.write(frame)
            summary.observe(frame_no, tracks, len(detections))

        if frame_no == 0:
            raise VideoError(f"{in_path} contained no readable frames")
        extra = {
            "input": in_path.name,
            "output": out.name,
            "detector": detector_name or type(detector).__name__,
            "conf": conf,
            "trail_len": trail_len,
            "fps": fps,
            "width": width,
            "height": height,
            "stitches": tracker.stitches,
            "persistent_reid": tracker.persistent_reid,
            "reentries": tracker.reentries,
            "reentry_events": tracker.reentry_events,
            "truncated_by_max_frames": truncated,
        }
        if summary_json:
            return summary.write_json(summary_json, **extra)
        return summary.to_dict(**extra)
    finally:
        cap.release()
        if writer is not None:
            writer.release()


def default_summary_path(out: str) -> str:
    path = Path(out).expanduser()
    return str(path.with_name(f"{path.stem}-summary.json"))


def main(argv=None) -> int:
    args = parse_args(argv)
    summary_json = args.summary_json or default_summary_path(args.out)
    try:
        _preflight(Path(args.input), Path(args.out))
        detector = make_detector(args)
        tracker = Tracker(
            persistent_reid=not args.no_persistent_reid,
            max_age=30,
            reid_max_distance=args.reid_max_distance,
            reid_margin=args.reid_margin)
        summary = run_video(
            args.input, args.out, detector, tracker=tracker,
            max_frames=args.max_frames, trail_len=args.trails,
            summary_json=summary_json, conf=args.conf,
            detector_name=args.detector)
    except VideoError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    note = " (stopped early: --max-frames)" \
        if summary["truncated_by_max_frames"] else ""
    print(f"{summary['frames_processed']} frames{note}, "
          f"{summary['identities']} identities, "
          f"{summary['reentries']} re-entries with the same id, "
          f"{summary['stitches']} occlusion stitches -> {args.out}")
    for t in summary["tracks"]:
        print(f"  #{t['id']}: frames {t['first_frame']}-{t['last_frame']}, "
              f"seen {t['frames_seen']}, segments {t['segments']}, "
              f"re-entries {t['reentries']}")
    print(f"summary -> {summary_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
