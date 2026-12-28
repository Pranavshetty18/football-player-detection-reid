"""Generate a synthetic sample clip so the video demo runs anywhere.

    pip install -r requirements-video.txt   # opencv is enough for this
    python -m scripts.make_sample_video --out sample.mp4
    python -m scripts.run_video sample.mp4 --out tracked-sample.mp4 --detector blob

Players are solid kit-coloured bodies on a muted pitch, moved by the
same simulator (``src/simulator.py``) that the tracker metrics use --
crossings and occlusions included. This is a *demo fixture*, not match
footage and not a detection benchmark: the blob detector recovers these
boxes by colour saturation alone, which says nothing about detecting
real players. Real footage goes through ``--detector yolo`` (default).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import simulator

# BGR kit colours, all highly saturated so SaturatedBlobDetector finds
# them; the pitch below is deliberately muted (low saturation).
KIT_BGR = {
    "home": (40, 40, 220),      # red
    "away": (220, 80, 40),      # blue
    "gk_home": (0, 220, 220),   # yellow
    "gk_away": (220, 0, 220),   # magenta
}
PITCH_BGR = (88, 118, 88)       # muted green, saturation well below kits
STRIPE_BGR = (98, 128, 98)
LINE_BGR = (235, 235, 235)


def kit_for(pid: int) -> str:
    """Kit assignment, mirroring ``src.simulator.simulate``."""
    if pid == 0:
        return "gk_home"
    if pid == 1:
        return "gk_away"
    return "home" if pid % 2 == 0 else "away"


def render_frame(cv2, np, gt: dict, width: int, height: int):
    """Draw one synthetic frame from ground-truth boxes (simulator px)."""
    frame = np.full((height, width, 3), PITCH_BGR, dtype=np.uint8)
    stripe_w = max(1, width // 10)
    for i in range(0, width, stripe_w * 2):
        cv2.rectangle(frame, (i, 0), (min(width, i + stripe_w), height),
                      STRIPE_BGR, -1)
    cv2.rectangle(frame, (12, 12), (width - 12, height - 12), LINE_BGR, 2)
    cv2.line(frame, (width // 2, 12), (width // 2, height - 12), LINE_BGR, 2)
    cv2.circle(frame, (width // 2, height // 2), height // 6, LINE_BGR, 2)

    sx, sy = width / simulator.W, height / simulator.H
    # Painter's order: larger y = nearer the camera = drawn last, so
    # occlusions in the clip match the simulator's occlusion model.
    for pid, box in sorted(gt.items(), key=lambda item: item[1][3]):
        x1, y1, x2, y2 = (int(box[0] * sx), int(box[1] * sy),
                          int(box[2] * sx), int(box[3] * sy))
        colour = KIT_BGR[kit_for(pid)]
        cv2.rectangle(frame, (x1, y1), (x2, y2), colour, -1)
        # White shirt number: a hole the blob detector must close over,
        # and a human-readable ground-truth id to check tracking against.
        cv2.putText(frame, str(pid + 1), (x1 + 3, y1 + 22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)
    return frame


def make_sample_video(out_path, *, frames=180, fps=25, width=960,
                      height=540, players=10, seed=7, cv2_module=None,
                      np_module=None) -> Path:
    """Write the synthetic clip; return its path. Raises ValueError on
    bad parameters and RuntimeError if the file cannot be written."""
    if frames < 1 or players < 1:
        raise ValueError("frames and players must be >= 1")
    if width < 160 or height < 120:
        raise ValueError("width/height too small for readable players "
                         "(min 160x120)")
    if fps <= 0:
        raise ValueError(f"fps must be > 0, got {fps}")
    if cv2_module is None or np_module is None:
        try:
            import cv2 as cv2_module
            import numpy as np_module
        except ImportError as exc:
            raise RuntimeError(
                f"OpenCV/NumPy not installed ({exc.name}). Run: "
                "pip install -r requirements-video.txt") from exc
    cv2, np = cv2_module, np_module

    out = Path(out_path)
    if out.parent != Path("."):
        out.parent.mkdir(parents=True, exist_ok=True)
    _, gt_per_frame = simulator.simulate(
        n_players=players, frames=frames, seed=seed)
    writer = cv2.VideoWriter(str(out), cv2.VideoWriter_fourcc(*"mp4v"),
                             fps, (width, height))
    if not writer.isOpened():
        writer.release()
        raise RuntimeError(f"could not open {out} for writing")
    try:
        for gt in gt_per_frame:
            writer.write(render_frame(cv2, np, gt, width, height))
    finally:
        writer.release()
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        prog="python -m scripts.make_sample_video",
        description="Write a synthetic sample clip (kit-coloured players "
                    "on a muted pitch) for the tracking demo.")
    ap.add_argument("--out", default="sample.mp4")
    ap.add_argument("--frames", type=int, default=180)
    ap.add_argument("--fps", type=int, default=25)
    ap.add_argument("--width", type=int, default=960)
    ap.add_argument("--height", type=int, default=540)
    ap.add_argument("--players", type=int, default=10)
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args(argv)
    try:
        out = make_sample_video(
            args.out, frames=args.frames, fps=args.fps, width=args.width,
            height=args.height, players=args.players, seed=args.seed)
    except (ValueError, RuntimeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    print(f"{args.frames} frames, {args.players} synthetic players -> {out}")
    print("next: python -m scripts.run_video "
          f"{out} --out tracked-sample.mp4 --detector blob")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
