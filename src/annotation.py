"""Annotation + run-summary logic for the video demo.

Everything except :func:`draw_tracks` is pure stdlib, so colours, label
placement, trails and the summary JSON are unit-testable with no OpenCV,
NumPy or YOLO installed. ``draw_tracks`` takes the ``cv2`` module as an
argument (imported lazily by the caller) for the same reason: tests pass
a recording fake instead of the real library.
"""
from __future__ import annotations

import json
from collections import deque
from pathlib import Path

# BGR palette (OpenCV channel order). Chosen to stay distinguishable on a
# green pitch and from each other; ids cycle through it, so id 1 and id 13
# share a colour but never a label. Colour is a reading aid, not identity:
# the "#id" text is the identity.
PALETTE_BGR: tuple[tuple[int, int, int], ...] = (
    (0, 200, 255),    # amber
    (255, 120, 0),    # blue
    (0, 0, 255),      # red
    (255, 0, 200),    # magenta
    (0, 255, 255),    # yellow
    (255, 255, 0),    # cyan
    (128, 0, 255),    # orange-red
    (255, 0, 128),    # violet
    (0, 140, 255),    # orange
    (200, 255, 0),    # chartreuse
    (255, 180, 255),  # pink
    (180, 105, 255),  # salmon
)


def color_for_id(track_id: int) -> tuple[int, int, int]:
    """Deterministic BGR colour for a track id (ids start at 1)."""
    if track_id < 1:
        raise ValueError(f"track_id must be >= 1, got {track_id}")
    return PALETTE_BGR[(track_id - 1) % len(PALETTE_BGR)]


def text_color_for(background_bgr: tuple[int, int, int]) -> tuple[int, int, int]:
    """Black or white label text, whichever contrasts with the label bg."""
    b, g, r = background_bgr
    luminance = 0.114 * b + 0.587 * g + 0.299 * r
    return (0, 0, 0) if luminance > 150 else (255, 255, 255)


def clamp_box(box, frame_w: int, frame_h: int) -> tuple[int, int, int, int]:
    """Float box -> int box clipped inside the frame (may be degenerate)."""
    x1, y1, x2, y2 = (int(round(v)) for v in box)
    return (max(0, min(x1, frame_w - 1)), max(0, min(y1, frame_h - 1)),
            max(0, min(x2, frame_w - 1)), max(0, min(y2, frame_h - 1)))


def label_rect(box, frame_w: int, frame_h: int,
               text_w: int, text_h: int, pad: int = 4
               ) -> tuple[int, int, int, int]:
    """Where the filled "#id" label background goes, always in-frame.

    Preferred spot is directly above the box's top-left corner. Near the
    top edge it flips to inside the box instead of being clipped away
    (the old demo drew text at ``y1 - 6``, which vanished for players at
    the top of the frame); near the right edge it slides left.
    Returns ``(x1, y1, x2, y2)`` of the background rectangle.
    """
    label_w, label_h = text_w + 2 * pad, text_h + 2 * pad
    x1 = max(0, min(int(round(box[0])), max(0, frame_w - label_w)))
    above_y = int(round(box[1])) - label_h
    y1 = above_y if above_y >= 0 else max(0, int(round(box[1])))
    y1 = min(y1, max(0, frame_h - label_h))
    return (x1, y1, min(frame_w, x1 + label_w), min(frame_h, y1 + label_h))


class TrailBuffer:
    """Recent centre points per track id, for drawing motion trails.

    ``max_points`` is the trail length in frames; 0 disables trails.
    Ids unseen for ``forget_after`` frames are dropped so a long video
    does not accumulate a trail for every identity ever seen -- but the
    window is generous, so a player who reappears after a normal
    occlusion keeps their trail; after a long absence the trail is
    dropped rather than drawing a line across the pitch -- the #id
    label, not the trail, carries the persistent identity.
    """

    def __init__(self, max_points: int = 30, forget_after: int = 90):
        if max_points < 0:
            raise ValueError(f"max_points must be >= 0, got {max_points}")
        self.max_points = max_points
        self.forget_after = forget_after
        self._points: dict[int, deque] = {}
        self._last_seen: dict[int, int] = {}

    def update(self, frame_no: int, tracks) -> None:
        if self.max_points == 0:
            return
        for t in tracks:
            x1, y1, x2, y2 = t.box
            centre = (int(round((x1 + x2) / 2)), int(round((y1 + y2) / 2)))
            trail = self._points.setdefault(
                t.track_id, deque(maxlen=self.max_points))
            if not trail or trail[-1] != centre:
                trail.append(centre)
            self._last_seen[t.track_id] = frame_no
        stale = [tid for tid, seen in self._last_seen.items()
                 if frame_no - seen > self.forget_after]
        for tid in stale:
            del self._points[tid]
            del self._last_seen[tid]

    def points_for(self, track_id: int) -> list[tuple[int, int]]:
        return list(self._points.get(track_id, ()))


class RunSummary:
    """Accumulates per-identity stats while a video is processed."""

    def __init__(self):
        self.frames_processed = 0
        self.detections_total = 0
        self._tracks: dict[int, dict] = {}

    def observe(self, frame_no: int, tracks, n_detections: int) -> None:
        self.frames_processed = max(self.frames_processed, frame_no)
        self.detections_total += n_detections
        for t in tracks:
            entry = self._tracks.setdefault(t.track_id, {
                "id": t.track_id, "first_frame": frame_no,
                "last_frame": frame_no, "frames_seen": 0,
                "segments": 1, "reentries": 0})
            if frame_no - entry["last_frame"] > 1 and entry["frames_seen"]:
                entry["segments"] += 1  # left and came back under same id
            entry["last_frame"] = frame_no
            entry["frames_seen"] += 1
            entry["reentries"] = max(entry["reentries"],
                                     getattr(t, "reentries", 0))

    def to_dict(self, **extra) -> dict:
        tracks = [self._tracks[tid] for tid in sorted(self._tracks)]
        seen = sum(t["frames_seen"] for t in tracks)
        summary = {
            "frames_processed": self.frames_processed,
            "detections_total": self.detections_total,
            "identities": len(tracks),
            "avg_tracks_per_frame": (
                round(seen / self.frames_processed, 3)
                if self.frames_processed else 0.0),
            "tracks": tracks,
        }
        summary.update(extra)
        return summary

    def write_json(self, path, **extra) -> dict:
        summary = self.to_dict(**extra)
        path = Path(path)
        if path.parent != Path("."):
            path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(summary, indent=2) + "\n")
        return summary


def draw_tracks(frame, tracks, cv2, trails: TrailBuffer | None = None,
                thickness: int = 2) -> None:
    """Draw trails, per-id boxes and filled "#id" labels in place.

    ``frame`` only needs a ``shape`` attribute here; all drawing goes
    through the passed-in ``cv2`` module, so tests can record the calls
    with a fake instead of needing real OpenCV.
    """
    frame_h, frame_w = frame.shape[:2]
    font = cv2.FONT_HERSHEY_SIMPLEX
    for t in tracks:
        colour = color_for_id(t.track_id)
        if trails is not None:
            points = trails.points_for(t.track_id)
            # Segment-by-segment so the trail tapers towards its tail.
            for i in range(1, len(points)):
                seg_thickness = max(1, round(thickness * i / len(points)))
                cv2.line(frame, points[i - 1], points[i], colour, seg_thickness)
        x1, y1, x2, y2 = clamp_box(t.box, frame_w, frame_h)
        if x2 <= x1 or y2 <= y1:
            continue  # box entirely outside the frame; nothing to draw
        cv2.rectangle(frame, (x1, y1), (x2, y2), colour, thickness)
        label = f"#{t.track_id}"
        (text_w, text_h), baseline = cv2.getTextSize(label, font, 0.6, 2)
        lx1, ly1, lx2, ly2 = label_rect(
            (x1, y1, x2, y2), frame_w, frame_h, text_w, text_h)
        cv2.rectangle(frame, (lx1, ly1), (lx2, ly2), colour, -1)
        cv2.putText(frame, label, (lx1 + 4, ly2 - 4 - baseline // 2),
                    font, 0.6, text_color_for(colour), 2)
