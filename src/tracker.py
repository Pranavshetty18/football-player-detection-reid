"""Occlusion-aware multi-object tracker with identity stitching.

Why not just "YOLO + nearest centre" (the generic tutorial version)?
On a football pitch players cross each other constantly. A centre-distance
tracker swaps identities at every crossing and fragments a track every time
a player is occluded. This tracker attacks exactly that:

1. Two-stage association (ByteTrack idea): match high-confidence detections
   first, then give low-confidence detections a second chance to match
   *existing* tracks only -- they can rescue an occluded player but can
   never spawn a new identity, so they don't create false tracks.
2. Cost = motion (predicted centre distance, constant-velocity model)
   + appearance (jersey colour histogram distance). Motion alone fails at
   crossings (both players are near both predictions); jersey colour alone
   fails for teammates in identical kits. The sum survives both.
3. Tracklet stitching: when a track dies (occlusion longer than max_age)
   and a new track is born nearby shortly after with a similar jersey,
   merge them back into one identity instead of reporting two players.
   This is the part generic demos skip, and it is measured directly by
   the ID-switch / fragmentation metrics in metrics.py.

Assignment is greedy by ascending cost with a gate -- O(n*m) and, at
22 players, indistinguishable from Hungarian in practice while staying
dependency-free and easy to explain.
"""
from __future__ import annotations
import math
from dataclasses import dataclass, field

from .config import TrackerConfig
from .geometry import Detection, iou


def histogram_distance(a: tuple[float, ...], b: tuple[float, ...]) -> float:
    """1 - histogram intersection, in [0, 1]. Unknown appearance = 0.5 (neutral)."""
    if not a or not b or len(a) != len(b):
        return 0.5
    return 1.0 - sum(min(x, y) for x, y in zip(a, b))


def _dedupe(detections: list[Detection]) -> list[Detection]:
    """Drop exact-duplicate boxes (same box, same jersey), higher score wins.

    Input order is preserved so association tie-breaking is unchanged for
    duplicate-free input (the simulator's regression numbers rely on it).
    """
    kept: list[Detection] = []
    for det in detections:
        for i, other in enumerate(kept):
            if (det.box == other.box and histogram_distance(
                    det.appearance, other.appearance) <= 0.1):
                if det.score > other.score:
                    kept[i] = det
                break
        else:
            kept.append(det)
    return kept


@dataclass
class Track:
    track_id: int
    box: tuple
    appearance: tuple[float, ...] = ()
    velocity: tuple[float, float] = (0.0, 0.0)
    age_since_seen: int = 0
    hits: int = 1
    born_frame: int = 0
    last_frame: int = 0
    history: list = field(default_factory=list)  # (frame, box)

    def predicted_centre(self) -> tuple[float, float]:
        x1, y1, x2, y2 = self.box
        cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
        step = self.age_since_seen + 1
        return (cx + self.velocity[0] * step, cy + self.velocity[1] * step)


class Tracker:
    """Stateful tracker: feed one frame of detections per ``update`` call.

    Pass a :class:`~src.config.TrackerConfig`, or individual keyword
    overrides (validated the same way), e.g. ``Tracker(max_age=5)``.
    """

    def __init__(self, config: TrackerConfig | None = None, **overrides: float):
        if config is not None and overrides:
            raise TypeError("pass either config= or keyword overrides, not both")
        cfg = config if config is not None else TrackerConfig.from_dict(overrides)
        self.config = cfg
        self.high_thresh, self.low_thresh = cfg.high_thresh, cfg.low_thresh
        self.max_age, self.gate_px = cfg.max_age, cfg.gate_px
        self.appearance_weight = cfg.appearance_weight
        self.stitch_window, self.stitch_gate_px = cfg.stitch_window, cfg.stitch_gate_px
        self.stitch_max_hist = cfg.stitch_max_hist
        self.tracks: list[Track] = []
        self.dead: list[Track] = []       # recently ended, candidates for stitching
        self.next_id = 1
        self.frame = 0
        self.stitches = 0

    # -- cost -------------------------------------------------------------
    def _cost(self, track: Track, det: Detection) -> float | None:
        px, py = track.predicted_centre()
        cx, cy = det.centre
        dist = math.hypot(px - cx, py - cy)
        if dist > self.gate_px:
            return None
        # IoU bonus: overlapping boxes are almost certainly the same player.
        overlap_bonus = 30.0 * iou(track.box, det.box)
        return dist + self.appearance_weight * histogram_distance(
            track.appearance, det.appearance) - overlap_bonus

    def _associate(self, tracks: list[Track], dets: list[Detection]):
        pairs = []
        for ti, t in enumerate(tracks):
            for di, d in enumerate(dets):
                c = self._cost(t, d)
                if c is not None:
                    pairs.append((c, ti, di))
        pairs.sort()
        used_t, used_d, matches = set(), set(), []
        for _, ti, di in pairs:
            if ti not in used_t and di not in used_d:
                used_t.add(ti); used_d.add(di); matches.append((ti, di))
        return matches, used_t, used_d

    # -- main step ----------------------------------------------------------
    def update(self, detections: list[Detection]) -> list[Track]:
        self.frame += 1
        # Exact duplicates (a detector double-firing on one player) must
        # not spawn a second identity. Only identical boxes with a
        # near-identical jersey are dropped: near-duplicates are the
        # detector's NMS job, and two genuinely overlapping players can
        # legitimately have very high IoU (opponents at a crossing can
        # share a box exactly, separated only by kit colour).
        detections = _dedupe(list(detections))
        high = [d for d in detections if d.score >= self.high_thresh]
        low = [d for d in detections if self.low_thresh <= d.score < self.high_thresh]

        # Stage 1: high-confidence detections vs all live tracks.
        matches, used_t, used_d = self._associate(self.tracks, high)
        matched_tracks = set()
        for ti, di in matches:
            self._apply(self.tracks[ti], high[di]); matched_tracks.add(ti)

        # Stage 2: low-confidence detections may only rescue unmatched tracks.
        remaining = [t for i, t in enumerate(self.tracks) if i not in matched_tracks]
        matches2, _, _ = self._associate(remaining, low)
        rescued = set()
        for ti, di in matches2:
            self._apply(remaining[ti], low[di]); rescued.add(id(remaining[ti]))

        # Age unmatched tracks; retire the stale ones to the stitching pool.
        survivors = []
        for i, t in enumerate(self.tracks):
            if i in matched_tracks or id(t) in rescued:
                survivors.append(t)
            else:
                t.age_since_seen += 1
                if t.age_since_seen <= self.max_age:
                    survivors.append(t)
                else:
                    self.dead.append(t)
        self.tracks = survivors

        # Unmatched high-confidence detections start new tracks -- after
        # checking whether they are really an occluded player reappearing.
        for di, det in enumerate(high):
            if di not in used_d:
                self.tracks.append(self._birth(det))

        self.dead = [t for t in self.dead
                     if self.frame - t.last_frame <= self.stitch_window]
        return [t for t in self.tracks if t.age_since_seen == 0]

    def _apply(self, track: Track, det: Detection) -> None:
        old_cx, old_cy = (track.box[0] + track.box[2]) / 2, (track.box[1] + track.box[3]) / 2
        cx, cy = det.centre
        gap = track.age_since_seen + 1
        # Exponential smoothing: one jittery detection must not flip velocity.
        vx, vy = (cx - old_cx) / gap, (cy - old_cy) / gap
        track.velocity = (0.6 * track.velocity[0] + 0.4 * vx,
                          0.6 * track.velocity[1] + 0.4 * vy)
        track.box = det.box
        if det.appearance:
            track.appearance = det.appearance
        track.age_since_seen = 0
        track.hits += 1
        track.last_frame = self.frame
        track.history.append((self.frame, det.box))

    def _birth(self, det: Detection) -> Track:
        """New track, or a stitched resurrection of a recently dead one."""
        cx, cy = det.centre
        best, best_cost = None, None
        for t in self.dead:
            gap = self.frame - t.last_frame
            px, py = t.predicted_centre()
            # Extrapolate over the whole occlusion, not one frame.
            px += t.velocity[0] * gap
            py += t.velocity[1] * gap
            dist = math.hypot(px - cx, py - cy)
            hist = histogram_distance(t.appearance, det.appearance)
            if dist <= self.stitch_gate_px and hist <= self.stitch_max_hist:
                cost = dist + self.appearance_weight * hist
                if best_cost is None or cost < best_cost:
                    best, best_cost = t, cost
        if best is not None:
            self.dead.remove(best)
            self.stitches += 1
            best.age_since_seen = 0
            self._apply(best, det)
            return best
        track = Track(track_id=self.next_id, box=det.box,
                      appearance=det.appearance, born_frame=self.frame,
                      last_frame=self.frame, history=[(self.frame, det.box)])
        self.next_id += 1
        return track
