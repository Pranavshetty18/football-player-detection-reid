"""Occlusion-aware multi-object tracker with persistent re-identification.

Why not just "YOLO + nearest centre" (the generic tutorial version)?
On a football pitch players cross each other constantly. A centre-distance
tracker swaps identities at every crossing and fragments a track every time
a player is occluded or leaves the frame. This tracker attacks exactly that:

1. Two-stage association (ByteTrack idea): match high-confidence detections
   first, then give low-confidence detections a second chance to match
   *existing* tracks only -- they can rescue an occluded player but can
   never spawn a new identity, so they don't create false tracks.
2. Cost = motion (predicted centre distance, constant-velocity model)
   + appearance (multi-part kit/body histogram distance to the track's
   appearance *gallery*, not just its last sighting). Motion alone fails
   at crossings; colour alone fails for teammates in identical kits.
3. Tracklet stitching: when a track dies (occlusion longer than max_age)
   and a new track is born nearby shortly after with a similar kit,
   merge them back into one identity.
4. Persistent re-ID (``persistent_reid=True``, the video CLI default):
   dead identities are kept in a gallery for the *whole video*. A player
   who leaves the frame and re-enters anywhere -- other side of the
   pitch, minutes later, after a camera pan/cut -- reclaims the same id
   when their appearance matches one gallery identity clearly better
   than every other dormant identity. Position is deliberately ignored
   for this step: after a long absence, where they reappear says almost
   nothing about who they are.

Honest limit: teammates wear identical kits. If two dormant teammates
match a re-entering player almost equally well, the margin rule refuses
to guess and a new id is born instead of a confident wrong merge. No
colour histogram can guarantee identity for identical-kit players who
swap places off-camera; that needs a learned re-ID embedding (face /
body / gait / shirt number), which this repo does not claim.

Assignment is greedy by ascending cost with a gate -- O(n*m) and, at
22 players, indistinguishable from Hungarian in practice while staying
dependency-free and easy to explain.
"""
from __future__ import annotations
import math
from dataclasses import dataclass, field

from .config import TrackerConfig
from .geometry import Detection, iou

_HISTORY_CAP = 600  # boxes kept per track; a full match must not grow RAM


def histogram_distance(a: tuple[float, ...], b: tuple[float, ...]) -> float:
    """1 - histogram intersection, in [0, 1]. Unknown appearance = 0.5 (neutral)."""
    if not a or not b or len(a) != len(b):
        return 0.5
    return 1.0 - sum(min(x, y) for x, y in zip(a, b))


def _dedupe(detections: list[Detection]) -> list[Detection]:
    """Drop exact-duplicate boxes (same box, same kit), higher score wins.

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
    appearance: tuple[float, ...] = ()          # EMA prototype
    gallery: list = field(default_factory=list)  # diverse exemplars
    velocity: tuple[float, float] = (0.0, 0.0)
    age_since_seen: int = 0
    hits: int = 1
    born_frame: int = 0
    last_frame: int = 0
    height_ema: float = 0.0                     # typical box height (px)
    aspect_ema: float = 0.0                     # typical width / height
    reentries: int = 0                          # whole-video gallery reclaims
    history: list = field(default_factory=list)  # (frame, box), capped

    def predicted_centre(self) -> tuple[float, float]:
        x1, y1, x2, y2 = self.box
        cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
        step = self.age_since_seen + 1
        return (cx + self.velocity[0] * step, cy + self.velocity[1] * step)

    def gallery_distance(self, appearance: tuple[float, ...]) -> float:
        """Closest gallery/prototype match; 0.5 when appearance is unknown.

        Lighting, pose and which side of the player faces the camera all
        shift a single histogram, so identity is judged against the best
        of several remembered views, not only the most recent one.
        """
        if not appearance:
            return 0.5
        candidates = [a for a in self.gallery if len(a) == len(appearance)]
        if len(self.appearance) == len(appearance):
            candidates.append(self.appearance)
        if not candidates:
            return 0.5
        return min(histogram_distance(a, appearance) for a in candidates)


class Tracker:
    """Stateful tracker: feed one frame of detections per ``update`` call.

    Pass a :class:`~src.config.TrackerConfig`, or individual keyword
    overrides (validated the same way), e.g. ``Tracker(max_age=5)``.
    ``Tracker(persistent_reid=True)`` keeps every identity in the gallery
    for the whole video (see module docstring).
    """

    def __init__(self, config: TrackerConfig | None = None, **overrides):
        if config is not None and overrides:
            raise TypeError("pass either config= or keyword overrides, not both")
        cfg = config if config is not None else TrackerConfig.from_dict(overrides)
        self.config = cfg
        self.high_thresh, self.low_thresh = cfg.high_thresh, cfg.low_thresh
        self.max_age, self.gate_px = cfg.max_age, cfg.gate_px
        self.appearance_weight = cfg.appearance_weight
        self.stitch_window, self.stitch_gate_px = cfg.stitch_window, cfg.stitch_gate_px
        self.stitch_max_hist = cfg.stitch_max_hist
        self.persistent_reid = cfg.persistent_reid
        self.tracks: list[Track] = []
        self.dead: list[Track] = []   # ended tracks: stitch / gallery pool
        self.next_id = 1
        self.frame = 0
        self.stitches = 0             # short-occlusion resurrections
        self.reentries = 0            # whole-video gallery reclaims
        self.reentry_events: list[dict] = []

    # -- appearance memory --------------------------------------------------
    def _remember(self, track: Track, det: Detection) -> None:
        """Update prototype + gallery from a trustworthy (high-conf) sighting."""
        if not det.appearance:
            return
        if len(track.appearance) == len(det.appearance):
            alpha = 0.15
            proto = tuple((1 - alpha) * old + alpha * new
                          for old, new in zip(track.appearance, det.appearance))
            total = sum(proto) or 1.0
            track.appearance = tuple(v / total for v in proto)
        else:
            track.appearance = det.appearance
        # Keep diverse views (front/back, sun/shade), not 16 copies of one.
        if not track.gallery or track.gallery_distance(det.appearance) > 0.04:
            track.gallery.append(det.appearance)
            while len(track.gallery) > self.config.gallery_size:
                track.gallery.pop(0)

    def _note_size(self, track: Track, det: Detection) -> None:
        w = max(1.0, det.box[2] - det.box[0])
        h = max(1.0, det.box[3] - det.box[1])
        if track.height_ema <= 0:
            track.height_ema, track.aspect_ema = h, w / h
        else:
            track.height_ema = 0.9 * track.height_ema + 0.1 * h
            track.aspect_ema = 0.9 * track.aspect_ema + 0.1 * (w / h)

    # -- cost ---------------------------------------------------------------
    def _cost(self, track: Track, det: Detection) -> float | None:
        px, py = track.predicted_centre()
        cx, cy = det.centre
        dist = math.hypot(px - cx, py - cy)
        if dist > self.gate_px:
            return None
        overlap_bonus = 30.0 * iou(track.box, det.box)
        return dist + self.appearance_weight * track.gallery_distance(
            det.appearance) - overlap_bonus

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

    # -- main step ------------------------------------------------------------
    def update(self, detections: list[Detection]) -> list[Track]:
        self.frame += 1
        detections = _dedupe(list(detections))
        high = [d for d in detections if d.score >= self.high_thresh]
        low = [d for d in detections if self.low_thresh <= d.score < self.high_thresh]

        matches, used_t, used_d = self._associate(self.tracks, high)
        matched_tracks = set()
        for ti, di in matches:
            self._apply(self.tracks[ti], high[di]); matched_tracks.add(ti)

        remaining = [t for i, t in enumerate(self.tracks) if i not in matched_tracks]
        matches2, _, _ = self._associate(remaining, low)
        rescued = set()
        for ti, di in matches2:
            self._apply(remaining[ti], low[di]); rescued.add(id(remaining[ti]))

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

        unmatched = [det for di, det in enumerate(high) if di not in used_d]
        if self.persistent_reid and unmatched:
            unmatched = self._reenter(unmatched)
        for det in unmatched:
            self.tracks.append(self._birth(det))

        if not self.persistent_reid:
            self.dead = [t for t in self.dead
                         if self.frame - t.last_frame <= self.stitch_window]
        return [t for t in self.tracks if t.age_since_seen == 0]

    def _apply(self, track: Track, det: Detection) -> None:
        old_cx, old_cy = (track.box[0] + track.box[2]) / 2, (track.box[1] + track.box[3]) / 2
        cx, cy = det.centre
        gap = track.age_since_seen + 1
        vx, vy = (cx - old_cx) / gap, (cy - old_cy) / gap
        # After a long absence the "velocity" across the gap is meaningless
        # (they may re-enter anywhere); restart motion from the new sighting.
        if gap > self.max_age + 1:
            track.velocity = (0.0, 0.0)
        else:
            track.velocity = (0.6 * track.velocity[0] + 0.4 * vx,
                              0.6 * track.velocity[1] + 0.4 * vy)
        track.box = det.box
        if det.score >= self.high_thresh:
            self._remember(track, det)
            self._note_size(track, det)
        track.age_since_seen = 0
        track.hits += 1
        track.last_frame = self.frame
        track.history.append((self.frame, det.box))
        if len(track.history) > _HISTORY_CAP:
            del track.history[:len(track.history) - _HISTORY_CAP]

    # -- whole-video re-entry -------------------------------------------------
    def _reentry_candidates(self, det: Detection):
        """Dormant identities this detection could plausibly reclaim.

        Candidates are dead tracks (gone longer than max_age) plus live
        tracks currently unseen (left the frame / camera cut, still in
        their grace period but too far away for motion association).
        Returns [(gallery_distance, track)] sorted best-first.
        """
        if not det.appearance:
            return []
        det_h = max(1.0, det.box[3] - det.box[1])
        det_aspect = max(1.0, det.box[2] - det.box[0]) / det_h
        dormant = list(self.dead) + [t for t in self.tracks
                                     if t.age_since_seen > 0]
        scored = []
        for t in dormant:
            if t.hits < self.config.reid_min_hits:
                continue
            dist = t.gallery_distance(det.appearance)
            if dist > self.config.reid_max_distance:
                continue
            # Size is a weak sanity check only: perspective/zoom can easily
            # halve or double a player's pixel height across a broadcast.
            if t.height_ema > 0 and not 0.4 <= det_h / t.height_ema <= 2.5:
                continue
            if t.aspect_ema > 0 and not 0.45 <= det_aspect / t.aspect_ema <= 2.2:
                continue
            scored.append((dist, t))
        scored.sort(key=lambda pair: pair[0])
        return scored

    def _reenter(self, unmatched: list[Detection]) -> list[Detection]:
        """Give unmatched detections back their old id when unambiguous.

        A detection reclaims an identity only if its best gallery match
        beats the second-best dormant identity by ``reid_margin``. Two
        same-kit teammates in the gallery therefore block a guess: the
        detection starts a new id rather than merging into the wrong
        player. Each identity/detection is used at most once per frame,
        and a detection that loses its best identity to another detection
        does not fall back to its second choice.
        Returns the detections that still need a (possibly stitched) birth.
        """
        proposals = []  # (distance, det_index, track, margin)
        for di, det in enumerate(unmatched):
            scored = self._reentry_candidates(det)
            if not scored:
                continue
            best_dist, best_track = scored[0]
            second = scored[1][0] if len(scored) > 1 else 1.0
            margin = second - best_dist
            if margin >= self.config.reid_margin:
                proposals.append((best_dist, di, best_track, margin))
        proposals.sort(key=lambda p: p[0])
        claimed_tracks, claimed_dets = set(), set()
        for dist, di, track, margin in proposals:
            if di in claimed_dets or id(track) in claimed_tracks:
                continue
            claimed_dets.add(di); claimed_tracks.add(id(track))
            gap = self.frame - track.last_frame
            if track in self.dead:
                self.dead.remove(track)
                self.tracks.append(track)
            track.reentries += 1
            self.reentries += 1
            self.reentry_events.append({
                "id": track.track_id, "frame": self.frame,
                "gap_frames": gap,
                "appearance_distance": round(dist, 4),
                "margin": round(margin, 4),
            })
            track.age_since_seen = max(track.age_since_seen, gap - 1)
            self._apply(track, unmatched[di])
        return [det for di, det in enumerate(unmatched)
                if di not in claimed_dets]

    def _birth(self, det: Detection) -> Track:
        """New track, or a stitched resurrection of a recently dead one."""
        cx, cy = det.centre
        best, best_cost = None, None
        for t in self.dead:
            gap = self.frame - t.last_frame
            if gap > self.stitch_window:
                continue  # long absences go through gallery re-ID, not this
            px, py = t.predicted_centre()
            px += t.velocity[0] * gap
            py += t.velocity[1] * gap
            dist = math.hypot(px - cx, py - cy)
            hist = t.gallery_distance(det.appearance)
            if dist <= self.stitch_gate_px and hist <= self.stitch_max_hist:
                cost = dist + self.appearance_weight * hist
                if best_cost is None or cost < best_cost:
                    best, best_cost = t, cost
        if best is not None:
            self.dead.remove(best)
            self.stitches += 1
            best.age_since_seen = max(best.age_since_seen,
                                      self.frame - best.last_frame - 1)
            self._apply(best, det)
            return best
        track = Track(track_id=self.next_id, box=det.box,
                      appearance=det.appearance,
                      gallery=[det.appearance] if det.appearance else [],
                      born_frame=self.frame, last_frame=self.frame,
                      history=[(self.frame, det.box)])
        self._note_size(track, det)
        self.next_id += 1
        return track
