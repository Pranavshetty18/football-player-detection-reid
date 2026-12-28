"""Tracking metrics from scratch: ID switches, fragmentation, coverage.

A predicted track is matched to a ground-truth player per frame by IoU.
- ID switch: a player's matched track id changes vs the previous frame
  they were matched (the classic MOT failure at crossings).
- Fragmentation: how many distinct track ids ever covered one player
  (1.0 = perfect; stitching exists to keep this near 1).
- Coverage: fraction of ground-truth player-frames matched at all.
"""
from __future__ import annotations
from .geometry import iou


Box = tuple[float, float, float, float]


def evaluate(predicted_per_frame: list[list[tuple[int, Box]]],
             gt_per_frame: list[dict[int, Box]],
             iou_threshold: float = 0.4) -> dict:
    """predicted_per_frame[f] = list of (track_id, box)."""
    last_track: dict[int, int] = {}
    tracks_per_player: dict[int, set] = {}
    switches = matched = total = 0
    for pred, gt in zip(predicted_per_frame, gt_per_frame):
        pairs = []
        for pid, gbox in gt.items():
            for tid, pbox in pred:
                score = iou(gbox, pbox)
                if score >= iou_threshold:
                    pairs.append((score, pid, tid))
        pairs.sort(reverse=True)
        used_p, used_t = set(), set()
        for _, pid, tid in pairs:
            if pid in used_p or tid in used_t:
                continue
            used_p.add(pid); used_t.add(tid)
            matched += 1
            tracks_per_player.setdefault(pid, set()).add(tid)
            if pid in last_track and last_track[pid] != tid:
                switches += 1
            last_track[pid] = tid
        total += len(gt)
    frag = (sum(len(s) for s in tracks_per_player.values())
            / max(1, len(tracks_per_player)))
    return {
        "id_switches": switches,
        "fragmentation_per_player": round(frag, 3),
        "coverage": round(matched / total, 4) if total else 0.0,
        "players_seen": len(tracks_per_player),
    }
