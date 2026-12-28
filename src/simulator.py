"""Synthetic pitch simulator: the honest way to evaluate a tracker
without pretending a downloaded clip is a benchmark.

Generates players (two kits) moving on a 1050x680 pitch with crossings,
occlusions (a player hidden behind another for N frames), detector noise
(box jitter), missed detections and low-confidence detections during
occlusion -- i.e. the exact failure modes the tracker is built for.
Ground truth identities are known, so ID switches and fragmentation are
measured, not guessed. All numbers from this are SYNTHETIC regression
numbers, never match footage performance.
"""
from __future__ import annotations
import random
from dataclasses import dataclass

from .geometry import Detection

# Jersey histograms: home kit mostly red (bin 0), away mostly blue (bin 2),
# goalkeepers distinct. Teammates share a kit -- appearance alone cannot
# separate them, which is deliberate.
KITS = {
    "home": (0.75, 0.10, 0.05, 0.10),
    "away": (0.05, 0.10, 0.75, 0.10),
    "gk_home": (0.05, 0.80, 0.05, 0.10),
    "gk_away": (0.10, 0.10, 0.10, 0.70),
}
W, H = 1050, 680
BOX_W, BOX_H = 34, 78


@dataclass
class Player:
    pid: int
    kit: str
    x: float
    y: float
    vx: float
    vy: float


def simulate(n_players: int = 14, frames: int = 300, seed: int = 7,
             miss_rate: float = 0.04, jitter_px: float = 3.0,
             occlusion_pairs: int = 6
             ) -> tuple[list[list[Detection]], list[dict[int, tuple]]]:
    """Return (detections_per_frame, ground_truth_per_frame).

    ground_truth_per_frame[f] = {player_id: box}
    Occlusion: chosen pairs are forced onto crossing paths; while their
    boxes overlap heavily the rear player is either dropped or emitted
    at low confidence (0.2-0.4), like a real detector under occlusion.
    """
    if n_players < 1 or frames < 1:
        raise ValueError("n_players and frames must be >= 1")
    if not 0.0 <= miss_rate <= 1.0:
        raise ValueError(f"miss_rate must be in [0, 1], got {miss_rate}")
    rng = random.Random(seed)  # local RNG: same seed -> identical episode
    players = []
    for i in range(n_players):
        kit = "home" if i % 2 == 0 else "away"
        if i == 0:
            kit = "gk_home"
        elif i == 1:
            kit = "gk_away"
        players.append(Player(
            pid=i, kit=kit,
            x=rng.uniform(60, W - 60), y=rng.uniform(60, H - 60),
            vx=rng.uniform(-3.2, 3.2), vy=rng.uniform(-2.2, 2.2)))
    # Force crossings: aim pairs at each other's positions.
    for k in range(min(occlusion_pairs, n_players // 2)):
        a, b = players[2 * k], players[2 * k + 1]
        mx, my = (a.x + b.x) / 2, (a.y + b.y) / 2
        for p in (a, b):
            dx, dy = mx - p.x, my - p.y
            norm = max(1.0, (dx * dx + dy * dy) ** 0.5)
            speed = rng.uniform(2.6, 3.6)
            p.vx, p.vy = dx / norm * speed, dy / norm * speed

    dets_per_frame, gt_per_frame = [], []
    for _ in range(frames):
        gt, dets = {}, []
        boxes = {}
        for p in players:
            p.x += p.vx; p.y += p.vy
            if p.x < 40 or p.x > W - 40:
                p.vx *= -1; p.x = min(max(p.x, 40), W - 40)
            if p.y < 50 or p.y > H - 50:
                p.vy *= -1; p.y = min(max(p.y, 50), H - 50)
            box = (p.x - BOX_W / 2, p.y - BOX_H / 2,
                   p.x + BOX_W / 2, p.y + BOX_H / 2)
            boxes[p.pid] = box
            gt[p.pid] = box
        for p in players:
            # Occluded if another player's centre is very close and in front
            # (larger y = nearer camera in a broadcast view).
            occluded = any(
                q.pid != p.pid and abs(q.x - p.x) < 26 and 0 < q.y - p.y < 46
                for q in players)
            if occluded and rng.random() < 0.55:
                continue  # fully hidden this frame
            if rng.random() < miss_rate:
                continue  # plain detector miss
            jx, jy = rng.gauss(0, jitter_px), rng.gauss(0, jitter_px)
            x1, y1, x2, y2 = boxes[p.pid]
            score = rng.uniform(0.18, 0.42) if occluded else rng.uniform(0.72, 0.98)
            # Noisy jersey histogram: teammates stay similar, kits stay apart.
            hist = tuple(max(0.0, v + rng.gauss(0, 0.03)) for v in KITS[p.kit])
            total = sum(hist) or 1.0
            hist = tuple(v / total for v in hist)
            dets.append(Detection(box=(x1 + jx, y1 + jy, x2 + jx, y2 + jy),
                                  score=score, appearance=hist))
        rng.shuffle(dets)
        dets_per_frame.append(dets)
        gt_per_frame.append(gt)
    return dets_per_frame, gt_per_frame
