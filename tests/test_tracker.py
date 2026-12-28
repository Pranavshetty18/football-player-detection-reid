import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.geometry import Detection, iou, nms
from src.tracker import Tracker, histogram_distance
from src.simulator import simulate
from src.metrics import evaluate
from scripts.evaluate import run

RED = (0.8, 0.1, 0.05, 0.05)
BLUE = (0.05, 0.1, 0.8, 0.05)


def det(x, y, score=0.9, hist=RED):
    return Detection(box=(x - 17, y - 39, x + 17, y + 39), score=score, appearance=hist)


def test_iou_and_nms():
    assert iou((0, 0, 10, 10), (0, 0, 10, 10)) == 1.0
    assert iou((0, 0, 10, 10), (20, 20, 30, 30)) == 0.0
    kept = nms([det(100, 100, 0.9), det(102, 101, 0.8), det(400, 400, 0.7)])
    assert len(kept) == 2 and kept[0].score == 0.9


def test_histogram_distance():
    assert histogram_distance(RED, RED) < 0.01
    assert histogram_distance(RED, BLUE) > 0.7
    assert histogram_distance((), RED) == 0.5  # unknown = neutral


def test_crossing_players_keep_identities():
    """Two opponents cross: motion alone is ambiguous, kit colour decides."""
    tracker = Tracker()
    ids = {}
    for f in range(60):
        live = tracker.update([det(200 + 5 * f, 300, hist=RED),
                               det(500 - 5 * f, 300, hist=BLUE)])
        for t in live:
            cx = (t.box[0] + t.box[2]) / 2
            if f == 0:
                ids["red" if cx < 350 else "blue"] = t.track_id
            if f == 59:
                # Red started left, must end right with the same id.
                assert (cx > 350) == (t.track_id == ids["red"])


def test_low_confidence_rescues_but_never_spawns():
    tracker = Tracker()
    tracker.update([det(300, 300, 0.9)])
    live = tracker.update([det(305, 300, 0.25)])   # occluded, low conf
    assert len(live) == 1 and live[0].track_id == 1
    live = tracker.update([det(800, 300, 0.25)])   # low conf far away
    assert all(t.track_id == 1 for t in live)       # no new identity spawned


def test_stitching_after_long_occlusion():
    tracker = Tracker(max_age=5)
    for f in range(10):
        tracker.update([det(200 + 4 * f, 300)])
    for _ in range(12):                              # hidden: track dies
        tracker.update([])
    live = tracker.update([det(200 + 4 * 22, 300)])  # reappears on path
    assert live[0].track_id == 1 and tracker.stitches == 1


def test_stitching_rejects_different_kit():
    tracker = Tracker(max_age=5)
    for f in range(10):
        tracker.update([det(200 + 4 * f, 300, hist=RED)])
    for _ in range(12):
        tracker.update([])
    live = tracker.update([det(200 + 4 * 22, 300, hist=BLUE)])
    assert live[0].track_id != 1  # different kit = different player


def test_full_tracker_beats_motion_only_on_simulator():
    dets, gt = simulate(seed=7)
    full = run(dets, gt)
    motion_only = run(dets, gt, appearance_weight=0.0)
    assert full["coverage"] > 0.85
    assert full["id_switches"] <= motion_only["id_switches"]
    assert full["fragmentation_per_player"] < 2.0


def test_metrics_perfect_tracking():
    gt = [{0: (0, 0, 34, 78)}, {0: (5, 0, 39, 78)}]
    pred = [[(1, (0, 0, 34, 78))], [(1, (5, 0, 39, 78))]]
    r = evaluate(pred, gt)
    assert r["id_switches"] == 0 and r["coverage"] == 1.0
