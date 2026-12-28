"""Edge cases: the inputs a real detector eventually produces."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import TrackerConfig
from src.geometry import Detection, iou, nms
from src.metrics import evaluate
from src.simulator import simulate
from src.tracker import Tracker

RED = (0.8, 0.1, 0.05, 0.05)
BLUE = (0.05, 0.1, 0.8, 0.05)


def det(x, y, score=0.9, hist=RED):
    return Detection(box=(x - 17, y - 39, x + 17, y + 39),
                     score=score, appearance=hist)


# -- empty / degenerate input ------------------------------------------------

def test_empty_detections_from_the_start():
    tracker = Tracker()
    for _ in range(50):
        assert tracker.update([]) == []
    assert tracker.next_id == 1  # nothing was ever spawned


def test_tracks_die_after_long_empty_stretch():
    tracker = Tracker(max_age=5)
    tracker.update([det(300, 300)])
    for _ in range(30):
        live = tracker.update([])
    assert live == [] and tracker.tracks == []
    # Reappearance far from the extrapolated path is a new identity.
    live = tracker.update([det(900, 300)])
    assert live[0].track_id == 2


def test_degenerate_boxes_do_not_crash_geometry():
    assert iou((0, 0, 0, 0), (0, 0, 10, 10)) == 0.0
    assert iou((5, 5, 5, 5), (5, 5, 5, 5)) == 0.0  # zero area, no div-by-0
    assert nms([]) == []


def test_metrics_on_empty_input():
    r = evaluate([[], []], [{}, {}])
    assert r == {"id_switches": 0, "fragmentation_per_player": 0.0,
                 "coverage": 0.0, "players_seen": 0}


# -- duplicate detections -----------------------------------------------------

def test_exact_duplicate_detections_spawn_one_track():
    tracker = Tracker()
    live = tracker.update([det(300, 300, 0.9), det(300, 300, 0.85),
                           det(300, 300, 0.95)])
    assert len(live) == 1 and tracker.next_id == 2


def test_overlapping_but_distinct_players_both_survive():
    # Two players almost on top of each other (IoU ~0.85) are NOT exact
    # duplicates: suppressing one would erase a real player.
    tracker = Tracker()
    live = tracker.update([det(300, 300, hist=RED), det(303, 300, hist=BLUE)])
    assert len(live) == 2


# -- occlusion / stitching boundaries ----------------------------------------

def _run_then_hide(tracker, hide_frames, reappear_x):
    for f in range(10):
        tracker.update([det(200 + 4 * f, 300)])
    for _ in range(hide_frames):
        tracker.update([])
    return tracker.update([det(reappear_x, 300)])


def test_stitching_at_window_edge_and_beyond_it():
    # max_age=5: track dies after 6 unseen frames; stitch_window=45 keeps
    # it revivable for 45 frames after it was last seen.
    inside = Tracker(max_age=5, stitch_window=45)
    live = _run_then_hide(inside, hide_frames=30, reappear_x=200 + 4 * 40)
    assert live[0].track_id == 1 and inside.stitches == 1

    expired = Tracker(max_age=5, stitch_window=20)
    live = _run_then_hide(expired, hide_frames=30, reappear_x=200 + 4 * 40)
    assert live[0].track_id != 1 and expired.stitches == 0


def test_stitching_rejects_reappearance_far_from_path():
    tracker = Tracker(max_age=5)
    live = _run_then_hide(tracker, hide_frames=12, reappear_x=900)
    assert live[0].track_id != 1 and tracker.stitches == 0


# -- identical kits -----------------------------------------------------------

def test_identical_kit_crossing_keeps_two_tracks():
    """Teammates in the same kit: appearance is useless, motion must carry
    it. We assert the weaker honest claim -- two tracks survive the whole
    crossing with no fragmentation into extra identities -- not that the
    ids can never swap (they can; see docs/failure-modes.md)."""
    tracker = Tracker()
    seen_ids = set()
    for f in range(60):
        live = tracker.update([det(200 + 5 * f, 300, hist=RED),
                               det(500 - 5 * f, 300, hist=RED)])
        # At the exact crossing frame both boxes coincide and are
        # indistinguishable from a duplicate detection, so one live
        # track that frame is acceptable; the identity must recover.
        assert len(live) >= 1
        seen_ids.update(t.track_id for t in live)
    assert seen_ids == {1, 2} and len(live) == 2


def test_unknown_appearance_still_tracks_by_motion():
    tracker = Tracker()
    for f in range(20):
        live = tracker.update([det(200 + 4 * f, 300, hist=())])
    assert len(live) == 1 and live[0].track_id == 1


# -- simulator determinism ----------------------------------------------------

def test_simulator_is_deterministic_per_seed():
    dets_a, gt_a = simulate(seed=7, frames=50)
    dets_b, gt_b = simulate(seed=7, frames=50)
    assert dets_a == dets_b and gt_a == gt_b
    dets_c, _ = simulate(seed=8, frames=50)
    assert dets_a != dets_c


def test_simulator_rejects_bad_parameters():
    with pytest.raises(ValueError):
        simulate(n_players=0)
    with pytest.raises(ValueError):
        simulate(miss_rate=1.5)


# -- config validation --------------------------------------------------------

@pytest.mark.parametrize("kwargs", [
    {"low_thresh": 0.6, "high_thresh": 0.5},   # low above high
    {"high_thresh": 1.5},
    {"low_thresh": -0.1},
    {"max_age": -1},
    {"gate_px": 0},
    {"appearance_weight": -1},
    {"stitch_window": -1},
    {"stitch_gate_px": 0},
    {"stitch_max_hist": 1.5},
])
def test_config_rejects_invalid_values(kwargs):
    with pytest.raises(ValueError):
        TrackerConfig(**kwargs)
    with pytest.raises(ValueError):
        Tracker(**kwargs)  # kwargs path validates identically


def test_config_rejects_unknown_keys_and_mixed_construction():
    with pytest.raises(ValueError, match="unknown config keys"):
        TrackerConfig.from_dict({"max_ag": 5})  # typo must not pass silently
    with pytest.raises(TypeError):
        Tracker(config=TrackerConfig(), max_age=5)


def test_config_round_trip_and_example_file():
    cfg = TrackerConfig.from_dict(TrackerConfig(max_age=9).to_dict())
    assert cfg.max_age == 9
    example = Path(__file__).resolve().parents[1] / "examples" / "tracker_config.json"
    assert TrackerConfig.from_json_file(example) == TrackerConfig()
