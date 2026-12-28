"""Whole-video persistent re-ID: leave the frame, come back, same #id.

Synthetic detections with known appearance -- the honest way to test
identity logic without pretending a downloaded clip is a benchmark.
"""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts import run_video
from src.config import TrackerConfig
from src.geometry import Detection
from src.tracker import Tracker, histogram_distance

# 48-dim-ish descriptors are the detector's job; the tracker only needs
# normalised histograms. Distinct kits + a same-kit teammate pair whose
# descriptors differ only slightly (shorts/hair), like real teammates.
RED = (0.80, 0.10, 0.05, 0.05)
BLUE = (0.05, 0.10, 0.80, 0.05)
RED_TEAMMATE = (0.78, 0.12, 0.05, 0.05)   # near-identical to RED
RED_DISTINCT = (0.62, 0.28, 0.05, 0.05)   # same shirt, different shorts/hair


def det(x, y, hist=RED, score=0.9, h=78):
    return Detection(box=(x - 17, y - h / 2, x + 17, y + h / 2),
                     score=score, appearance=hist)


def persistent(**kw):
    return Tracker(persistent_reid=True, max_age=15, **kw)


def test_reentry_after_minutes_far_away_keeps_same_id():
    tracker = persistent()
    for f in range(30):
        tracker.update([det(100 + 3 * f, 300, RED),
                        det(700, 200, BLUE)])
    # RED leaves the frame for 1500 frames (a minute at 25fps); BLUE stays.
    for _ in range(1500):
        tracker.update([det(700, 200, BLUE)])
    # RED re-enters on the opposite side of the frame.
    live = tracker.update([det(950, 500, RED), det(700, 200, BLUE)])
    ids = {t.track_id for t in live}
    assert ids == {1, 2}                      # no new identity invented
    assert tracker.next_id == 3
    assert tracker.reentries == 1
    event = tracker.reentry_events[0]
    assert event["id"] == 1 and event["gap_frames"] > 1500


def test_reentry_repeatedly_keeps_same_id_all_video():
    tracker = persistent()
    for _ in range(20):
        tracker.update([det(200, 300, RED)])
    for cycle in range(5):
        for _ in range(400):
            tracker.update([])
        live = tracker.update([det(100 + 150 * cycle, 100 + 60 * cycle, RED)])
        assert live[0].track_id == 1
        for _ in range(10):
            tracker.update([det(100 + 150 * cycle, 100 + 60 * cycle, RED)])
    assert tracker.reentries == 5 and tracker.next_id == 2


def test_ambiguous_same_kit_teammates_do_not_wrong_merge():
    tracker = persistent()
    for _ in range(20):
        tracker.update([det(200, 300, RED), det(500, 300, RED_TEAMMATE)])
    for _ in range(300):                      # both leave the frame
        tracker.update([])
    # One of them returns; colour cannot tell which. Refuse to guess.
    live = tracker.update([det(800, 300, RED)])
    assert live[0].track_id == 3 and tracker.reentries == 0


def test_distinct_teammate_reclaims_correct_id():
    tracker = persistent()
    for _ in range(20):
        tracker.update([det(200, 300, RED), det(500, 300, RED_DISTINCT)])
    for _ in range(300):
        tracker.update([])
    live = tracker.update([det(850, 450, RED_DISTINCT)])
    assert live[0].track_id == 2 and tracker.reentries == 1


def test_different_kit_never_reclaims_id():
    tracker = persistent()
    for _ in range(20):
        tracker.update([det(200, 300, RED)])
    for _ in range(300):
        tracker.update([])
    live = tracker.update([det(200, 300, BLUE)])
    assert live[0].track_id == 2 and tracker.reentries == 0


def test_unknown_appearance_cannot_reclaim_id():
    tracker = persistent()
    for _ in range(20):
        tracker.update([det(200, 300, RED)])
    for _ in range(300):
        tracker.update([])
    live = tracker.update([det(900, 300, hist=())])
    assert live[0].track_id == 2 and tracker.reentries == 0


def test_short_absence_far_reentry_via_gallery():
    # Camera cut / fast pan: gone 5 frames, back far away, still in the
    # max_age grace period but outside the motion gate.
    tracker = persistent()
    for _ in range(20):
        tracker.update([det(150, 300, RED)])
    for _ in range(5):
        tracker.update([])
    live = tracker.update([det(900, 300, RED)])
    assert live[0].track_id == 1 and tracker.reentries == 1


def test_without_persistent_reid_identity_expires():
    tracker = Tracker(max_age=15)             # old behaviour, opt-out
    for _ in range(20):
        tracker.update([det(200, 300, RED)])
    for _ in range(300):
        tracker.update([])
    live = tracker.update([det(900, 300, RED)])
    assert live[0].track_id == 2 and tracker.reentries == 0


def test_gallery_keeps_diverse_views_and_is_capped():
    tracker = persistent(gallery_size=4)
    views = [(0.9, 0.05, 0.05, 0.0), (0.7, 0.2, 0.05, 0.05),
             (0.5, 0.4, 0.05, 0.05), (0.3, 0.6, 0.05, 0.05),
             (0.1, 0.8, 0.05, 0.05), (0.05, 0.9, 0.05, 0.0)]
    for i, view in enumerate(views * 3):
        tracker.update([det(200 + i, 300, view)])
    track = tracker.tracks[0]
    assert len(track.gallery) <= 4
    # An old view still matches through the gallery, not just the latest.
    assert track.gallery_distance(views[-1]) < 0.1


def test_two_players_reenter_same_frame_both_reclaim():
    tracker = persistent()
    for _ in range(20):
        tracker.update([det(200, 300, RED), det(600, 300, BLUE)])
    for _ in range(500):
        tracker.update([])
    live = tracker.update([det(900, 500, BLUE), det(100, 100, RED)])
    assert {t.track_id for t in live} == {1, 2}
    assert tracker.reentries == 2


def test_config_validation_for_reid_fields():
    for kwargs in ({"gallery_size": 0}, {"reid_max_distance": 1.5},
                   {"reid_margin": -0.1}, {"reid_min_hits": 0}):
        with pytest.raises(ValueError):
            TrackerConfig(**kwargs)


def test_cli_persistent_reid_on_by_default_and_input_forms():
    args = run_video.parse_args(["/Users/me/Movies/match.mp4"])
    assert args.input.endswith("match.mp4")
    assert args.no_persistent_reid is False
    args = run_video.parse_args(["--input", "~/match.mov",
                                 "--no-persistent-reid",
                                 "--reid-max-distance", "0.2"])
    assert args.input == "~/match.mov" and args.no_persistent_reid
    assert run_video.default_summary_path("out/tracked.mp4") == \
        "out/tracked-summary.json"
    with pytest.raises(SystemExit):
        run_video.parse_args([])              # no video given
    with pytest.raises(SystemExit):
        run_video.parse_args(["a.mp4", "--reid-margin", "2"])


def test_appearance_descriptor_separates_parts():
    cv2 = pytest.importorskip("cv2")
    np = pytest.importorskip("numpy")
    from src.detector import appearance_descriptor

    def player(torso, shorts, hair=(20, 20, 20)):
        frame = np.full((240, 120, 3), (60, 120, 60), dtype=np.uint8)
        frame[20:52, 40:80] = hair            # head
        frame[52:130, 40:80] = torso          # shirt
        frame[130:180, 40:80] = shorts        # shorts
        frame[180:220, 40:80] = (240, 240, 240)
        return appearance_descriptor(frame, (40, 20, 80, 220))

    red_white = player((0, 0, 220), (240, 240, 240))
    red_black = player((0, 0, 220), (15, 15, 15))
    blue_white = player((220, 60, 0), (240, 240, 240))
    assert len(red_white) == 48
    assert sum(red_white) == pytest.approx(1.0)
    # Same shirt, different shorts: closer than a different shirt, but
    # clearly not identical -- that gap is the teammate signal.
    assert 0.05 < histogram_distance(red_white, red_black) < \
        histogram_distance(red_white, blue_white)
    assert appearance_descriptor(
        np.zeros((10, 10, 3), dtype=np.uint8), (0, 0, 2, 5)) == ()
