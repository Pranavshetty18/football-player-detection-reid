"""Video-demo tests: annotation, summary, CLI and pipeline logic.

No OpenCV/NumPy/YOLO needed -- the pipeline is driven with a recording
fake cv2 module and a fake detector. The two tests that exercise real
OpenCV (blob detector + sample-clip rendering) skip when it is absent
and run in the requirements-video environment.
"""
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts import make_sample_video, run_video
from src.annotation import (PALETTE_BGR, RunSummary, TrailBuffer,
                            clamp_box, color_for_id, draw_tracks,
                            label_rect, text_color_for)
from src.geometry import Detection


def track(track_id, box=(100.0, 100.0, 140.0, 180.0)):
    return SimpleNamespace(track_id=track_id, box=box)


# -- colours / labels -------------------------------------------------------

def test_colors_deterministic_distinct_and_cycle():
    assert color_for_id(1) == color_for_id(1)
    first = [color_for_id(i) for i in range(1, len(PALETTE_BGR) + 1)]
    assert len(set(first)) == len(PALETTE_BGR)
    assert color_for_id(len(PALETTE_BGR) + 1) == color_for_id(1)
    assert all(0 <= c <= 255 for colour in first for c in colour)
    with pytest.raises(ValueError):
        color_for_id(0)


def test_text_color_contrasts_with_label_background():
    assert text_color_for((255, 255, 255)) == (0, 0, 0)
    assert text_color_for((0, 0, 0)) == (255, 255, 255)


def test_label_sits_above_box_when_there_is_room():
    x1, y1, x2, y2 = label_rect((100, 100, 140, 180), 640, 480, 30, 18)
    assert (x1, y2) == (100, 100)  # bottom edge touches box top
    assert x2 - x1 == 38 and y2 - y1 == 26  # text + padding


def test_label_flips_inside_at_top_edge_instead_of_clipping():
    # Player at the very top: the old demo drew "#id" at y1-6, off-frame.
    x1, y1, x2, y2 = label_rect((100, 0, 140, 80), 640, 480, 30, 18)
    assert y1 == 0 and y2 == 26


def test_label_slides_left_at_right_edge_and_stays_in_frame():
    x1, y1, x2, y2 = label_rect((620, 100, 660, 180), 640, 480, 30, 18)
    assert x2 == 640 and x1 == 640 - 38
    assert 0 <= y1 < y2 <= 480


def test_clamp_box_clips_to_frame():
    assert clamp_box((-10, -5, 700, 500), 640, 480) == (0, 0, 639, 479)
    assert clamp_box((10.4, 20.6, 30, 40), 640, 480) == (10, 21, 30, 40)


# -- trails -----------------------------------------------------------------

def test_trail_buffer_caps_points_and_tracks_centres():
    trails = TrailBuffer(max_points=3)
    for frame in range(1, 6):
        trails.update(frame, [track(1, (frame * 10, 0, frame * 10 + 20, 40))])
    points = trails.points_for(1)
    assert len(points) == 3
    assert points[-1] == (60, 20)  # centre of the last box
    assert trails.points_for(99) == []


def test_trail_buffer_disabled_and_forgets_stale_ids():
    off = TrailBuffer(max_points=0)
    off.update(1, [track(1)])
    assert off.points_for(1) == []

    trails = TrailBuffer(max_points=5, forget_after=10)
    trails.update(1, [track(1), track(2)])
    trails.update(20, [track(2)])  # id 1 unseen for 19 frames > 10
    assert trails.points_for(1) == []
    assert trails.points_for(2) != []
    with pytest.raises(ValueError):
        TrailBuffer(max_points=-1)


# -- summary ----------------------------------------------------------------

def test_run_summary_counts_and_json_round_trip(tmp_path):
    summary = RunSummary()
    summary.observe(1, [track(1), track(2)], n_detections=2)
    summary.observe(2, [track(1)], n_detections=1)
    summary.observe(3, [track(1), track(2)], n_detections=3)
    out = tmp_path / "nested" / "summary.json"
    data = summary.write_json(out, stitches=1)
    assert json.loads(out.read_text()) == data
    assert data["frames_processed"] == 3
    assert data["detections_total"] == 6
    assert data["identities"] == 2
    assert data["stitches"] == 1
    by_id = {t["id"]: t for t in data["tracks"]}
    assert by_id[1] == {"id": 1, "first_frame": 1, "last_frame": 3,
                        "frames_seen": 3, "segments": 1, "reentries": 0}
    assert by_id[2]["segments"] == 2  # absent frame 2, back frame 3
    assert by_id[2]["frames_seen"] == 2
    assert data["avg_tracks_per_frame"] == round(5 / 3, 3)


# -- drawing with a fake cv2 -------------------------------------------------

class FakeFrame:
    shape = (480, 640, 3)


class FakeCv2:
    FONT_HERSHEY_SIMPLEX = 0
    CAP_PROP_FPS = 5
    CAP_PROP_FRAME_WIDTH = 3
    CAP_PROP_FRAME_HEIGHT = 4

    def __init__(self, frames=(), opened=True, writer_opened=True):
        self.frames = list(frames)
        self.opened = opened
        self.writer_opened = writer_opened
        self.calls = []
        self.written = []
        self.writer_args = None

    # drawing
    def rectangle(self, frame, p1, p2, colour, thickness):
        self.calls.append(("rectangle", p1, p2, colour, thickness))

    def putText(self, frame, text, org, font, scale, colour, thickness):
        self.calls.append(("putText", text, org, colour))

    def line(self, frame, p1, p2, colour, thickness):
        self.calls.append(("line", p1, p2, colour, thickness))

    def getTextSize(self, text, font, scale, thickness):
        return (10 * len(text), 18), 4

    # capture / writer
    def VideoCapture(self, path):
        outer = self

        class Cap:
            def isOpened(self):
                return outer.opened

            def get(self, prop):
                return {outer.CAP_PROP_FPS: 25.0,
                        outer.CAP_PROP_FRAME_WIDTH: 640,
                        outer.CAP_PROP_FRAME_HEIGHT: 480}[prop]

            def read(self):
                if outer.frames:
                    return True, outer.frames.pop(0)
                return False, None

            def release(self):
                outer.calls.append(("cap_release",))

        return Cap()

    @staticmethod
    def VideoWriter_fourcc(*chars):
        return 1234

    def VideoWriter(self, path, fourcc, fps, size):
        outer = self
        self.writer_args = (path, fourcc, fps, size)

        class Writer:
            def isOpened(self):
                return outer.writer_opened

            def write(self, frame):
                outer.written.append(frame)

            def release(self):
                outer.calls.append(("writer_release",))

        return Writer()


def test_draw_tracks_per_id_colour_filled_label_and_trail():
    cv2 = FakeCv2()
    trails = TrailBuffer(max_points=10)
    tracks = [track(1), track(2, (300.0, 100.0, 340.0, 180.0))]
    trails.update(1, tracks)
    trails.update(2, [track(1, (110.0, 100.0, 150.0, 180.0)), tracks[1]])
    draw_tracks(FakeFrame(), tracks, cv2, trails=trails)

    boxes = [c for c in cv2.calls if c[0] == "rectangle" and c[4] == 2]
    labels_bg = [c for c in cv2.calls if c[0] == "rectangle" and c[4] == -1]
    texts = [c for c in cv2.calls if c[0] == "putText"]
    assert [b[3] for b in boxes] == [color_for_id(1), color_for_id(2)]
    assert [b[3] for b in labels_bg] == [color_for_id(1), color_for_id(2)]
    assert [t[1] for t in texts] == ["#1", "#2"]
    assert any(c[0] == "line" for c in cv2.calls)  # trail segment drawn


def test_draw_tracks_skips_fully_off_frame_box():
    cv2 = FakeCv2()
    draw_tracks(FakeFrame(), [track(1, (700.0, 100.0, 740.0, 180.0))], cv2)
    assert cv2.calls == []


# -- CLI parsing --------------------------------------------------------------

def test_cli_defaults_and_flags():
    args = run_video.parse_args(["input.mp4"])
    assert (args.out, args.detector, args.conf, args.max_frames,
            args.trails, args.summary_json) == \
        ("tracked.mp4", "yolo", 0.15, None, 30, None)
    args = run_video.parse_args(
        ["in.mp4", "--out", "o.mp4", "--conf", "0.4", "--max-frames", "50",
         "--trails", "0", "--summary-json", "s.json", "--detector", "blob"])
    assert (args.conf, args.max_frames, args.trails) == (0.4, 50, 0)


@pytest.mark.parametrize("argv", [
    ["in.mp4", "--conf", "0"], ["in.mp4", "--conf", "1.5"],
    ["in.mp4", "--max-frames", "0"], ["in.mp4", "--trails", "-1"],
])
def test_cli_rejects_bad_values(argv):
    with pytest.raises(SystemExit):
        run_video.parse_args(argv)


# -- pipeline with fake detector + fake cv2 -----------------------------------

class FakeDetector:
    """One player drifting right; optionally a low-confidence ghost."""

    def __init__(self, fail_on_frame=None):
        self.frame = 0
        self.fail_on_frame = fail_on_frame

    def detect(self, frame):
        self.frame += 1
        if self.frame == self.fail_on_frame:
            raise RuntimeError("boom")
        x = 100 + self.frame * 5
        return [Detection(box=(x, 100, x + 40, 180), score=0.9,
                          appearance=(0.8, 0.1, 0.05, 0.05)),
                Detection(box=(400, 100, 440, 180), score=0.1)]


@pytest.fixture()
def input_video(tmp_path):
    path = tmp_path / "input.mp4"
    path.write_bytes(b"not really a video; FakeCv2 does not care")
    return path


def test_pipeline_end_to_end_with_fakes(tmp_path, input_video):
    cv2 = FakeCv2(frames=[FakeFrame() for _ in range(5)])
    summary_path = tmp_path / "summary.json"
    summary = run_video.run_video(
        input_video, tmp_path / "tracked.mp4", FakeDetector(),
        trail_len=10, summary_json=summary_path, conf=0.15,
        detector_name="fake", cv2_module=cv2)
    assert len(cv2.written) == 5
    assert summary["frames_processed"] == 5
    # The 0.1-score ghost is below --conf and never becomes an identity.
    assert summary["identities"] == 1
    assert summary["detections_total"] == 5
    assert summary["tracks"][0]["frames_seen"] == 5
    assert summary["truncated_by_max_frames"] is False
    assert json.loads(summary_path.read_text())["identities"] == 1
    assert ("cap_release",) in cv2.calls
    assert ("writer_release",) in cv2.calls


def test_pipeline_max_frames_truncates_and_reports_honestly(
        tmp_path, input_video):
    cv2 = FakeCv2(frames=[FakeFrame() for _ in range(5)])
    summary = run_video.run_video(
        input_video, tmp_path / "o.mp4", FakeDetector(),
        max_frames=2, cv2_module=cv2)
    assert summary["frames_processed"] == 2
    assert summary["truncated_by_max_frames"] is True
    assert len(cv2.written) == 2

    # max_frames == exact length is not truncation.
    cv2 = FakeCv2(frames=[FakeFrame() for _ in range(3)])
    summary = run_video.run_video(
        input_video, tmp_path / "o.mp4", FakeDetector(),
        max_frames=3, cv2_module=cv2)
    assert summary["truncated_by_max_frames"] is False


def test_pipeline_graceful_errors(tmp_path, input_video):
    detector = FakeDetector()
    with pytest.raises(run_video.VideoError, match="not found"):
        run_video.run_video(tmp_path / "missing.mp4", tmp_path / "o.mp4",
                            detector, cv2_module=FakeCv2())
    with pytest.raises(run_video.VideoError, match="differ"):
        run_video.run_video(input_video, input_video, detector,
                            cv2_module=FakeCv2())
    with pytest.raises(run_video.VideoError, match="could not open"):
        run_video.run_video(input_video, tmp_path / "o.mp4", detector,
                            cv2_module=FakeCv2(opened=False))
    with pytest.raises(run_video.VideoError, match="no readable frames"):
        run_video.run_video(input_video, tmp_path / "o.mp4", detector,
                            cv2_module=FakeCv2(frames=[]))
    with pytest.raises(run_video.VideoError, match="for writing"):
        run_video.run_video(
            input_video, tmp_path / "o.mp4", detector,
            cv2_module=FakeCv2(frames=[FakeFrame()], writer_opened=False))
    with pytest.raises(run_video.VideoError, match="detector failed on frame 2"):
        run_video.run_video(
            input_video, tmp_path / "o.mp4", FakeDetector(fail_on_frame=2),
            cv2_module=FakeCv2(frames=[FakeFrame(), FakeFrame()]))


def test_main_reports_missing_input_without_traceback(tmp_path, capsys):
    # Default (yolo) detector: the missing file must be reported before
    # any attempt to load YOLO, so this passes with ultralytics absent.
    rc = run_video.main([str(tmp_path / "nope.mp4")])
    assert rc == 1
    assert "not found" in capsys.readouterr().err


def test_sample_video_rejects_bad_parameters(tmp_path):
    with pytest.raises(ValueError):
        make_sample_video.make_sample_video(tmp_path / "s.mp4", frames=0)
    with pytest.raises(ValueError):
        make_sample_video.make_sample_video(tmp_path / "s.mp4", width=10)
    assert make_sample_video.kit_for(0) == "gk_home"
    assert make_sample_video.kit_for(3) == "away"


# -- real OpenCV only (requirements-video environment) ------------------------

def test_blob_detector_and_sample_render_with_real_opencv():
    cv2 = pytest.importorskip("cv2")
    np = pytest.importorskip("numpy")
    from src.detector import SaturatedBlobDetector

    gt = {0: (100, 100, 134, 178), 3: (500, 300, 534, 378)}
    frame = make_sample_video.render_frame(cv2, np, gt, 960, 540)
    dets = SaturatedBlobDetector().detect(frame)
    assert len(dets) == 2
    # Boxes land on the drawn players (scaled simulator -> frame coords).
    centres = sorted(d.centre for d in dets)
    assert centres[0][0] == pytest.approx(117 * 960 / 1050, abs=6)
    assert centres[1][0] == pytest.approx(517 * 960 / 1050, abs=6)
    # Kit histograms differ: yellow GK vs blue away shirt.
    assert dets[0].appearance != dets[1].appearance
