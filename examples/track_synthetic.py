"""Minimal end-to-end usage without a video file or model download.

    python examples/track_synthetic.py

Loads the sample config, runs the tracker over one simulated episode, and
prints the synthetic metrics. Swap ``simulate(...)`` for detections from
``src.detector.YoloDetector`` to run the same tracker on real footage
(see ``scripts/run_video.py``).
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import TrackerConfig
from src.metrics import evaluate
from src.simulator import simulate
from src.tracker import Tracker


def main() -> None:
    config = TrackerConfig.from_json_file(
        Path(__file__).with_name("tracker_config.json"))
    tracker = Tracker(config=config)

    detections_per_frame, ground_truth = simulate(seed=7)
    predicted = []
    for detections in detections_per_frame:
        live = tracker.update(detections)
        predicted.append([(t.track_id, t.box) for t in live])

    print("synthetic episode: 14 players, 300 frames, seed=7")
    print(evaluate(predicted, ground_truth))
    print(f"identities created: {tracker.next_id - 1}, "
          f"occlusion stitches: {tracker.stitches}")


if __name__ == "__main__":
    main()
