"""Synthetic evaluation: full tracker vs ablations.

Run:  python -m scripts.evaluate [--seeds 7,21,99] [--players 14] [--frames 300]
The ablations are the point -- they show what each unorthodox piece buys:
  full            two-stage + appearance + stitching
  no_appearance   motion only (generic tutorial tracker)
  no_stitching    identities fragment after long occlusions
  no_low_stage    low-confidence rescue disabled (ByteTrack stage removed)
All numbers are on the synthetic simulator, NOT real match footage.
"""
import argparse
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.simulator import simulate
from src.tracker import Tracker
from src.metrics import evaluate


def run(dets: list, gt: list, **kwargs: float) -> dict:
    tracker = Tracker(**kwargs)
    predicted = []
    for frame_dets in dets:
        live = tracker.update(frame_dets)
        predicted.append([(t.track_id, t.box) for t in live])
    result = evaluate(predicted, gt)
    result["stitches"] = tracker.stitches
    result["tracks_created"] = tracker.next_id - 1
    return result


def main() -> None:
    ap = argparse.ArgumentParser(description="Synthetic tracker ablations")
    ap.add_argument("--seeds", default="7,21,99",
                    help="comma-separated simulator seeds")
    ap.add_argument("--players", type=int, default=14)
    ap.add_argument("--frames", type=int, default=300)
    args = ap.parse_args()
    for seed in (int(s) for s in args.seeds.split(",") if s.strip()):
        dets, gt = simulate(n_players=args.players, frames=args.frames,
                            seed=seed)
        print(f"\nseed={seed}  players={args.players} "
              f"frames={args.frames} (synthetic)")
        for name, kwargs in [
            ("full", {}),
            ("no_appearance", {"appearance_weight": 0.0}),
            ("no_stitching", {"stitch_window": 0}),
            ("no_low_stage", {"low_thresh": 0.5}),
        ]:
            r = run(dets, gt, **kwargs)
            print(f"  {name:15s} ID switches={r['id_switches']:3d}  "
                  f"fragmentation/player={r['fragmentation_per_player']:.2f}  "
                  f"coverage={r['coverage']:.3f}  stitches={r['stitches']}  "
                  f"tracks={r['tracks_created']}")


if __name__ == "__main__":
    main()
