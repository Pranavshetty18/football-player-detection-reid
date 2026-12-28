# Changelog

All entries are dated when the work actually happened. This project was
built on 2026-12-28; there is no earlier history to report.

## 2026-12-28

### Added
- Initial project: YOLOv11 + OpenCV detector adapter (lazy imports,
  jersey hue histogram), from-scratch two-stage (ByteTrack-style)
  tracker with motion + appearance cost and tracklet stitching,
  synthetic pitch simulator with ground truth, and from-scratch
  ID-switch / fragmentation / coverage metrics.
- Synthetic ablation results (14 players, 300 frames, seeds 7/21/99):
  full tracker 43 ID switches vs 80 motion-only. No real-footage mAP
  is claimed.
- `TrackerConfig` dataclass with validation and JSON loading
  (`src/config.py`, `examples/tracker_config.json`); tracker accepts a
  config object or validated keyword overrides.
- Exact-duplicate detection suppression inside the tracker (near-
  duplicates deliberately left to detector NMS — see
  `docs/failure-modes.md`).
- Parameter sweep script (`scripts/sweep.py`) generating
  `docs/ablations.md` from actual runs; CLI flags for
  `scripts/evaluate.py` (`--seeds`, `--players`, `--frames`).
- Architecture and failure-modes docs (`docs/architecture.md`,
  `docs/failure-modes.md`), examples, `pyproject.toml`, and `Makefile`.
- A GitHub Actions CI workflow (Python 3.10–3.12, pytest plus synthetic
  smoke tests) is prepared at `.github/workflows/ci.yml` but not yet
  pushed: the automation identity used for pushes lacks the GitHub
  `workflows` permission (403 on tree creation). It needs that
  permission granted, or one manual commit via the GitHub UI.
- Edge-case tests: empty detections, duplicate boxes, long-occlusion
  stitching boundaries, identical kits, simulator determinism, and
  config validation.
