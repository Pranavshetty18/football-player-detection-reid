# Changelog

All entries are dated when the work actually happened. This project was
built on 2026-12-28; there is no earlier history to report.

## 2026-12-28

### Added (persistent re-ID)
- Whole-video persistent re-identification: appearance galleries per
  identity (diverse exemplars + EMA prototype, capped), dead identities
  retained for the entire video, margin-gated re-entry matching that
  ignores position (leave the frame, return minutes later anywhere,
  same #id) and refuses ambiguous identical-kit merges.
- Multi-part appearance descriptor (hair/torso/shorts/legs hue +
  brightness, 48 dims) replacing the 4-bin jersey histogram in both
  detectors; gallery distance also used in live association
  (simulator ID switches 43 -> 41, sample clip 14 -> exactly 10 ids).
- CLI: any laptop video path (positional or `--input`, `~`/quotes),
  persistent re-ID on by default (`--no-persistent-reid`,
  `--reid-max-distance`, `--reid-margin`), per-id summary printed and
  written to `<output>-summary.json` with segments and re-entry events.
- `tests/test_reentry.py` (13 tests): 1500-frame absence re-entry,
  repeated re-entries, ambiguous teammates, descriptor parts, CLI.
  Suite: 66.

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
- Real video demo: `scripts/run_video.py` gained `--conf`, `--max-frames`,
  `--trails N` (0 = off), `--summary-json`, `--detector {yolo,blob}` and
  plain-language errors (missing/corrupt input, unwritable output,
  `--out` == input) checked before any model loads. Annotation moved to
  `src/annotation.py`: per-identity colours, filled `#id` labels that stay
  in-frame at the edges, tapering motion trails, per-id run summary.
- `scripts/make_sample_video.py` generates a synthetic sample clip
  (simulator-driven kit-coloured players, shirt numbers = ground truth)
  and a saturated-blob detector runs the full pipeline on it with plain
  OpenCV — no footage or YOLO download. The blob detector is explicitly
  not a person detector; default-seed run yields 14 identities for 10
  synthetic players (merged silhouettes at crossings), reported as-is.
- Video-demo tests (`tests/test_video_demo.py`, 22 tests): annotation,
  trails, summary JSON, CLI validation and the full pipeline driven by a
  fake detector + fake cv2, so they run without heavy dependencies; the
  real-OpenCV blob/render test skips when OpenCV is absent. Suite: 53.
- Edge-case tests: empty detections, duplicate boxes, long-occlusion
  stitching boundaries, identical kits, simulator determinism, and
  config validation.
