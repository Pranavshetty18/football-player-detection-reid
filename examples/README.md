# Examples

- `tracker_config.json` — every tracker hyperparameter at its default
  value. Copy it, change a value, and load it with
  `TrackerConfig.from_json_file(...)`; invalid values and misspelled keys
  raise immediately instead of being silently ignored.
- `track_synthetic.py` — smallest end-to-end run: config → tracker →
  simulated episode → metrics. No video, GPU, or model download needed.

```bash
python examples/track_synthetic.py
```

For real footage, `scripts/run_video.py` wires the same tracker to the
YOLOv11 + OpenCV detector in `src/detector.py` (needs
`requirements-video.txt`).
