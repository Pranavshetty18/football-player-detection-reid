# Football Player Detection & Re-Identification

YOLOv11 + OpenCV player detection with an **occlusion-aware tracker** built
from scratch: two-stage (ByteTrack-style) association, jersey-colour
appearance, constant-velocity motion, and **tracklet stitching** that
resurrects an identity after a long occlusion instead of inventing a new
player.

Generic demos stop at "YOLO draws boxes". The hard part on a pitch is
identity: players cross, teammates wear identical kits, and the far-side
player disappears behind three others. This repo is about that part, and
it measures it.

## What is different here

1. **Two-stage association** — high-confidence detections match first;
   low-confidence detections (typical under occlusion) may only *rescue*
   an existing track, never spawn a new identity.
2. **Motion + appearance cost** — predicted centre distance plus jersey
   hue-histogram distance. Motion alone swaps identities at crossings;
   colour alone cannot separate teammates. The sum survives both.
3. **Tracklet stitching** — a track that dies during occlusion is kept in
   a pool; a new detection near its extrapolated path with a similar
   jersey revives the *same* id.
4. **A synthetic pitch simulator with known ground truth**, so ID
   switches and fragmentation are measured, with ablations showing what
   each piece buys. No downloaded clip is passed off as a benchmark.

## Results (synthetic simulator, 14 players, 300 frames, 3 seeds)

| Variant | ID switches (total) | Fragmentation / player | Coverage |
|---|---|---|---|
| Full tracker | **43** | 1.29–1.57 | 0.922–0.931 |
| Motion only (no appearance) | 80 | 2.07–2.29 | 0.922–0.931 |
| No low-confidence stage | 46 | 1.43–1.93 | 0.900–0.910 |

Reproduce: `python -m scripts.evaluate`

Honest reading: appearance is the big win at crossings; the
low-confidence stage mainly buys coverage. Stitching is unit-tested but
rarely triggers in the simulator because `max_age=15` already bridges
most occlusions — it matters when occlusion outlasts `max_age`, which the
tests construct explicitly.

## Run it

```bash
pip install -r requirements.txt          # tracker + simulator + tests
python -m pytest -q                      # 8 tests, no GPU/downloads
python -m scripts.evaluate               # synthetic ablations

pip install -r requirements-video.txt    # ultralytics + opencv
python -m scripts.run_video match.mp4 --out tracked.mp4
```

## Layout

- `src/geometry.py` — IoU + NMS from scratch
- `src/tracker.py` — two-stage association, appearance cost, stitching
- `src/simulator.py` — synthetic pitch: crossings, occlusions, detector noise
- `src/metrics.py` — ID switches, fragmentation, coverage from scratch
- `src/detector.py` — YOLOv11 (ultralytics) + OpenCV jersey histogram (lazy imports)
- `scripts/evaluate.py`, `scripts/run_video.py`

## Honest limits

- **No real-footage mAP is claimed.** Default `yolo11n.pt` is COCO-pretrained
  `person`, not a football model: expect far-side misses and no
  referee/ball distinction. Fine-tune on a labelled pitch dataset before
  quoting accuracy.
- Jersey histograms separate kits, not teammates; identical-kit crossings
  still cause some ID switches (see fragmentation > 1 above).
- Simulator numbers are regression numbers on synthetic data with
  same-author bias, not match performance.
- No camera-motion compensation, no homography/pitch coordinates, no
  learned re-ID embedding — all natural next steps, none claimed here.
