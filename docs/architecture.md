# Architecture

Detection is a commodity (YOLOv11); identity is the problem this repo
works on. The design keeps those separate: anything that can emit
`Detection(box, score, appearance)` can feed the tracker, and the tracker
has zero heavy dependencies, so it is testable against a simulator with
known ground truth.

```mermaid
flowchart LR
    subgraph inputs["Detection sources (interchangeable)"]
        YOLO["YOLOv11 + OpenCV<br/>src/detector.py<br/>(lazy imports, optional)"]
        SIM["Synthetic pitch simulator<br/>src/simulator.py<br/>(known ground truth)"]
    end
    YOLO -->|"Detection(box, score,<br/>jersey histogram)"| TRK
    SIM -->|"Detection(box, score,<br/>jersey histogram)"| TRK
    CFG["TrackerConfig<br/>src/config.py<br/>(validated, JSON-loadable)"] --> TRK
    subgraph TRK["Tracker — src/tracker.py"]
        DEDUP["exact-duplicate removal"] --> S1["stage 1: high-confidence<br/>association"]
        S1 --> S2["stage 2: low-confidence<br/>rescue (existing tracks only)"]
        S2 --> AGE["age unmatched tracks;<br/>retire past max_age"]
        AGE --> BIRTH["birth new tracks /<br/>stitch dead tracklets"]
    end
    TRK -->|"live tracks (id, box)"| OUT["annotated video<br/>scripts/run_video.py"]
    TRK -->|"live tracks (id, box)"| MET["metrics — src/metrics.py<br/>ID switches · fragmentation · coverage"]
    SIM -->|"ground-truth identities"| MET
```

The same pipeline in plain text:

```
frame ──► YOLOv11 person boxes ──► OpenCV jersey hue histogram ──┐
                                                                 ▼
simulator ──► noisy detections + ground truth ──► Tracker.update(detections)
                                                     │  1. drop exact duplicates
                                                     │  2. stage 1: score >= high_thresh
                                                     │  3. stage 2: low score rescues only
                                                     │  4. age / retire / stitch / birth
                                                     ▼
                                              live tracks (id, box)
```

## Modules

| Module | Responsibility | Dependencies |
|---|---|---|
| `src/geometry.py` | `Detection` dataclass, IoU, greedy NMS — from scratch | stdlib |
| `src/config.py` | `TrackerConfig`: every hyperparameter, validated, JSON round-trip | stdlib |
| `src/tracker.py` | two-stage association, motion+appearance cost, tracklet stitching | stdlib |
| `src/simulator.py` | synthetic pitch: crossings, occlusions, detector noise, ground truth | stdlib |
| `src/metrics.py` | ID switches, fragmentation, coverage — from scratch | stdlib |
| `src/detector.py` | YOLOv11 (ultralytics) + OpenCV jersey histogram, lazy imports | optional |
| `scripts/evaluate.py` | ablation variants vs the simulator | stdlib |
| `scripts/sweep.py` | one-parameter-at-a-time sweep → `docs/ablations.md` | stdlib |
| `scripts/run_video.py` | tracker over a real video file | optional |

## Association cost

For a track/detection pair inside the gate (`gate_px` from the
constant-velocity predicted centre):

```
cost = predicted_centre_distance
     + appearance_weight * histogram_distance(track_jersey, det_jersey)
     - 30 * IoU(track_box, det_box)
```

- **Motion alone** swaps identities at crossings: both players are near
  both predictions.
- **Appearance alone** cannot separate teammates in identical kits, and
  the histogram is only 4 hue bins.
- The sum survives both failure modes; the sweep in `docs/ablations.md`
  shows ID switches falling 80 → 43 as `appearance_weight` goes 0 → 60
  (synthetic, 3 seeds) and saturating after that.

Assignment is greedy by ascending cost, not Hungarian: at ≤22 players the
difference is negligible in practice, and greedy keeps the code
dependency-free and explainable. This is a deliberate trade-off, not an
oversight — see `docs/failure-modes.md`.

## Track lifecycle

```
            high-conf detection, no match, no stitch candidate
  (none) ───────────────────────────────────────────────► LIVE
                                                             │  ▲
                                          matched (stage 1/2)│  │ matched
                                                             ▼  │
                                                           LIVE (age reset)
                                                             │
                                          unmatched each frame, age += 1
                                                             │
                                              age > max_age  ▼
  LIVE ───────────────────────────────────────────────► DEAD POOL
                                                             │
              new detection near extrapolated path,           │ stitch_window
              similar jersey (hist <= stitch_max_hist)       │ expires
                                                             ▼ ▼
                                              LIVE (same id,   forgotten;
                                              stitches += 1)   next sighting
                                                               is a new id
```

Low-confidence detections (`low_thresh <= score < high_thresh`) can only
match an existing live track in stage 2. They never spawn an identity and
never stitch — under occlusion a detector's low-confidence box is evidence
for a player we already know about, not evidence of a new one.

## Why a simulator

There is no labelled match footage in this repo, and quoting accuracy on
an unlabelled downloaded clip would be fabrication. The simulator
generates the exact failure modes the tracker is built for (crossings,
occlusions with low-confidence detections, misses, box jitter) with known
identities, so ID switches and fragmentation are measured. The cost is
same-author bias: the simulator's noise model is my guess at a detector,
so its numbers are regression numbers for comparing variants, never match
performance. No real-footage mAP is claimed anywhere in this repo.
