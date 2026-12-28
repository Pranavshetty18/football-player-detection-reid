# Failure modes

Known ways this tracker gets identity wrong, what (if anything) mitigates
each, and how it shows up in the synthetic numbers. Anything not listed
here as handled should be assumed unhandled.

## 1. Identical-kit crossings (teammates)

Jersey histograms separate kits, not teammates. When two teammates cross,
appearance contributes ~0 discriminating cost and the decision rests on
motion prediction alone. If they cross at similar speeds and the boxes
overlap for several frames, ids can swap.

- **Mitigation:** constant-velocity prediction + IoU bonus.
- **Evidence:** fragmentation stays above 1.0 per player even for the
  full tracker (1.29–1.57 across seeds) — some identity churn remains.
- **Test:** `test_identical_kit_crossing_keeps_two_tracks` asserts the
  weaker honest claim (two tracks survive, no extra identities), not
  that swaps are impossible.
- **Real fix (not claimed):** a learned re-ID embedding (face/body/
  gait), or pose keypoints. Colour histograms will never do this.

## 2. Leaving the frame / long absence (persistent re-ID)

With `persistent_reid=True` (the video CLI default) identities never
expire during a video: a player gone for minutes reclaims the same id
on re-entry, anywhere in the frame, if their appearance-gallery match
is within `reid_max_distance` and beats the second-best dormant
identity by `reid_margin`. Position is ignored for this step, so
camera pans/cuts do not break it. Without persistent re-ID, stitching
only revives an id within `stitch_window` (45 frames) near the
extrapolated path, and later reappearances are new identities.

Failure shapes that remain, by design:

- **Ambiguous teammates:** two dormant same-kit players match almost
  equally -> margin rule refuses, new id. Fragmentation, not a wrong
  merge. This is the honest ceiling of colour-based re-ID.
- **Only one dormant candidate:** a *different* same-kit player entering
  while a teammate is off-frame can inherit the dormant id if their
  descriptors are close. The margin cannot help when there is no
  runner-up; stricter `--reid-max-distance` reduces this.
- **Appearance drift:** kit change, mud, floodlight shift or a mostly
  occluded gallery can push the true match past the distance gate.

- **Tests:** re-entry after 1500 frames on the opposite side, repeated
  re-entries, ambiguous teammates refused, distinct teammate reclaimed,
  different kit / unknown appearance rejected, two simultaneous
  re-entries (`tests/test_reentry.py`); stitching boundaries in
  `tests/test_tracker.py`, `tests/test_edge_cases.py`.
- **Evidence:** in the simulator stitching rarely triggers at the
  defaults (0 stitches) because `max_age=15` already bridges most
  simulated occlusions. With `max_age=0` the sweep shows 418 stitches —
  stitching does rescue identities, but ID switches still jump to 89,
  so it is a safety net, not a substitute for keeping tracks alive.

## 3. Wrong stitch: a teammate walks into the dead track's path

Stitching checks extrapolated position + jersey similarity. A teammate
(same kit) entering near where an occluded player was heading can be
merged into the dead identity. This is the price of stitching with a
kit-level appearance signal; the `stitch_max_hist` and
`stitch_gate_px` gates bound, but do not eliminate, it.

## 4. Camera motion

Broadcast cameras pan and zoom. The motion model assumes a static
camera: a fast pan shifts every box, predicted centres are all wrong by
the pan offset, and matches can fall outside `gate_px` or attach to the
wrong neighbour. There is **no camera-motion compensation** (no ECC /
feature-based alignment) and no homography to pitch coordinates. On real
broadcast footage this is probably the first thing that breaks; the
simulator does not model it, so the synthetic numbers say nothing about
it.

## 5. Detector limits (real footage)

Default weights are COCO-pretrained `yolo11n.pt` `person`, not a
football model:

- far-side / small players are missed (coverage ceiling);
- referee and goalkeepers are just "person" — kit histograms separate
  them only if their colours differ;
- the ball is not detected or tracked at all;
- crowd / bench / advertising-board people can spawn tracks.

No real-footage mAP is claimed. Fine-tuning on a labelled pitch dataset
is required before quoting any accuracy.

## 6. Appearance signal quality

The descriptor splits the box into hair/torso/shorts/legs parts, each
an 8-bin hue histogram of saturated pixels plus a 4-bin brightness
histogram (48 dims, torso weighted most). It degrades when: kits share
colours in every part, floodlighting shifts hue, the box is mostly
grass/skin at distance, or a part is occluded by an opponent (that
part then describes the occluder). Galleries of diverse views soften
single-frame noise. Unknown appearance is neutral distance 0.5, and
unknown appearance can never reclaim an id.

## 7. Greedy assignment vs Hungarian

Association is greedy by ascending cost. In a dense goalmouth scramble
a greedy early match can steal the detection another track needed,
where a global optimum (Hungarian) would not. At ≤22 players this is
rare and the cost gate limits the blast radius, but it is a real
difference from ByteTrack-style implementations, traded for zero
dependencies and explainability.

## 8. Duplicate and near-duplicate detections

Exact-duplicate boxes with a near-identical jersey are dropped inside
the tracker (keeping the higher score) so a double-firing detector
cannot spawn a second identity. The jersey check matters: opponents
crossing can share a box exactly, separated only by kit colour, and
those must both survive. Two teammates at the exact same spot are
genuinely indistinguishable from a duplicate for that one frame; the
track ages one frame and recovers. Near-duplicates are deliberately **not** suppressed there:
two genuinely overlapping players can have IoU above 0.9, and an early
version of duplicate suppression at IoU > 0.9 measurably hurt the
simulator numbers (seed 99: 14 → 16 ID switches) by erasing real
players at crossings. Near-duplicate removal is the detector's NMS job
(`src/detector.py` applies NMS at IoU 0.5 upstream).

## 9. Simulator bias

Every number in this repo is synthetic. The simulator's occlusion model,
miss rate, jitter, and kit histograms are assumptions, and the tracker
was designed against the same failure modes the simulator generates.
Treat the numbers as regression tests for comparing variants
(appearance on/off, parameter values), not as predicted match
performance. Parameters were not tuned to the simulator beyond sanity
checks — e.g. `appearance_weight=150` scores slightly better than the
default 60 on these seeds (39 vs 41 switches) and the default was kept,
because chasing 3 synthetic seeds is overfitting.
