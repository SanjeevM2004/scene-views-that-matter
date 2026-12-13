# What our model can do

**Task.** The model gets a few photos of a room (k frames + camera poses, no depth sensor) and has to say where the
room's surfaces and objects are, including the parts the photos did not show.

**Compared with**
- **VGGT-1B:** the state of the art for few-view 3D reconstruction (CVPR 2025), run zero-shot on the same frames.
- **VGGT-style, trained on our rooms** (`dinov2_vggtmini`): VGGT's design (alternating frame / global attention) on the
  same frozen DINOv2 features, trained on the **same 200 rooms**, with the same kinds of losses (depth, geometry, BYOL) and the same probe as
  ours. This is the fair baseline: same data, mostly the architecture differs.
- **Control:** the same readout, but it knows only where the cameras are, not what they saw. Anything it gets right
  is a room prior.

All numbers are on **20 test rooms** never used in training.

---

## 0. Fair evaluation (read this first)

The sections below use the greedy first-k frames and one hard cut ("found" = ≥ 70% covered at the probe threshold).
That cut can flip an object red even when the prediction is good: in the living room, ours had 76% precision on a
cabinet but covered 61% < 70%, so it was marked missed. `fair_eval.py` removes both problems:

- **Given frames:** k = 5, 10, 20 frames drawn **at random** from the room's pool, 5 random sets per room.
- **Test frames:** up to 10 random pool frames that were not given, ≥ 2 s from every given frame, and with **≥ 30% of what
  they see already seen** by the given frames.
- **Scored region:** only what the test frames see and the given frames did not.
- **Object score (box average):** mean probability on the object's hidden surface inside its box ("in"), vs. mean
  probability on empty space inside or within 30 cm of the box ("out"). Reported as a threshold-free local AUC, as
  in − out, and as found(t) = in ≥ t and out < t over **every** threshold t.
- **Two environments:** the 20 test rooms, plus **15 new ARKitScenes Validation rooms** downloaded and packed for this
  test (different homes, never seen in training or model selection).

![fair thresholds](plots/main/6_fair_thresholds_test.png)
![fair threshold-free](plots/main/7_fair_threshold_free_test.png)

**Ours vs. the VGGT-style model trained on the same rooms** (paired over rooms, 95% CI):

| score | 5 frames | 10 frames | 20 frames |
|---|---|---|---|
| voxel AUC, test rooms | **+0.024** [+0.014, +0.034] | **+0.019** [+0.006, +0.033] | **+0.026** [+0.012, +0.042] |
| voxel AUC, new rooms | **+0.020** [+0.005, +0.032] | **+0.016** [+0.003, +0.028] | +0.011 [−0.004, +0.027] |
| in − out, test rooms | **+0.024** [+0.013, +0.035] | **+0.014** [+0.002, +0.024] | **+0.020** [+0.006, +0.035] |
| in − out, new rooms | **+0.013** [+0.004, +0.025] | **+0.008** [+0.002, +0.015] | +0.008 [−0.005, +0.026] |
| object local AUC, test rooms | +0.004 [−0.010, +0.018] | +0.010 [−0.004, +0.023] | **+0.032** [+0.004, +0.062] |
| object local AUC, new rooms | −0.003 [−0.018, +0.013] | −0.004 [−0.018, +0.011] | +0.002 [−0.029, +0.046] |

**Reading.** Across thresholds (top row of the first figure), ours is at or above the trained VGGT-style model from
t ≈ 0.25 up; it trails only at very low thresholds with 5 frames. On voxels and on the in − out contrast, ours is
better in 10 of 12 cells and never significantly worse. Per object, the two are **tied** (one significant win, at 20 frames
on the test rooms). Both trained models beat the control clearly. **Ours is consistently, modestly better than a
trained VGGT-style model, not better in every case.** VGGT-1B could not be re-run on the random frames yet (out of
system memory, see below), so it is missing from these two figures.

New-room figures: `plots/main/6_fair_thresholds_new.png`, `plots/main/7_fair_threshold_free_new.png`. Raw:
`results/fair_eval/{test,new}.jsonl`.

## 1. Finding objects the camera did not fully see

![hidden objects](plots/main/1_hidden_objects.png)

- **Partly seen objects (35–70% visible), 5 frames:** ours 64%, trained VGGT-style 55%, control 33%, VGGT-1B 0%.
  VGGT-1B only rebuilds the surface it sees, so it never completes an object. Both trained models learn to complete.
- **More frames (right):** ours goes 50% → 61% → 71% (5 / 10 / 20 frames) vs. 42% → 51% → 58% for the trained
  VGGT-style model. Paired over the same rooms: **+8, +10, +13 points**. The 95% CI includes zero at 5 and 10 frames
  ([−3, +20], [−1, +21]) and just clears it at 20 ([+0, +27]). **Ours is ahead in every setting, but the margin over the
  fair baseline is small and only borderline significant.**
- **Limit:** objects with **0%** visible are found by the control more often (35% vs. 26%). Our model completes what it
  glimpsed; it does not guess objects it never saw.

### Is it just noise? (empty space marked as surface)

"Found" already penalizes noise: within 30 cm of the object, ≥ 50% of the predicted surface must be real.

![completion vs noise](plots/main/4_completion_vs_noise.png)

**How to read it.** Each dot is one of the 69 partly seen objects (5 frames). Up = more of the object completed,
right = fewer empty voxels marked as surface nearby. Shaded = found. ✕ = the median object.

- **VGGT-1B**, bottom-left: it does not complete (median 23%), and it is not cleaner either (42%).
- **The control**, top-middle: it completes (94%) by painting everything, so half its objects are too noisy (52%).
- **Ours and the trained VGGT-style model**, top-right: both complete (92% / 90%) at the same cleanliness (62%).
- **Right panel**, stricter noise rules with 95% CIs over rooms: ours beats the control at every rule up to 75%
  (**+30 [+20, +40]** at 50%, **+17 [+6, +29]** at 70%), and is **tied with the trained VGGT-style model**
  (+9 [−5, +21] at 50%, 0 at 70%).

**Limit:** cleaner than the control, not clean. Over the whole room, 47% of our surface predictions are real
(trained VGGT-style 46%, control 37%, VGGT-1B 35%), and at an 80% rule nobody finds anything.

## 2. Real scenes, every method (fair protocol)

**20 random given frames**, and a reference frame that was never given but overlaps them by ≥ 30%. Each method uses
**its own threshold, tuned on training rooms** (`fair_eval.py --phase tune`: the threshold that finds the most objects
there; ours 0.40, trained VGGT-style 0.30, control 0.30), never on these scenes. Only what the given frames did **not** see
is marked: **teal** = hidden surface filled in correctly, **orange** = missed, **magenta ×** = empty space marked as
surface (noise). Every box shows **in** (mean probability on the object's hidden surface) and **out** (mean probability on
empty space in or around the box). Green = in ≥ threshold and out < threshold. Scenes are picked automatically, with no look
at any prediction (`pick_scene`).

![living room 2](plots/main/5_scene_47333937.png)

Living room (`47333937`): **ours finds 2 of 3** (table, chair) and **92%** of its fill is real. The trained VGGT-style
model and the control find 0 of 3 (67% and 60% real): they fill the hidden surface too, but just as much of the empty
space around it ("out" 0.44 to 0.57).

![study](plots/main/5_scene_42899714.png)

Study (`42899714`, portrait video): all three find 2 of 3 chairs, but ours is the cleanest around them (out 0.17 / 0.19
vs. 0.25 to 0.30). No one finds the sofa.

Third scene: `plots/main/5_scene_47333931.png`.

**Found rate with the training-tuned thresholds** (all held-out rooms, 95% CI over rooms):

| | 5 frames | 10 frames | 20 frames |
|---|---|---|---|
| test rooms: ours / trained / control | **39%** / 27% / 24% | **33%** / 32% / 22% | **32%** / 23% / 21% |
| ours − trained | **+12** [+6, +19] | +1 [−6, +9] | +8 [−0, +21] |
| new homes: ours / trained / control | **33%** / 30% / 21% | **32%** / 30% / 26% | **31%** / 28% / 30% |
| ours − trained | +3 [−5, +10] | +2 [−2, +7] | +2 [−15, +15] |

Ours has the highest found rate in all 6 settings, and the gain is significant at 5 frames on the test rooms. Lowering the
threshold does not raise anyone's found rate: the tuned thresholds (0.30 to 0.40) sit at the defaults, because a lower
threshold also lights up the empty space around the object ("out"), which then fails the rule.

## 2a. Frame by frame: what each method gets right as cameras are added

`frame_by_frame.py`: one row per method, one column per number of given frames (1, 2, 3, 5, 10, 20; the first k of
the pool, the same cameras in every row; the newest camera in red). Each map is the room seen from above, with one square
per 10 cm column of the room (floor to 2 m):
**dark teal** = surface a camera saw, predicted as surface · **green** = surface no camera saw, predicted as surface
(completion) · **orange** = surface missed · **magenta** = empty space predicted as surface (noise) · **light grey** =
empty space correctly left empty. A square counts as covered if most of its surface is predicted. The percentages
in the titles count every voxel. The bottom curves track coverage, completion and precision vs. frames. Each
probe uses its own validation threshold.

![frame by frame 48018381](plots/main/9_frame_by_frame_48018381.png)

| room 48018381, frames | 1 | 2 | 3 | 5 | 10 | 20 |
|---|---|---|---|---|---|---|
| what the cameras saw (covered) | 20% | 37% | 45% | 58% | 70% | 83% |
| VGGT-1B covered / real | – | 5% / 17% | 17% / 39% | 40% / 60% | 46% / 47% | 54% / 56% |
| trained VGGT-style covered / real | 58% / 44% | 59% / 49% | 64% / 50% | 67% / 56% | 66% / 61% | 68% / 58% |
| control covered / real | 62% / 35% | 64% / 34% | 64% / 34% | 64% / 35% | 63% / 36% | 62% / 39% |
| **ours** covered / real | 37% / 39% | 46% / 45% | 50% / 49% | **66% / 54%** | 64% / 60% | **76% / 57%** |

**Reading.**
- VGGT-1B only rebuilds what the cameras saw (its maps are mostly dark teal plus orange). It never fills unseen space,
  and its coverage stays below the cameras' own.
- The control paints the room's outline from the camera layout alone: high coverage from frame 1, but only 35% real, and
  it never improves with more frames.
- The two trained models fill unseen space (green) and become cleaner as frames are added. With 1 to 3 frames, ours fills less
  than the trained VGGT-style model. From 5 frames on it matches it, and at 20 frames it covers the most (76% vs. 68%) at the same
  precision.
- Second room: `plots/main/9_frame_by_frame_47333937.png`. Ours has the highest precision at every k (50 to 56% vs. 44 to 52%
  for the trained VGGT-style model and 31 to 34% for the control), with similar coverage from 2 frames on.

## 2b. The whole room from above

`topdown.py`: every voxel at its real position seen from above (floor and ceiling removed), the given cameras as blue
wedges, object footprints, and our depth estimates back-projected into the room. Every method gets the **same 10 frames**:
the first 10 of the pool, because VGGT-1B could only be run on those (see section 0). Thresholds were tuned on training rooms.

![topdown 48018381](plots/main/8_topdown_48018381.png)

Room `48018381`: **ours finds 3 of 8** partly hidden objects (table, cabinet, stove). The trained VGGT-style model and the
control find 1 each, and VGGT-1B finds 0: it fills only 14% of the unseen surface. The depth panel shows the room's
outline recovered from images alone, but it is noisy (patch-level depth, about 20% error).

![topdown 47333937](plots/main/8_topdown_47333937.png)

Room `47333937` on the same first-10 frames: **ours finds 0 of 3** here; the trained VGGT-style model and the control
find 2 (the chairs, where ours puts in 0.21 < t = 0.35). With 20 random frames (section 2), in one view of this room, ours found
2 of 3 and the others found 0. Single scenes swing both ways, so the population numbers in sections 0 and 2 are the evidence.

## 3. One object up close

![example](plots/main/2_example.png)

A shelf the 5 frames saw 47% of. VGGT-1B rebuilds only the visible half (52%). The control covers 100% but also fills
the empty space around it. Ours completes it (86%) and keeps the surroundings mostly clean. (Picked at random from
the objects ours found and the control and VGGT-1B missed. The trained VGGT-style model is not in this figure, so use
the scenes above for the four-way comparison.)

## 4. Depth without a depth sensor

![depth](plots/main/3_depth.png)

Trained by **distilling a depth autoencoder** (the autoencoder sees LiDAR during training only), the model predicts
depth from the image alone: error **20%** vs. **43%** for a room-average guess. VGGT also predicts depth (it is built for
that), so this is a capability, not a win over VGGT.

---

## Bottom line

- **vs. VGGT-1B (zero-shot SOTA):** we complete hidden objects, and it cannot (64% vs. 0% on partly seen objects).
  It has never seen our rooms, though, so this mostly shows that **completion must be learned**.
- **vs. the control:** what we see matters: twice the found rate, and the gap holds under strict noise rules.
- **vs. a VGGT-style model trained on the same data (fair protocol, section 0, two environments):** ours is
  significantly better on hidden voxels and on the in-vs-out contrast in 10 of 12 settings, and never significantly
  worse. Per object the two are tied. **Claim a consistent, modest gain from our design (depth distillation +
  geometry-prior attention + scene memory), not a large architectural win.**
- **Main weakness (both trained models):** hidden objects are filled as diffuse blobs. The in-vs-out contrast is
  only about 0.13 to 0.15 probability. Sharper object boundaries are the next thing to fix.

Fair evaluation: `python experiments/fair_eval.py --phase {vggt,eval,plot} --rooms {test,new}` (resumable).
Run: `python experiments/what_we_can_do.py [--figs 1,2,3,4,5] [--scenes vid:frame,...]` (needs `plots/objects_k5.json`
from `qualitative.py --exp 4`, the VGGT cache from `eval/sota_vggt.py` and the `dinov2_vggtmini` checkpoint and probe).
Full analyses: [`DETAILS.md`](DETAILS.md).
