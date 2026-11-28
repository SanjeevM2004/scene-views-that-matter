# GOAL (read this first; written 2026-11-27)

## One-sentence goal
Train a small **question-aware view selector** for indoor scenes that decides **which and how many** of a room's
candidate views a frozen VLM should see for each question, so the VLM answers about as well as with 16 views while
looking at about 6 or fewer on average (a "FrameOracle for 3D scenes").

## Why this and not something else
- Query-aware frame selection for video is crowded (FrameOracle ICML'26, Frame-Voyager ICLR'25, Hu et al. CVPR'25, TSPO AAAI'26,
  AKS/BOLT CVPR'25, WFS-SB CVPR'26).
- For scenes, accepted work is question-agnostic coverage sampling (Spatial-MLLM NeurIPS'25, Video-3D LLM CVPR'25),
  per-view relevance (cdViews ICML'25, EagleVision CVPR'26 uses relevance + diversity), or training-free pipelines. **None predicts how many views a
  question needs.** That gap is the contribution; "which views" is supporting work.
- Evaluation is simple and well defined: answer accuracy vs. average number of views, on VSI-Bench.

## Setup (fixed, do not re-decide)
- Frozen VLM: `Qwen/Qwen2.5-VL-7B-Instruct`, 224x168 views (48 visual tokens each). Wrapper: `svs/vlm.py`.
- Candidate views: the 32 views per ARKitScenes scan in `data/arkit_manifest.jsonl` (FPS order, with camera poses), packed images
  in `$BASE/arkit_packed/<scan:05d>.npy`.
- **Test set:** VSI-Bench ARKitScenes subset = `data/svs/vsi_arkit.jsonl` (1,497 questions, 150 Validation-fold scenes). Never train on it.
- **Training questions:** ViCA-322K, ARKitScenes base files (`nkkbr/ViCA-322K`, `arkitscenes/base/*.json`, CC BY-NC 4.0), converted by
  `scripts/svs_vica.py` into our format (about 34k questions, 5 types, about 4,500 training-fold scans, split by scan).
  Verified 2026-11-27: zero scene overlap with the 150 VSI-Bench test scenes; all its scenes are in the ARKitScenes Training fold.
  Backup/extension: VSI-590K (`nyu-visionx/VSI-590K`, Apache-2.0, ICLR'26; ARKitScenes part: 57,816 questions on 2,899 training scenes, also zero overlap).
- In-scope question types (the teacher answers these above chance): object_counting, object_size_estimation, object_abs_distance,
  object_rel_distance, room_size_estimation. Left/right direction types are at chance for this VLM even with 32 views; leave them out of training.
- Metrics (VSI-Bench protocol): multiple-choice accuracy for rel_distance; mean relative accuracy (MRA) for numeric answers, generated open-ended.

## Reference numbers already measured (step 0; Qwen2.5-VL-7B, VSI-Bench ARKitScenes, mean over question types)
| views | uniform in time | FPS (spread out) | random |
|---|---|---|---|
| 1 | 0.213 | 0.200 | 0.214 |
| 2 | 0.254 | 0.233 | 0.240 |
| 4 | 0.290 | 0.269 | 0.277 |
| 8 | 0.351 | 0.327 | 0.322 |
| 16 | 0.347 | 0.358 | 0.349 |
| 32 | 0.368 | | |
Headroom is at K<=4 (counting, room size, object size). Per-question results are in `runs/svs/step0_up1/*.jsonl` on the HPC.

## Preliminary result that changes the bar (2026-11-27, first student, noisy labels, 1 seed, all 8 VSI types, 1,497 questions)
Query-awareness alone already beats uniform: SigLIP top-K (question-image similarity, no training) scores 0.327 / 0.335 / 0.351 at K=2/4/8 vs uniform 0.254 / 0.290 / 0.351,
and relevance+diversity (MMR) 0.333 / 0.339 / 0.356. **So "beats uniform" is not a result; the baselines to beat are SigLIP top-K and MMR.**
The first trained selectors (made from noisy random-subset labels) gave: per-view student 0.333 / 0.355 / 0.381 at K=2/4/8, set student 0.309 / 0.351 / 0.368,
vs 0.368 for all 32 views, i.e. 8 selected views matched or exceeded all 32. The adaptive-K head collapsed to about 1 view (0.29), so "how many" is still unsolved.
These differences (0.02-0.03) are near the noise of one seed on about 1.5k questions: confirm with several seeds / bootstrap confidence intervals before claiming anything.

## Success criteria (decide pass/fail against these, on VSI-Bench; use >= 3 seeds or bootstrap CIs)
1. **Fixed budget:** at K=4 and K=8 the selector beats the best of {SigLIP top-K, MMR} by >= 0.02 mean score on the in-scope types, outside the confidence interval.
2. **Adaptive budget (the headline):** with the learned "how many" head, average views <= 6 while the score stays within 0.01 of uniform K=16 (0.347)
   or of the best fixed-K selector at K=8; the head must not collapse to a constant.
3. Report per question type, and a score-vs-average-views curve with all baselines.
- If the selector cannot beat uniform at K=4 on the validation split after the label fixes below, stop and report that as a negative result
  with the diagnosis; do not keep tuning.

## Hard-won constraints on the teacher labels
- **Do not** label each question with ~24 random view subsets. We tried it: the per-view effect estimated from two halves of the same
  question's subsets agreed only 0.135 (Spearman 0.16 for the student on held-out questions), so the labels are very noisy. The student still
  helped on the end task (see above), probably because question-view matching was learned from the question types, but cleaner labels should do better.
- Copy what worked in accepted papers: Frame-Voyager compares **whole view sets from a small candidate pool** (pairwise ranking loss,
  filters out questions whose sets barely differ in loss); FrameOracle uses **leave-one-out loss change** per view and trains the "how many" head from the
  loss-vs-k curve with a penalty on k (`k* = argmin zscore(loss(k)) + lambda*k`).
- Throughput measured: about 7.7 VLM forward passes/s per A100 (batch 16, 1-12 views). Budget the labels before launching: forward passes = questions x sets per question.
  Run a 200-question pilot and check that the label quality (split-half agreement, or held-out ranking agreement) is far above 0.135 first.
- Numeric ViCA questions have no options, so the converter generates 4 options for the teacher; evaluation on VSI-Bench stays open-ended.

## What exists (reuse, do not rewrite)
`svs/` package: `qa.py` (question templates), `vlm.py` (Qwen wrapper + CPU fake), `model.py` (set-value student, pointwise student, greedy selection,
datamodel fit), `select.py` (baselines), `data.py`, `metrics.py`. Scripts: `svs_make_questions.py`, `svs_vsi.py`, `svs_vica.py` (new), `svs_extract_siglip.py`,
`svs_teacher_label.py` (random-subset labels; to be replaced), `svs_train_selector.py`, `svs_eval.py` (all methods x K). Slurm: `slurm/svs_*.sbatch`, `slurm/run_exp2.sh`.
Tests: `python -m pytest tests -q` (30 pass; CPU-only).

## Next steps, in order
1. HPC: download the 5 ViCA ARKitScenes base JSON files to `$BASE/vica_arkit/` (curl from Hugging Face), run `scripts/svs_vica.py`
   -> `data/svs/vica_questions.jsonl`. Check the printed per-type counts.
2. Add the new questions to the SigLIP text features (`svs_extract_siglip.py --skip-images --questions data/svs/vica_questions.jsonl data/svs/vsi_arkit.jsonl`).
3. Write the teacher-label v2 script (small pool + whole-set comparison + leave-one-out), pilot on 200 questions, check label quality, then run at scale.
   Write the design and the pilot numbers into `EXP2.md` before the big run.
4. Train the student (ranking loss on set comparisons + "how many" head), evaluate with `svs_eval.py` against all baselines on VSI-Bench.
5. Write results into `EXP2.md`; commit; keep going until the success criteria are decided.

## Working rules
- Branch `vin/exp2-view-selection`. Commit as the user, **no `Co-Authored-By: Claude` line** (user's request).
- The GitHub repo is private to the cluster: update the HPC checkout by uploading a `git bundle` through a Jupyter session (see memory `hpc-setup`).
- Jupyter sessions on the cluster die early; poll jobs through the portal (`/pun/sys/dashboard/activejobs.json`) and read logs via the files API.
- Keep answers to the user short; challenge flawed reasoning; no heavy visuals.
