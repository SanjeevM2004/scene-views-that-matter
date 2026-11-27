# Experiment 2: question-aware view selection distilled from a VLM teacher (svs)

**Claim to test.** A small selector, trained to imitate how much a frozen VLM's
answer confidence depends on *which set* of views it sees, picks K≈4 views of an
ARKitScenes room that answer spatial questions about as well as 16–32 views,
and better than relevance-only selection (SigLIP top-K, MMR) at the same K.

Closest prior work: cdViews (ICML 2025, trained per-view selector + view NMS),
CoV, ViewMind3D, KeyVT, MemTree3D (mostly training-free). Our differences:
(1) labels come from the teacher's answer probability on random view *subsets*
(a datamodel), not per-view relevance; (2) the student scores *sets*, so it can
learn complementarity (counting, distances need several views); (3) camera poses
are an input; (4) an adaptive-K stop rule. If cdViews' annotator already uses
answer-based labels, (1) is weaker — check their code before writing claims.

## Pipeline (package `svs/`, scripts `scripts/svs_*.py`, jobs `slurm/svs_*`)
| step | script | node | what |
|---|---|---|---|
| 1 | `svs_make_questions.py` | CPU | VSI-style templated MC questions from ARKitScenes boxes (counting, size, abs distance, relative distance, relative direction); per-view object visibility |
| 2 | `svs_vsi.py` | CPU | VSI-Bench → ARKitScenes subset mapped to manifest scans (drops appearance-order / route-plan: our 32 views are not a time-ordered video) |
| 3 | `svs_eval.py` (step 0) | A100 | **headroom check**: Qwen2.5-VL-7B on VSI ARKit questions, uniform / FPS / random views at K = 1,2,4,8,16,32 |
| 4 | `svs_extract_siglip.py` | A100 | SigLIP image features per view + text features per question |
| 5 | `svs_teacher_label.py` | A100 | teacher log p(correct option) on M random subsets per training question (sharded, resumable) |
| 6 | `svs_train_selector.py` | A100 (small) | set-value student f(q, S) and pointwise ablation |
| 7 | `svs_eval.py` | A100 | all methods × K on VSI ARKit + templated test questions |

## Design decisions
- **Candidates:** the 32 FPS views per scan already in `data/arkit_manifest.jsonl`, images from `arkit_packed` (upright, 224×168). Qwen2.5-VL gives 8×6 = 48 visual tokens per view at this size; `--upscale 2` gives 192.
- **Teacher signal:** every training question is multiple choice, so one prefill per subset gives log p(correct letter) restricted to the option letters. No generation.
- **Subsets:** M=24 per question, sizes drawn from {1,2,3,4,6,8,12}, plus the full 32-view set. A ridge datamodel y ≈ b + Σ w_i 1[i∈S] gives per-view weights for the pointwise ablation.
- **Student:** tokens = [question] + 32 candidate views (SigLIP pooled + 2×2 grid, pose code in a frame built from all 32 candidates, membership embedding in/out of S) → 4-layer transformer → predicted y(S). Loss: MSE + within-question listwise ranking. Selection: greedy add the view with the highest predicted y. Adaptive K: stop when f(S) ≥ f(all) − δ.
- **Baselines:** uniform-in-time, FPS order (coverage), random, SigLIP top-K, SigLIP MMR (relevance + diversity), GT-box coverage greedy (privileged), teacher-datamodel top-K (upper bound, test only), all 32.
- **Metrics:** VSI protocol: MC accuracy; mean relative accuracy (MRA, thresholds 0.50…0.95) for numeric answers, which the VLM generates. Report per question type and accuracy vs average views.

## Known gaps / risks
- VSI room-size questions have no training counterpart (3DOD has no room mesh); reported separately.
- VSI phrasing is matched by hand; `svs_vsi.py` prints examples per type to compare.
- Frustum visibility ignores occlusion (affects only the GT-coverage baseline and stats).
- **Kill criterion (step 0):** if uniform K=4 is within ~3 points of K=32 overall *and* on the spatial types, there is no headroom; stop and rethink before spending teacher hours.

## Budget (estimates, unverified)
step 0 ≈ 0.5 A100 h; SigLIP ≈ 0.3 h; teacher ≈ 3 h for 12k questions × 25 subsets; train < 0.5 h; eval ≈ 1.5 h.

## Run order on HPC (OOD terminal, repo on scratch)
```
cd /scratch/$USER/scene-views-that-matter && git fetch && git checkout vin/exp2-view-selection
# CPU session: pip extras, questions, VSI mapping; then submits step 0 + SigLIP
bash slurm/run_exp2.sh 2>&1 | tee /scratch/$USER/run_exp2.log
# check step 0 (runs/svs/step0_up1/summary.json, also printed in slurm-svs-step0-*.out), then:
sbatch --array=0-3 --export=ALL,N_SHARDS=4 slurm/svs_03_teacher.sbatch
sbatch --array=0 --export=ALL,N_SHARDS=1,SPLITS=test,LIMIT=1500,OUT=data/svs/teacher_test slurm/svs_03_teacher.sbatch
sbatch --dependency=afterok:<teacher job> --export=ALL,SEED=0 slurm/svs_04_train.sbatch
sbatch --dependency=afterok:<train job> --export=ALL,QSET=vsi,SEED=0 slurm/svs_05_eval.sbatch
sbatch --dependency=afterok:<train job> --export=ALL,QSET=test,SEED=0 slurm/svs_05_eval.sbatch
```
Before the teacher run, time it: the first log lines of `slurm-svs-teacher-*.out` print fwd/s and an ETA.

## Verified locally (CPU, no real data)
- `pytest tests` (27 pass): question geometry, MRA, datamodel recovery, a toy task where
  relevance top-2 fails (<20%) but the set model + greedy covers both needed items (>60%),
  and the fake-scan pipeline end to end (questions → teacher labels with a fake VLM → both
  students → every eval method).
- `QwenVL` on a tiny random Qwen2.5-VL (transformers 5.x): 48 visual tokens per 224×168 view,
  option letters are single tokens, scores unchanged by left padding, generate runs.
- `svs_extract_siglip.py` on a tiny random SigLIP; the so400m processor gives 384×384 inputs and
  1152-d image/text features (27×27 patches → 2×2 grid).
- Not verified: anything on real ARKitScenes/VSI-Bench data, the 7B model's speed and memory, and
  the VSI-Bench field names (`svs_vsi.py` prints the schema and fails loudly if they differ).

## Step 0 result (2026-11-27): headroom exists at K<=4 only
Qwen2.5-VL-7B, VSI-Bench ARKitScenes subset (1,497 questions, 150 scenes), 224x168 views, mean over the 8 question types
(MC accuracy; MRA for counting / size / abs-distance / room-size).

| K | uniform in time | FPS (spread out) | random |
|---|---|---|---|
| 1 | 0.213 | 0.200 | 0.214 |
| 2 | 0.254 | 0.233 | 0.240 |
| 4 | 0.290 | 0.269 | 0.277 |
| 8 | 0.351 | 0.327 | 0.322 |
| 16 | 0.347 | 0.358 | 0.349 |
| 32 | 0.368 | | |

- Gap uniform K=4 vs 32 views: 0.078 (kill criterion was ~0.03), so there is headroom. K=8 already recovers most of it, so the claim to test is **K=4 close to K=8**, not K=4 close to K=32.
- Almost all of the headroom is counting (K=4 0.087 vs K=32 0.352), room size (0.29 vs 0.45), size estimation (0.37 vs 0.51). abs_distance, rel_direction_easy and rel_direction_hard barely move with K; the teacher is near chance on easy/hard direction even with 32 views, so those types get no teacher labels.
- FPS spread-out views are *worse* than uniform-in-time at K<=8: coverage-only selection is not the answer.
- Teacher signal check (330 labelled questions): within-question std of log p(correct) is 1.48 for counting, 1.34 for rel_distance, 0.35-0.45 for size / abs distance / direction medium. Counting and rel_distance carry most of the training signal.

## Student training, seed 0 (2026-11-27): the student only learns "more views is better"
8,000 teacher-labelled train/val questions (1,600 per type x 5 types; 24 random subsets + the full set each).
Within-question Spearman between predicted and teacher log p(correct) on 783 val questions:
set model best 0.162 (step 2500, then overfits: val loss rises from 4.53 to 5.00), pointwise model 0.088.

Diagnosis from the labels alone (computed over all 8,000 questions):
| type | subset size alone (Spearman) | per-question ridge datamodel, 18 subsets -> 6 held out |
|---|---|---|
| counting | 0.19 | 0.36 |
| abs distance | 0.19 | 0.33 |
| size | 0.11 | 0.34 |
| rel distance | 0.04 | 0.31 |
| rel direction medium | -0.01 | 0.35 |

- Split-half reliability of the per-view weights (fit on even vs odd subsets of the same question): **0.135**.
  With 24 subsets for 32 views, which view helps a question is mostly noise; the student cannot learn what the labels do not pin down.
- Per-view weights for different questions in the same room correlate 0.01-0.03, so there is no shared, question-independent "good view" signal either (bounded by the noise above).
- Next: (a) fewer questions with many more subsets each, or singleton (one view alone) teacher scores, which are deterministic; or
  (b) distil GT object visibility (the coverage_gt oracle) instead of the VLM teacher, if eval shows that oracle beats uniform at K=4.
