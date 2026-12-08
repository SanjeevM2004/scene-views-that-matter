# How many views does each question need?

`GOAL.md` names one gap as the contribution: no prior work predicts *how many* views a question needs.
This analysis measures that directly with the frozen VLM (Qwen2.5-VL-7B), before any "how many" head is trained:

1. **Oracle K\*.** For each question and selector, K\* is the smallest K on the ladder whose score is within `eps` of the
   score with all 32 views. The distribution of K\* by question type says whether "how many" depends on the
   question at all. The oracle accuracy-vs-views curve is the ceiling for any adaptive method. The per-question
   K\* file is the training label for a learned head (FrameOracle-style).
2. **Stopping-rule baselines.** A learned head has to beat these. Each one picks a rung of the ladder for each question:
   | rule | uses | cost |
   |---|---|---|
   | fixed K | nothing | K views, 1 VLM call |
   | `type_k` | question type → smallest K within a margin of that type's best (fit on other rooms) | 1 call |
   | `agreement` | stop when the answer at K equals the answer at the previous K (numeric: within `tol`) | one call per rung visited |
   | `confidence` | stop when max option probability (MC) or exp(mean token log-prob) (numeric) passes a threshold | one call per rung visited |
   | `coverage` | stop when the views see ≥ τ of the surface voxels all 32 views see (ARKit depth; question-agnostic) | 1 call |

   `type_k` is the floor for "question-aware how many": if a learned head can't beat a lookup table on question type,
   it learned nothing beyond the type. `coverage` is Spatial-MLLM's space-aware idea applied as a stopping rule.
3. **Fair comparison at a budget.** For a target average budget B (default 2, 4, 6 views), each rule's threshold is chosen
   on half the scans (best score with mean views ≤ B) and applied to the other half, and vice versa (2-fold cross-fitting by scan).
   The result is compared with the fixed-K curve *at the same realized mean views* (random mix of the two neighbouring K),
   with a 95% scan-bootstrap interval on the paired difference. Scores are the VSI-style mean over question types.

Success criterion 2 in `GOAL.md` (≤ 6 views on average, within 0.01 of uniform K=16) can be read off the `6` budget row.

## Run on HPC

The ladder needs the VLM (GPU). Nested selectors (first K of one ranking: `siglip_mmr`, `siglip_topk`, `fps`, `random`)
are the natural fit for sequential stopping; `uniform_time` re-spaces views at each K and is included as the strongest
question-agnostic fixed-K baseline.

```sh
cd /scratch/$USER/scene-views-that-matter
sbatch slurm/svs_06_ladder.sbatch          # 6 array tasks: all-32 reference + 5 selectors, K = 1 2 4 8 16
```

Each task writes `runs/svs/ladder/<method>/<method>_K<k>.jsonl`; resubmitting skips finished files. Records now include
`scan`, all option log-probs (`logp`) for multiple choice and `gen_logp` for numeric answers. Older `svs_eval` runs work
too, but without the confidence rule, and their folds fall back to question IDs, so rerun them.

Then, on a CPU node (seconds; `--root` adds the depth-coverage rule and reads raw ARKitScenes depth):

```sh
source slurm/env.sh
run python scripts/svs_min_views.py runs/svs/ladder \
    --methods siglip_mmr siglip_topk uniform_time fps random \
    --types object_counting object_size_estimation object_abs_distance object_rel_distance room_size_estimation \
    --root $DATA/3dod --out runs/svs/min_views
```

## Read the results

`runs/svs/min_views/<method>.json`:
- `fixed`: score per K. `oracle`: views and score of the K\* policy (per `eps`).
- `kstar_by_type`: median and distribution of K\* per type. Wide, type-dependent K\* means "how many" is learnable;
  the same K\* for every type means a fixed budget is enough.
- `curves.<rule>.pareto`: score vs mean views over the threshold grid (in-sample thresholds; use for plots).
- `matched_budget.<B>.<rule>`: cross-fitted score, mean views, VLM calls, `gain_vs_fixed` and `gain_ci95`.
  Sequential rules (`agreement`, `confidence`) show views *shown* in the final call; `mean_vlm_calls` and
  `mean_views_processed` give their real cost.

`<method>_kstar.jsonl` holds per-question K\* (for each `eps`) and the score at every K: labels for a learned head.

Code: `svs/min_views.py` (analysis), `scripts/svs_min_views.py` (CLI), `tests/test_min_views.py`.
