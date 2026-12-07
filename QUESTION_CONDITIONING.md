# Does question conditioning help 3D question answering?

This experiment asks where the question helps. One stage chooses the frames. A second stage decides which visual evidence to retain in eight scene tokens. The answer head always reads those tokens with the original question.

## Try it on a laptop

From the repository root, use a Python 3.11+ environment with NumPy and PyTorch 2.2+. The following command generates a tiny feature cache, trains a small model for each of three seeds, checks all 30 paired conditions, and writes the report. It runs offline on a CPU. Synthetic scores exercise the pipeline and have no interpretation as benchmark performance.

```sh
python -m conditioning.study --smoke --out runs/conditioning-demo
```

Add `--extended` to exercise the controls and alternative architectures. To run individual steps, use `python -m conditioning.run train --help` or `python -m conditioning.run eval --help`.

## Prepare real data

Use the 32-view ARKitScenes manifest and packed images from the team's existing pipeline. Each manifest line identifies one scan and lists its frames in stored farthest-point sampling (FPS) order. Packed file `00000.npy` corresponds to line zero. If starting from raw 3DOD, see [the ARKitScenes preparation pipeline](EXP1.md) for the download, manifest and pack-only steps. Use the same manifest order when reusing features. Supply physical room or location IDs in the manifest when available.

In an environment with PyTorch for your machine, install the repository dependencies. Run the following shell blocks in the same session. Set `PACK` to the existing directory of packed scans, and use the actual ARKitScenes release or snapshot identifier for your copy.

```sh
python -m pip install -r requirements.txt protobuf
MANIFEST=data/arkit_manifest.jsonl
PACK=/scratch/$USER/arkit_packed
STUDY=data/question-conditioning
FEATURES=$STUDY/siglip
VICA=2c443f51bbf401763972cb32b962aeb843ce56c1
VSI=3a6a1cf9ac54c403509b15260897cc6ddc41b408
MODEL=google/siglip-so400m-patch14-384
REV=9fdffc58afc957d1a03a25b10dba0329ab15c2a3
ARKIT_RELEASE=3DOD  # replace with your snapshot identifier if available
mkdir -p "$STUDY/vica"
for task in object_count object_size_estimation object_abs_distance object_relative_distance room_size; do
  curl -fL "https://huggingface.co/datasets/nkkbr/ViCA-322K/resolve/$VICA/arkitscenes/base/$task.json" \
    -o "$STUDY/vica/$task.json" || break
done
python scripts/svs_vica.py --manifest "$MANIFEST" --vica-dir "$STUDY/vica" \
  --open-numeric --per-scene-type 0 --out "$STUDY/vica.jsonl"
python scripts/svs_vsi.py --manifest "$MANIFEST" --revision "$VSI" --out "$STUDY/vsi.jsonl"
python -m conditioning.data --manifest "$MANIFEST" --vica "$STUDY/vica.jsonl" \
  --vsi "$STUDY/vsi.jsonl" --out "$STUDY" --revisions "ARKitScenes=$ARKIT_RELEASE ViCA=$VICA VSI=$VSI"
```

Inspect `audit.json` for the question, scan and room counts in each task and split. The converters print source records dropped before preparation. The study's `excluded.jsonl` lists additional exclusions. Numeric labels retain their source precision and use counts, centimeters, meters, or square meters. Numeric examples never include answer options. The option embeddings for relative distance use the same frozen text encoder as the questions.

Preparation reserves roughly 10% of ViCA room groups for validation and divides these groups between model selection and independent confirmation. VSI uses the official ARKitScenes Validation fold. When location metadata is missing, splitting and uncertainty estimation use scan IDs. This fallback limits claims about independence between repeat scans of the same physical room.

Extract frozen SigLIP features once on a GPU. This writes pooled image embeddings, four patch embeddings per image, and embeddings for question and option text.

```sh
python scripts/svs_extract_siglip.py --pack-dir "$PACK" --model "$MODEL" --revision "$REV" \
  --questions "$STUDY/texts.jsonl" --out "$FEATURES"
```

To reuse an existing verified image cache, create a **fresh** study feature directory, link its `img.npy` and `grid.npy` to the matching files for the same manifest and model revision, then run the extraction command with `--skip-images`. The question and option text files are newly generated in that directory.

## Run the study

```sh
python -m conditioning.study --data "$STUDY" --features "$FEATURES" \
  --manifest "$MANIFEST" --extractor "$MODEL@$REV" --device cuda \
  --out runs/question-conditioning
```

The primary run trains one shared checkpoint per seed (0, 1, 2). Each task-balanced batch independently randomizes each example's selector (FPS or MMR), frame count (2, 4 or 8), and guided weight (0, 0.25, 0.5, 0.75 or 1). AdamW uses learning rate 0.0003, weight decay 0.01 and batch size 64. Model selection averages the five tasks and all 30 settings. Training stops after three unimproved epochs or 20 total epochs. Repeating the same command resumes from the last saved epoch and reuses completed checkpoints.

The shared four-head attention layer returns two row-normalized summaries. Its learned queries produce the global summary. Adding a projected question to those queries produces the guided summary. Both use identical visual keys and values, and the queries have no residual path into the summary. Each selected frame contributes four SigLIP patches with grid and relative pose embeddings in 256 dimensions. Poses use the lowest selected manifest view index as the reference. Every budget takes a prefix of one selector ranking and sorts the resulting IDs before aggregation.

Numeric heads train on per-task standardized log targets. Evaluation inverts that transform and rounds counts. Relative distance scores the supplied choices with one shared function. All reports give equal weight to each of the five tasks.

## Read the results

Start with `runs/question-conditioning/report-score.json`. Differences are points on the 0–100 scale.

- **Does question-aware frame selection help?** Under `selection_effects`, read MMR minus FPS at the same frame count and aggregation weight. MMR combines relevance and visual diversity. The wrong-question selector control below more directly isolates the role of matching the question.
- **Does question-aware aggregation help on the same frames?** Under `endpoints`, read the change from weight 0 to 1 for each selector. A positive change favors guided aggregation.
- **Does one stage change the value of the other?** Under `contrasts`, the primary `I(4)` subtracts the FPS aggregation gain from the MMR aggregation gain at four views. Read both gains alongside the interaction. Two negative gains can still produce a positive interaction.
- **Does the answer depend on budget or task?** Read `I(8)-I(2)`, `task_interactions` and the five-weight `curves`. Each curve includes the fraction of valid endpoint predictions that changed. For continuous predictions even a small numerical change counts. Summary cosine similarity and minimum mixture norms are under `diagnostics_by_seed`.

The report includes paired 95% room-bootstrap intervals using 2,000 draws and lists each seed's interaction. All questions and conditions for a sampled room stay together. A replicate missing an entire task has an undefined five-task mean and is counted separately. Intervals describe room-sampling uncertainty.

The primary report uses the proposal's strict relative-error thresholds. The additional `report-vsi_score.json` reproduces the official benchmark's inclusive floating-point comparison. For a target of 10 and prediction of 15, the primary score is 0 and the official score is 0.1. The absolute scores apply to this five-task subset. [Official VSI-Bench scoring implementation](https://github.com/vision-x-nyu/thinking-in-space/blob/main/lmms_eval/tasks/vsibench/utils.py)

Per-question records are in `primary/seed*/predictions/test-true.jsonl`. They include question ID, scan and room, task, selected view IDs, question IDs used by both stages, frame count, output length, mixing weight, target, prediction, both scores and checkpoint hash. The prepared question file supplies the corresponding option strings and the manifest resolves view indices to image paths. Training metadata records input revisions and fingerprints, parameters, transforms and validation history.

## Controls and secondary analyses

Repeat the study command with `--extended` and the same output directory. It reuses the primary checkpoints and produces these comparisons.

- **Question swapping.** Sample another question of the same room and task for the selector only, then for guided aggregation only. The answer head always receives the original question. Compare the original score on the eligible subset with its paired intervention. Files in `interventions/` record eligibility and selection-change frequency. The wrong-room control takes both images and poses from another room in the same split.
- **Compression.** A 16-token model uses the same training budgets as the eight-token model. Evaluate at four and eight views. `compression16/seed*/predictions/paired.json` holds fixed-view comparisons. `matched-compression.json` compares four views/eight tokens against eight views/16 tokens, both at two input patches per output token.
- **Baselines.** Four-view models cover separately trained aggregation endpoints, question-only prediction, mean pooling (one output), direct attention (16 patches), and concatenation followed by projection (eight outputs). Each variant saves parameter counts and paired scores. The selector checks use uniform-in-time and SigLIP top-K. The all-32 check requires identical predictions across all four selectors.
- **Adaptive conditioning.** Fixed rules choose a global weight, one per selector and budget, or one per selector, budget and task on model-selection rooms. Ties favor the smaller weight. The adaptive extension runs when task-specific choices improve by at least one point on confirmation rooms for at least two of three seeds. Only the small gate is trained. Its inputs are the question, the mean global summary token, and log frame count. See `gate-decision.json`, `fixed-rules.json` and, when eligible, `adaptive/seed*/predictions/rules-comparison.json`.

For the optional depth diagnostic, point `--root` to raw ARKitScenes 3DOD with matching depth PNGs and intrinsics. This post-processing step uses the existing predictions.

```sh
python -m conditioning.coverage runs/question-conditioning/primary/seed*/predictions/test-true.jsonl \
  --manifest "$MANIFEST" --root "/scratch/$USER/arkitscenes/3dod" \
  --voxel-m 0.05 --out runs/question-conditioning/coverage.jsonl
```

The default voxel side is 5 cm and valid depth is greater than zero and at most 5 m. The diagnostic undoes the manifest's image rotation, back-projects depth into world coordinates and divides the union of occupied surface voxels by the sum of each view's occupied voxel count. A small ratio indicates repeated coverage. The report groups counting and object-size changes by ratio tertile at fixed selector, frame count and seed. It records how many endpoint pairs lacked usable depth.

## Which conditioning weight works at different levels of geometric coverage?

The parent study answers where to use the question and how its value changes across tasks and frame budgets. This branch adds a CPU analysis for the remaining comparison. At each selector and frame count, does geometric coverage help choose a better aggregation weight for the same question category?

Run the primary study once. Its saved predictions for the selection, confirmation and test splits supply all five weights. Supply raw ARKitScenes depth and intrinsics for scans in all three splits. From the repo root on HPC, run:

```sh
python -m conditioning.coverage_rules \
  --primary runs/question-conditioning/primary \
  --manifest data/arkit_manifest.jsonl \
  --root "/scratch/$USER/arkitscenes/3dod" \
  --out runs/question-conditioning/coverage-rules.json
```

1. **Measure coverage.** For each selected set, divide the distinct surface voxels by the sum of per-frame voxel counts. A small ratio means the views overlap. Multiplying the ratio by the frame count gives coverage in units of the average single view's surface area. At four frames this ranges from one for identical surfaces to four for disjoint surfaces. It is a geometric proxy for distinct views.
2. **Choose weights on selection rooms.** For each selector and budget, compute coverage tertiles from unique selected view sets with usable depth. For each task and seed, choose the best of the five weights within each band. Also choose one fixed weight using all depth-eligible selection questions for that task, selector, budget and seed. Both rules optimize mean question score. Ties favor the smaller weight. Empty selection bands inherit the fixed weight.
3. **Evaluate the frozen choices.** Apply the selection cutoffs and weights unchanged to confirmation and held-out test rooms. Both rules see the same questions. Every task, selector and budget reports total and depth-eligible counts, plus question and room counts for each observed band. Missing depth excludes the entire five-weight comparison. A task with no usable selection data has no fitted rule.
4. **Read the report.** `rules` gives the selected weights and their sample sizes. `evaluations` gives the five-weight score curve and the paired gain over the fixed rule in each band. `five_task_gains` gives the gain in points averaged equally across the five tasks and across seeds, with a paired room-bootstrap interval. A null gain means at least one task lacked eligible paired scores. Small bands and near-ties can make a selected weight unstable.

Use the primary report's four-frame interaction to study whether question-aware selection reduces the need for guided aggregation. Use the coverage report to study whether conditioning strength varies with *observed surface redundancy* at a fixed frame count. Coverage is measured on the selected views, so this comparison is observational. Depth enters the analysis after the model has made its predictions.

For a second comparison, add `--geometry distinct-voxels` and change `--out` to `runs/question-conditioning/coverage-extent-rules.json`. This fits weights using the **absolute count of distinct occupied surface voxels** at the same voxel size. The default `distinct-ratio` measures redundancy. The two analyses can differ because two frame sets can have the same overlap fraction while observing surfaces of very different sizes. Read them as separate comparisons; neither controls for the other.
