# Seeing Behind the Frames

**Amortized Scene Completion from Sparse Posed Views with Depth-Distilled, Geometry-Prior Attention**

Sanjeev M · Vinay C · Sharanya GS · Ashish R

New York University · CSCI-GA 2271 Computer Vision · Fall 2026 · Agent Track

[Report (PDF)](report/main.pdf) · [LaTeX source](report/main.tex) · [Slides][slides] · [Proposal](CVProposal.pdf) · [Training and evaluation code][completion]

How much of a room can a model reconstruct from a handful of photos, including surfaces outside every input view? We study this question on ARKitScenes. The model uses RGB images and camera poses at inference time. During training, LiDAR depth and additional views teach it about hidden surfaces.

![One test room with 2, 5 and 20 input views. Green marks correctly predicted hidden surfaces, orange marks missed surfaces and pink marks false positives.](docs/scene-completion.png)

*The same room with 2, 5 and 20 input views. The two middle columns show how changing the training procedure affects VGGT. The last column shows our geometry-aware model.*

Across 20 test rooms with 10 input views, the training pipeline raised unseen-surface F1 from **0.165 to 0.564** for VGGT, **0.226 to 0.558** for CUT3R and **0.194 to 0.565** for Point3R, using true camera poses for the comparison. With training held fixed, changing the attention mechanism had a smaller effect. [See the full comparison](report/tables/main.tex).

## Which branch should I use?

Start on `main` for the report. For the experiments behind the paper, use the **scene completion** and **pose study** branches below. Each branch has its own files and setup instructions.

| Branch | Contents | Start here |
| --- | --- | --- |
| [`main`][main] | Current report, full LaTeX project, original proposal and this guide. | [Report files](report/) |
| [`research/3d-vision-depth-modeling`][completion] | **Scene completion.** ARKitScenes preparation, LiDAR depth distillation, geometry-aware attention, baseline training, evaluation and saved results. | [Experiment guide][experiments] · [Results][results] |
| [`vin/exp1-multiview-feature-prediction`][pose] | **Pose study.** Predict held-out DINOv2 features from posed views. Includes corrected visibility labels and three-seed counting, localisation and visibility probes. | [EXP1.md][pose-guide] |
| [`vin/exp1b`][pilot] | **Separate depth pilot.** Check pose and depth alignment, then predict held-out depth from frozen DINOv2 patches and camera rays. The probe showed no clear gain from extra views. | [EXP1B.md][pilot-guide] |
| [`vin/exp2-view-selection`][selector] | **Question-aware view selection.** Generate spatial questions, score view subsets with a vision-language model and train a selector. | [EXP2.md][selector-guide] |
| [`sharanya/question-conditioning`][conditioning] | **Question conditioning.** Test how the question affects frame selection and feature aggregation separately. | [Paired study][conditioning-guide] |
| [`sharanya/conditioning-by-coverage`][coverage] | **Coverage analysis.** Compare conditioning strength across levels of surface coverage and view redundancy. | [Coverage study][coverage-guide] |
| [`shr/question-aware-conditions-frames`][budgets] | **Adaptive view counts.** Combines the previous three QA branches and adds per-question view budgets and stopping rules. Start here for the combined QA code. | [MIN_VIEWS.md][budgets-guide] |
| [`addition/sparse-video`][video] | **Sparse video.** Select video frames and predict features for missing frames with a temporal transformer. Includes WFS-SB, PEEK and V-JEPA 2 resources. | [Sparse video prototype][video-guide] |
| [`archive/full-research-snapshot`][archive] | Earlier snapshot of the completion code, outputs, report and slide drafts, preserved for comparison. | [Snapshot contents][archive] |

## Reproduce the results

**Regenerate the five completion tables** from the saved statistics with Python 3.12. This check uses only the standard library and runs on a CPU without downloading ARKitScenes. The commands below put the research code in a separate directory so the report on `main` stays intact.

```bash
git clone --branch research/3d-vision-depth-modeling --single-branch https://github.com/SanjeevM2004/scene-views-that-matter.git scene-completion
cd scene-completion
python experiments/paper_tables.py
```

The script reads [summary statistics][stats] and [depth metrics][depth] and writes `report/tables/*.tex` on the research branch. The report on `main` adjusts the widths and font sizes of two appendix tables.

**Train and evaluate the models.** Follow the [data guide][data] for the room splits and the [reproduction guide][experiments] for training, baselines, evaluation and figures. Raw scans and model checkpoints are separate from the saved metrics. For the pose study, follow [EXP1.md][pose-guide], including its visibility-label correction.

## Build the report

On `main`, open [`report/main.tex`](report/main.tex) in a LaTeX editor or run the following from the repository root with [Tectonic](https://tectonic-typesetting.github.io/) installed.

```bash
cd report
tectonic main.tex
```

The build produces `report/main.pdf`. For Overleaf, upload the **contents** of [`report/`](report/) as a ZIP and select `main.tex` as the main document. The folder includes both bibliographies, the style files, figures, tables and [pose study](report/unseen_views/section.tex).

Appendix J uses [`report/agent-log.tex`](report/agent-log.tex). The older copy inside `unseen_views/` is unused. Appendix K lists individual and shared contributions in [`main.tex`](report/main.tex).

[main]: https://github.com/SanjeevM2004/scene-views-that-matter/tree/main
[completion]: https://github.com/SanjeevM2004/scene-views-that-matter/tree/research/3d-vision-depth-modeling
[experiments]: https://github.com/SanjeevM2004/scene-views-that-matter/blob/research/3d-vision-depth-modeling/experiments/README.md
[results]: https://github.com/SanjeevM2004/scene-views-that-matter/tree/research/3d-vision-depth-modeling/results
[slides]: https://github.com/SanjeevM2004/scene-views-that-matter/blob/research/3d-vision-depth-modeling/slides/presentation.pdf
[data]: https://github.com/SanjeevM2004/scene-views-that-matter/blob/research/3d-vision-depth-modeling/data/data.md
[stats]: https://github.com/SanjeevM2004/scene-views-that-matter/blob/research/3d-vision-depth-modeling/results/paper/stats.json
[depth]: https://github.com/SanjeevM2004/scene-views-that-matter/blob/research/3d-vision-depth-modeling/results/fair_eval/depth_eval.json
[pose]: https://github.com/SanjeevM2004/scene-views-that-matter/tree/vin/exp1-multiview-feature-prediction
[pose-guide]: https://github.com/SanjeevM2004/scene-views-that-matter/blob/vin/exp1-multiview-feature-prediction/EXP1.md
[pilot]: https://github.com/SanjeevM2004/scene-views-that-matter/tree/vin/exp1b
[pilot-guide]: https://github.com/SanjeevM2004/scene-views-that-matter/blob/vin/exp1b/EXP1B.md
[selector]: https://github.com/SanjeevM2004/scene-views-that-matter/tree/vin/exp2-view-selection
[selector-guide]: https://github.com/SanjeevM2004/scene-views-that-matter/blob/vin/exp2-view-selection/EXP2.md
[conditioning]: https://github.com/SanjeevM2004/scene-views-that-matter/tree/sharanya/question-conditioning
[conditioning-guide]: https://github.com/SanjeevM2004/scene-views-that-matter/blob/sharanya/question-conditioning/QUESTION_CONDITIONING.md
[coverage]: https://github.com/SanjeevM2004/scene-views-that-matter/tree/sharanya/conditioning-by-coverage
[coverage-guide]: https://github.com/SanjeevM2004/scene-views-that-matter/blob/sharanya/conditioning-by-coverage/QUESTION_CONDITIONING.md
[budgets]: https://github.com/SanjeevM2004/scene-views-that-matter/tree/shr/question-aware-conditions-frames
[budgets-guide]: https://github.com/SanjeevM2004/scene-views-that-matter/blob/shr/question-aware-conditions-frames/MIN_VIEWS.md
[video]: https://github.com/SanjeevM2004/scene-views-that-matter/tree/addition/sparse-video
[video-guide]: https://github.com/SanjeevM2004/scene-views-that-matter/blob/addition/sparse-video/sparse_jepa_starter/README.md
[archive]: https://github.com/SanjeevM2004/scene-views-that-matter/tree/archive/full-research-snapshot
