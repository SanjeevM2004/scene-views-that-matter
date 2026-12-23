# Predictor test: HMDB51 split 1, frozen facebook/dinov2-base CLS, K=4 idx=[0, 5, 10, 15]

train clips=3570, test clips=1530, seeds=[0, 1, 2], probe steps=2000

## Downstream top-1 (%) on test split

| input | 10% labels | 100% labels |
|---|---|---|
| Teacher-16 | 54.0 ± 0.9 | 66.6 ± 0.4 |
| Student-4 | 52.1 ± 0.8 | 64.7 ± 0.8 |
| Interp-16 | 52.3 ± 0.7 | 64.1 ± 0.6 |
| Predictor-16 (uniform) | 52.6 ± 0.9 | 64.1 ± 0.6 |
| Predictor-16 (random) | 52.8 ± 0.5 | 63.7 ± 0.2 |
| Predictor-16 (random_res) | 52.4 ± 0.6 | 63.8 ± 0.6 |
| Predictor-16 (random_res_nontest) | 52.4 ± 0.6 | 64.0 ± 0.4 |
| Student-4 mean-pool linear | 50.0 ± 0.5 | 60.7 ± 0.4 |
| Teacher-16 mean-pool linear | 51.1 ± 1.0 | 62.9 ± 0.5 |

## Masked-slot cosine to teacher (test split, LN space)

| method | cosine |
|---|---|
| linear interp | 0.8936 |
| nearest copy | 0.8700 |
| Predictor-16 (uniform) | 0.8544 |
| Predictor-16 (random) | 0.8499 |
| Predictor-16 (random_res) | 0.8958 |
| Predictor-16 (random_res_nontest) | 0.8965 |

## Decision rule (fixed before running)

- 10% labels: headroom Teacher-16 − Student-4 = +1.9 pts (< 2: dataset cannot separate methods)
  - Predictor-16 (uniform): +0.5 vs Student-4, +0.3 vs Interp-16 (probe std 0.9)
  - Predictor-16 (random): +0.7 vs Student-4, +0.5 vs Interp-16 (probe std 0.5)
  - Predictor-16 (random_res): +0.3 vs Student-4, +0.1 vs Interp-16 (probe std 0.6)
  - Predictor-16 (random_res_nontest): +0.3 vs Student-4, +0.0 vs Interp-16 (probe std 0.6)
- 100% labels: headroom Teacher-16 − Student-4 = +1.9 pts (< 2: dataset cannot separate methods)
  - Predictor-16 (uniform): -0.6 vs Student-4, +0.0 vs Interp-16 (probe std 0.6)
  - Predictor-16 (random): -1.0 vs Student-4, -0.4 vs Interp-16 (probe std 0.2)
  - Predictor-16 (random_res): -0.9 vs Student-4, -0.3 vs Interp-16 (probe std 0.6)
  - Predictor-16 (random_res_nontest): -0.7 vs Student-4, -0.1 vs Interp-16 (probe std 0.4)

## Reading (written after the run)

- **Headroom gate fails narrowly.** 16 frames beat the 4 uniform frames by only 1.9 points at both label budgets. On HMDB51 with frozen DINOv2 CLS tokens, most of the label signal is already in the 4 frames, so there is very little for any predictor to recover.
- **The predictor doesn't recover even that.** At 10% labels the best variant gains +0.3 to +0.7 over Student-4, inside one probe std. Interpolation gets +0.2 for free. At 100% labels every predictor is 0.6 to 1.0 points *worse* than probing the 4 real tokens.
- **The predictor doesn't beat interpolation on latent prediction either.** The plain predictor (0.854) loses to linear interpolation (0.894). The residual predictor that starts from interpolation adds only +0.002 to +0.003, even when trained on 5,236 unlabeled clips.
- Neither pre-registered outcome fired: "supported" needed a gain > 2 std over both baselines, and "rejected" needed ≤ 0 at both budgets. The result is a null: no detectable downstream value from the predictor on this setup.
- This is what the data-processing argument predicts for a frozen student. The predicted 12 tokens are a function of the 4 observed ones, so they can only help through regularisation or unlabeled data, and here they do neither.

What this does **not** test: a trainable student encoder (`--train-student-backbone`), a temporally hard dataset where 16 ≫ 4 (e.g. SSv2), or a smarter frame selector than uniform.
