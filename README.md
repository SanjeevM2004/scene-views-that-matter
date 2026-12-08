# scene-views-that-matter
How Many Views Truly Matter? Learning Effective Scene Representations from Sparse Observations

[Run the question-conditioning study](QUESTION_CONDITIONING.md) to compare question-aware frame selection and scene aggregation across five spatial QA tasks.

[Run the geometric coverage experiments](QUESTION_CONDITIONING.md#which-conditioning-weight-works-at-different-levels-of-geometric-coverage) to test whether the best aggregation weight changes with surface overlap or the amount of observed surface at each frame budget.

[Measure how many views each question needs](MIN_VIEWS.md): oracle minimum K per question and stopping-rule baselines (type lookup, answer agreement, VLM confidence, depth coverage) with the frozen VLM.
