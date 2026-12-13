"""Evaluation (and, later, training) of scene models. Model-agnostic: works with any models.SceneModel.

  probe     the occupancy probe (common readout) and how it is fitted
  evaluate  the common evaluation pipeline: O(k) vs. R(k) for k = 0..100, metrics + plot
  compare   overlay several evaluated models on one figure
"""
