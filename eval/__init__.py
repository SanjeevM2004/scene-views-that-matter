"""Training and model-agnostic evaluation of scene models (any models.SceneModel). See eval/README.md.

  probe     the fixed readout and occupancy probe shared by every model
  evaluate  full-room evaluation for k = 1..100 views: model R(k), control B(k), oracle G(k), counting O(k)
  train_*   training scripts (train_fuse = ours + controlled mixers; train_faithful = conventional baselines)
"""
