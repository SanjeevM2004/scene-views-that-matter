"""Shared building blocks for data preparation, analysis, training and evaluation.

  paths      project folders (raw data, room packs, results, manifest)
  arkit      ARKitScenes readers: poses, intrinsics, meshes, 3D boxes, sky direction
  geometry   camera projection and the depth-based visibility (occlusion) test
  voxels     voxel keys and free-space carving
  selection  frame x voxel incidence, greedy view selection, baselines, coverage curves
  objects    object-level visibility (share of an object's voxels seen), used by analysis/
  object_eval  object-level evaluation: objects found (visible / hidden, precision-guarded), object AUC
  metrics    bits, F-score, average precision, k*
  rays       per-patch camera rays (direction, centre, Pluecker moment)       [temporary training code]
  losses     InfoNCE and keep loss                                             [temporary training code]
  dataset    FrameDataset / RoomDataset loaders                                [temporary training code]
  room       a room pack loaded as tensors, and the k-view input (Views) given to models
  features   run a model's frozen encoder on a pack's frames and cache the tokens
  plotting   figure layout and drawing helpers (frustums, boxes, overhead maps)
"""
