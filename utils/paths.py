"""Project folders. Every script imports these instead of building paths itself."""
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_3DOD = PROJECT_ROOT / "data" / "raw" / "arkitscenes" / "3dod"      # <split>/<video_id>/
MANIFEST = PROJECT_ROOT / "data" / "manifests" / "arkitscenes_3dod.csv"
PACKS = PROJECT_ROOT / "data" / "processed" / "packs"                  # <video_id>/pack.npz, rgb/, depth/
COVERAGE = PROJECT_ROOT / "data" / "processed" / "coverage"            # per-video coverage JSON
RESULTS = PROJECT_ROOT / "results"                                     # plots + summary tables
CHECKPOINTS = PROJECT_ROOT / "checkpoints"                                # <model>/model.pt (ours) + hf/ (pretrained downloads)
