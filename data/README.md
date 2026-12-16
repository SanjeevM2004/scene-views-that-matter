# `data/`: getting the data

**Full guide: [`data.md`](data.md)** (dataset, split, download, room-pack format, pitfalls).

| File | What it does |
|---|---|
| [`prepare_paper_data.py`](prepare_paper_data.py) | one command: download + pack exactly the paper's 235 rooms from `splits.json` |
| [`download_arkitscenes.py`](download_arkitscenes.py) | downloads ARKitScenes 3DOD videos with a space-wise split (stdlib only, resumable) |
| [`build_room_packs.py`](build_room_packs.py) | turns each video into a ~33 MB room pack: 100-frame greedy pool, poses, voxel labels |
| [`splits.json`](splits.json) | video ids of the 200 train / 20 test / 15 new rooms |
| [`manifests/arkitscenes_3dod.csv`](manifests/arkitscenes_3dod.csv) | per-video metadata (visit, split, `sky_direction`) written by the downloader |

```bash
python data/prepare_paper_data.py --delete_raw
```

Created locally and never committed: `raw/` (downloaded videos) and `processed/packs/` (room packs).
