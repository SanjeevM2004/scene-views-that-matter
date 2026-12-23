"""Minimal 16-frame video loader. For prototyping; pre-cache for larger datasets."""
import json
from pathlib import Path
import cv2
import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms as T

TRANSFORM = T.Compose([
    T.Resize(256, interpolation=T.InterpolationMode.BICUBIC),
    T.CenterCrop(224),
    T.ToTensor(),
    T.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
])


def list_videos(root: str, max_videos: int = 0):
    root = Path(root)
    videos = sorted(p for p in root.rglob('*') if p.suffix.lower() in {'.mp4', '.mov', '.mkv', '.avi'})
    if max_videos > 0:
        videos = videos[:max_videos]
    if not videos:
        raise FileNotFoundError(f"No video files found under {root}")
    return videos


def decode_16(path: Path):
    # Sequential decode: CAP_PROP_FRAME_COUNT overestimates for many AVIs (e.g. HMDB51)
    # and seeking is inexact, so space the 16 samples over frames that actually decode.
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open {path}")
    frames = []
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frames.append(frame)
    finally:
        cap.release()
    if len(frames) < 16:
        raise RuntimeError(f"Only {len(frames)} decodable frames in {path}")
    src_indices = np.linspace(0, len(frames) - 1, 16).round().astype(int).tolist()
    return [Image.fromarray(cv2.cvtColor(frames[i], cv2.COLOR_BGR2RGB)) for i in src_indices]


def uniform_indices(k, t=16):
    if not (1 <= k <= t):
        raise ValueError(f"K must be between 1 and {t}")
    return np.linspace(0, t - 1, k).round().astype(int).tolist()


class VideoDataset(Dataset):
    def __init__(self, videos_dir, k, selection_json=None, max_videos=0):
        self.paths = list_videos(videos_dir, max_videos)
        self.k = k
        self.selected = None
        if selection_json:
            self.selected = json.loads(Path(selection_json).read_text())
            for path in self.paths:
                if path.stem not in self.selected or str(k) not in self.selected[path.stem]:
                    raise ValueError(f"Selection missing for {path.stem}, K={k}")

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        path = self.paths[index]
        frames = decode_16(path)
        tensor = torch.stack([TRANSFORM(im) for im in frames])
        obs_indices = (self.selected[path.stem][str(self.k)] if self.selected
                       else uniform_indices(self.k))
        if len(obs_indices) != self.k or len(set(obs_indices)) != self.k or not all(0 <= i < 16 for i in obs_indices):
            raise ValueError(f"Invalid K={self.k} selection for {path.stem}: {obs_indices}")
        return tensor, torch.tensor(obs_indices, dtype=torch.long)
