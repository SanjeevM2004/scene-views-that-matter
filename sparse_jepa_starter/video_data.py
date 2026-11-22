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
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open {path}")
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total <= 0:
        cap.release()
        raise RuntimeError(f"Unknown frame count for {path}")
    src_indices = np.linspace(0, total - 1, 16).round().astype(int).tolist()
    images = []
    try:
        for index in src_indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, index)
            ok, frame = cap.read()
            if not ok:
                raise RuntimeError(f"Could not decode frame {index} of {path}")
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            images.append(Image.fromarray(rgb))
    finally:
        cap.release()
    return images


def uniform_indices(k):
    if not (1 <= k <= 16):
        raise ValueError("K must be between 1 and 16")
    return np.linspace(0, 15, k).round().astype(int).tolist()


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
