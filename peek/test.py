
import numpy as np
from pathlib import Path
from tempfile import TemporaryDirectory
from PIL import Image
from decord import VideoReader, cpu

from peek.inference import (
    load_peek_pipeline,
    score_frame_paths,
    select_indices,
)

video_path = "datasets/videomme/data/N1cdUjctpG8.mp4"
vr = VideoReader(video_path, ctx=cpu(0))

# The exact same candidate pool as FrameSelect.
pool_ids = np.linspace(0, len(vr) - 1, 16, dtype=int)
frames16 = vr.get_batch(pool_ids.tolist()).asnumpy()

encoder, scorer, device = load_peek_pipeline(device="mps")

with TemporaryDirectory() as tmp:
    paths = []
    for i, frame in enumerate(frames16):
        p = Path(tmp) / f"{i:04d}.jpg"
        Image.fromarray(frame).save(p, quality=95)
        paths.append(p)

    scores, timings = score_frame_paths(
        paths,
        encoder=encoder,
        scorer=scorer,
        device=device,
    )

    for k in [4, 6, 8]:
        slots = np.array(
            select_indices(scores, k, mode="stratified_argmax")
        )
        print(f"K={k}")
        print("Pool positions:", slots.tolist())
        print("Original frame IDs:", pool_ids[slots].tolist())

