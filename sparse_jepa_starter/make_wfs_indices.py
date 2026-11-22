"""For 16-candidate experiments: CLIP query relevance -> official WFS-SB -> K=4/6/8."""
import argparse
import json
import sys
from pathlib import Path
import numpy as np
import torch
from transformers import CLIPModel, CLIPProcessor
from video_data import decode_16, list_videos


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--videos', required=True)
    p.add_argument('--queries', required=True, help='JSON object: video stem -> text query')
    p.add_argument('--wfs-repo', required=True, help='Path to cloned MAC-AutoML/WFS-SB')
    p.add_argument('--output', default='wfs_indices.json')
    p.add_argument('--max-videos', type=int, default=0)
    p.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    args = p.parse_args()

    sys.path.insert(0, str(Path(args.wfs_repo).resolve()))
    from wfs.core import WFS, WFSConfig, compute_dwt_level, compute_min_peak_distance

    queries = json.loads(Path(args.queries).read_text())
    paths = list_videos(args.videos, args.max_videos)
    missing = [x.stem for x in paths if x.stem not in queries]
    if missing:
        raise ValueError(f'Missing queries for: {missing[:10]}')

    checkpoint = 'openai/clip-vit-base-patch32'
    processor = CLIPProcessor.from_pretrained(checkpoint)
    model = CLIPModel.from_pretrained(checkpoint).to(args.device).eval()
    selector = WFS(WFSConfig(w_duration=.4, w_mean=.2, w_max=.3, w_var=.1,
                             strictness_factor=1.2, lambda_param=.5))
    results = {}
    for path in paths:
        frames = decode_16(path)
        inputs = processor(text=[queries[path.stem]], images=frames,
                           return_tensors='pt', truncation=True, padding=True)
        inputs = {k: v.to(args.device) for k, v in inputs.items()}
        with torch.no_grad():
            out = model(**inputs)
            scores = torch.sigmoid(out.logits_per_image[:, 0]).float().cpu().numpy()
            image_feats = out.image_embeds.float().cpu().numpy()
        results[path.stem] = {}
        for k in (4, 6, 8):
            selected = selector.select_keyframes(
                relevance_scores=np.asarray(scores), num_frames=k,
                dwt_level=compute_dwt_level(16),
                min_peak_distance=compute_min_peak_distance(16),
                features=image_feats)
            if len(selected) != k or len(set(selected)) != k:
                raise RuntimeError(f'WFS failed to output K={k} for {path.stem}: {selected}')
            results[path.stem][str(k)] = [int(i) for i in selected]
        print(path.name, results[path.stem], flush=True)
    Path(args.output).write_text(json.dumps(results, indent=2))
    print(f'Saved {args.output}')


if __name__ == '__main__':
    main()
