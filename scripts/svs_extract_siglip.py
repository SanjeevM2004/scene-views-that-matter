"""SigLIP image features for every candidate view + text features for every question (GPU).

  python scripts/svs_extract_siglip.py --pack-dir $BASE/arkit_packed --n-scans 5035 \
      --questions data/svs/questions.jsonl data/svs/vsi_arkit.jsonl --out data/svs/siglip

Writes img.npy [N,V,D] (pooled, L2-normalised), grid.npy [N,V,4,D] (2x2-pooled patch tokens),
txt.npy [Q,D] (L2-normalised) and txt_qids.json.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from svs.data import load_questions  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pack-dir", type=Path, required=True)
    ap.add_argument("--n-scans", type=int, default=0, help="0 = count files in --pack-dir")
    ap.add_argument("--questions", nargs="+", default=["data/svs/questions.jsonl", "data/svs/vsi_arkit.jsonl"])
    ap.add_argument("--out", type=Path, default=Path("data/svs/siglip"))
    ap.add_argument("--model", default="google/siglip-so400m-patch14-384")
    ap.add_argument("--revision", default=None, help="pin the SigLIP model and processor revision")
    ap.add_argument("--skip-images", action="store_true")
    args = ap.parse_args()

    from transformers import AutoModel, AutoProcessor
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = AutoModel.from_pretrained(args.model, revision=args.revision, torch_dtype=torch.float16 if dev.type == "cuda" else torch.float32).to(dev).eval()
    proc = AutoProcessor.from_pretrained(args.model, revision=args.revision)
    args.out.mkdir(parents=True, exist_ok=True)

    if not args.skip_images:
        n = args.n_scans or len(list(args.pack_dir.glob("[0-9]*.npy")))
        v = np.load(args.pack_dir / "00000.npy").shape[0]
        d = model.config.vision_config.hidden_size
        size = model.config.vision_config.image_size
        img = np.lib.format.open_memmap(args.out / "img.npy", "w+", np.float16, (n, v, d))
        grid = np.lib.format.open_memmap(args.out / "grid.npy", "w+", np.float16, (n, v, 4, d))
        with torch.no_grad():
            for i in range(n):
                arr = np.load(args.pack_dir / f"{i:05d}.npy")
                px = proc(images=list(arr), size={"height": size, "width": size},
                          return_tensors="pt")["pixel_values"].to(dev, model.dtype)
                out = model.vision_model(pixel_values=px)
                hs = out.last_hidden_state                          # [V, P, D]
                g = int(round(hs.shape[1] ** 0.5))
                pooled = F.adaptive_avg_pool2d(hs.float().transpose(1, 2).reshape(v, d, g, g), 2).flatten(2).transpose(1, 2)
                img[i] = F.normalize(out.pooler_output.float(), dim=-1).cpu().numpy()
                grid[i] = pooled.cpu().numpy()
                if i % 250 == 0:
                    print(f"images {i}/{n}", flush=True)
        img.flush()
        grid.flush()

    qs = load_questions(args.questions)
    qids, feats = [q["qid"] for q in qs], []
    with torch.no_grad():
        for b in range(0, len(qs), 256):
            tok = proc(text=[q["question"] for q in qs[b: b + 256]], padding="max_length", max_length=64,
                       truncation=True, return_tensors="pt").to(dev)
            t = model.get_text_features(input_ids=tok["input_ids"])
            t = t if torch.is_tensor(t) else t.pooler_output        # transformers v5 returns an output object
            feats.append(F.normalize(t.float(), dim=-1).cpu().numpy())
    np.save(args.out / "txt.npy", np.concatenate(feats).astype(np.float16))
    (args.out / "txt_qids.json").write_text(json.dumps(qids))
    print(f"saved {len(qids)} question embeddings to {args.out}")


if __name__ == "__main__":
    main()
