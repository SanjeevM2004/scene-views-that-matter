"""Frozen VLM wrapper: score MC option letters (teacher) and generate short answers (eval).

Both backends take "items": dicts with scan, views (list of view indices), prompt,
n_options, answer_idx, qid.

Views come from `arkit_packed/<scan:05d>.npy` (uint8 [32, H, W, 3], upright, 224x168),
written by scripts/extract_features.py --pack-only, indexed by manifest line.
"""
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from svs.qa import LETTERS


class PackedViews:
    def __init__(self, pack_dir, upscale: float = 1.0, cache: int = 64):
        self.dir, self.upscale, self.cache, self._c = Path(pack_dir), upscale, cache, {}

    def scan(self, scan: int) -> np.ndarray:
        if scan not in self._c:
            if len(self._c) >= self.cache:
                self._c.pop(next(iter(self._c)))
            self._c[scan] = np.load(self.dir / f"{scan:05d}.npy")
        return self._c[scan]

    def images(self, scan: int, views) -> list:
        arr = self.scan(scan)
        out = []
        for v in views:
            im = Image.fromarray(arr[v])
            if self.upscale != 1.0:
                w, h = im.size
                im = im.resize((int(round(w * self.upscale / 28)) * 28, int(round(h * self.upscale / 28)) * 28),
                               Image.BICUBIC)
            out.append(im)
        return out


class QwenVL:
    """Qwen2.5-VL via transformers (>= 4.49). Images are passed at their own size
    (multiples of 28 -> no resize; 224x168 = 48 visual tokens per view)."""

    def __init__(self, views: PackedViews, name="Qwen/Qwen2.5-VL-7B-Instruct", device="cuda",
                 dtype=torch.bfloat16, attn="sdpa"):
        from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
        self.views = views
        self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            name, torch_dtype=dtype, attn_implementation=attn).to(device).eval()
        self.proc = AutoProcessor.from_pretrained(name, min_pixels=28 * 28, max_pixels=1024 * 28 * 28)
        self.proc.tokenizer.padding_side = "left"
        self.device = device
        tok = self.proc.tokenizer
        self.letter_ids = [tok.encode(l, add_special_tokens=False)[0] for l in LETTERS]

    def _inputs(self, items):
        texts, images = [], []
        for it in items:
            ims = self.views.images(it["scan"], it["views"])
            content = [{"type": "image"} for _ in ims] + [{"type": "text", "text": it["prompt"]}]
            texts.append(self.proc.apply_chat_template([{"role": "user", "content": content}],
                                                       tokenize=False, add_generation_prompt=True))
            images.extend(ims)
        return self.proc(text=texts, images=images or None, return_tensors="pt", padding=True).to(self.device)

    @torch.no_grad()
    def option_logprobs(self, items):
        """-> list of [n_options] log-prob arrays over the option letters (first answer token,
        renormalised over that item's letters)."""
        logits = self.model(**self._inputs(items)).logits[:, -1].float()
        return [torch.log_softmax(logits[b, self.letter_ids[:it["n_options"]]], -1).cpu().numpy()
                for b, it in enumerate(items)]

    @torch.no_grad()
    def generate(self, items, max_new_tokens=16, return_scores=False):
        """-> decoded answers; with return_scores, also each answer's mean token log-prob
        (greedy decoding, padding after EOS excluded), a label-free confidence."""
        inp = self._inputs(items)
        out = self.model.generate(**inp, max_new_tokens=max_new_tokens, do_sample=False,
                                  return_dict_in_generate=True, output_scores=return_scores)
        new = out.sequences[:, inp["input_ids"].shape[1]:]
        texts = self.proc.batch_decode(new, skip_special_tokens=True)
        if not return_scores:
            return texts
        logp = self.model.compute_transition_scores(out.sequences, out.scores, normalize_logits=True).float()
        pad = self.proc.tokenizer.pad_token_id
        keep = (new != pad) if pad is not None else torch.ones_like(new, dtype=torch.bool)
        mean = (logp.masked_fill(~keep, 0).sum(1) / keep.sum(1).clamp(min=1)).cpu().numpy()
        return texts, [float(m) for m in mean]


class FakeVLM:
    """CPU stand-in for tests: confidence in the right letter grows with the number of
    'useful' views present in the item. Useful views are 3 views derived from the qid, so
    separate processes (teacher labelling, eval) agree."""

    def __init__(self, seed=0):
        self.rng, self.calls = np.random.default_rng(seed), 0

    @staticmethod
    def useful_views(qid, n_views=32):
        import zlib
        return set(np.random.default_rng(zlib.crc32(qid.encode())).choice(n_views, 3, replace=False).tolist())

    def option_logprobs(self, items):
        self.calls += len(items)
        out = []
        for it in items:
            logits = self.rng.normal(0, 0.1, it["n_options"])
            logits[it["answer_idx"]] += 2 * len(set(it["views"]) & self.useful_views(it["qid"]))
            out.append(torch.log_softmax(torch.tensor(logits), -1).numpy())
        return out

    def generate(self, items, max_new_tokens=16, return_scores=False):
        self.calls += len(items)
        lps = self.option_logprobs(items)
        texts = [LETTERS[int(np.argmax(lp))] for lp in lps]
        return (texts, [float(lp.max()) for lp in lps]) if return_scores else texts
