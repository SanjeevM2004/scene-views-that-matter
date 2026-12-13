"""Ablations of our model (models/depth_fuse.py, trained by eval/train_fuse.py). Each variant removes ONE part;
everything else (data, steps, batch, optimiser, seed, readout) is identical to the full model.

  abl_full              the full model retrained with the SAME (reduced) budget as every ablation: the reference
  architecture (training unchanged)
    abl_nomix           no cross-view mixing at all (= models/mixers.DinoV2MixNone, own checkpoint)
    abl_noprior         cross-view attention by image similarity only: beta = 0 (no log P(same place) term)
  training (architecture unchanged; loss switches are in eval/train_fuse.ABLATION)
    abl_nobyol          no BYOL feature loss (no EMA teacher)
    abl_nohidden        occupancy questions on SEEN voxels only (no near-hidden questions)
    abl_nodepth         no depth-AE distillation loss (depth code learned only through the other losses)
    abl_nokeep          no keep loss (seen maps free to drift from DINOv2)
"""
from __future__ import annotations

from models.depth_fuse import DinoV2DepthFuse
from models.mixers import DinoV2MixNone


class _Abl(DinoV2DepthFuse):
    def __init__(self, variant: str = "vits14", width: int = 256, ckpt: str | None = "default", **kw):
        super().__init__(variant=variant, width=width, ckpt=None, **kw)
        self.modify()
        self._load(ckpt)

    def modify(self):
        pass


class AblFull(_Abl):
    name = "abl_full"
    label = "Ours (full), retrained with the ablation budget"


class AblNoPrior(_Abl):
    name = "abl_noprior"
    label = "Ours without the geometric prior (beta = 0)"

    def modify(self):
        for blk in self.cross:
            blk.beta.data.zero_()
            blk.beta.requires_grad_(False)


class AblNoBYOL(_Abl):
    name = "abl_nobyol"
    label = "Ours without the BYOL loss"


class AblNoHidden(_Abl):
    name = "abl_nohidden"
    label = "Ours without near-hidden questions"


class AblNoDepth(_Abl):
    name = "abl_nodepth"
    label = "Ours without depth distillation"


class AblNoKeep(_Abl):
    name = "abl_nokeep"
    label = "Ours without the keep loss"


class AblNoMix(DinoV2MixNone):
    name = "abl_nomix"
    label = "Ours without cross-view mixing"


ABLATION_MODELS = {c.name: c for c in (AblFull, AblNoMix, AblNoPrior, AblNoBYOL, AblNoHidden, AblNoDepth, AblNoKeep)}
