# scene-views-that-matter
How Many Views Truly Matter? Learning Effective Scene Representations from Sparse Observations

We measure how many views of a room a scene representation needs: geometric k\* (views needed to *see*
the room), representational k\* (views needed for a model's representation to saturate), and amortized
k\* (learned priors filling in what was not seen).

## Quick start

```bash
python data/download_arkitscenes.py --one_per_space --seed 0 --limit 20   # raw ARKitScenes videos
python data/build_room_packs.py --split Validation                        # 100-view pool + voxel labels per room
python eval/evaluate.py --model dinov2                                    # O(k) vs. R(k) for k = 0..100
```

Results land in `results/performance/<model>/`.

**Before contributing, read [`AGENTS.md`](AGENTS.md):** folder layout, data formats, the model
interface, and the common evaluation protocol.
