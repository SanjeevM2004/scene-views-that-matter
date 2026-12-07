"""Train a shared model or evaluate its paired conditions. See QUESTION_CONDITIONING.md."""

import argparse
import fcntl
import hashlib
import itertools
import json
import math
import os
import subprocess
import tempfile
from decimal import Decimal
from pathlib import Path

import numpy as np
import torch

from conditioning.data import (
    ALPHAS,
    KS,
    SELECTORS,
    TASKS,
    StudyData,
    digest,
    write_json,
)
from conditioning.model import AnswerModel, WeightGate, loss_for

# Match the exact threshold construction in the official VSI-Bench utils.py.
VSI_THRESHOLDS = 1 - np.linspace(0.5, 0.95, int((0.95 - 0.5) / 0.05 + 2))


def numeric_scores(pred, target):
    if pred is None or not np.isfinite(pred) or not np.isfinite(target) or target <= 0:
        return 0.0, 0.0
    # Decimal thresholds in the proposal. Cross-multiply to avoid subtracting
    # two nearly equal floats when an answer is on a boundary (e.g. 1.1 / 1).
    truth = Decimal(str(target))
    error20 = abs(Decimal(str(pred)) - truth) * 20
    strict = sum(error20 < j * truth for j in range(1, 11)) / 10
    official = float((abs(pred - target) / target <= VSI_THRESHOLDS).mean())
    return strict, official


def scores(data, rows, output):
    numeric, choices, diag = output
    numeric = numeric.detach().cpu().numpy()
    logits = choices.detach().cpu().numpy()
    diag = {k: v.detach().cpu().tolist() for k, v in diag.items()}
    for i, q in enumerate(rows):
        task, target = q["task"], q["target"]
        if task < 4:
            with np.errstate(over="ignore", invalid="ignore"):
                pred = float(np.exp(numeric[i, task] * data.sd[task] + data.mean[task]))
            if math.isfinite(pred):
                pred = round(pred) if task == 0 else pred
            else:
                pred = None
            score, official = numeric_scores(pred, target)
        else:
            valid = logits[i, : len(q["options"])]
            pred = int(valid.argmax()) if np.isfinite(valid).all() else None
            score = official = float(pred == target)
        yield pred, score, {"vsi_score": official, **{k: v[i] for k, v in diag.items()}}


@torch.no_grad()
def evaluate(
    model,
    data,
    split,
    cfg,
    device,
    conditions,
    *,
    control="true",
    stream=None,
    checkpoint=None,
    gate=None,
):
    model.eval()
    all_rows = data.splits[split]
    rows = all_rows
    if control in {"wrong_selector", "wrong_guidance"}:
        rows = [q for q in rows if q["qid"] in data.partner]
    if control == "wrong_room":
        rows = [q for q in rows if (split, q["room"]) in data.other_scan]
    means, group_counts = [], {}
    for sel, k, alpha in conditions:
        sums = np.zeros(5)
        counts = np.zeros(5, int)
        for start in range(0, len(rows), cfg["batch"]):
            qs = rows[start : start + cfg["batch"]]
            n = len(qs)
            b, (ids, scans, sq, gq) = data.batch(qs, [sel] * n, [k] * n, [alpha] * n, device, control)
            output = model(b, gate)
            for i, (q, (pred, score, diag)) in enumerate(zip(qs, scores(data, qs, output))):
                task = q["task"]
                sums[task] += score
                counts[task] += 1
                if stream is None:
                    continue
                length = {"direct": 4 * k, "mean": 1, "question": 0}.get(cfg["mode"], cfg["tokens"])
                rec = dict(
                    qid=q["qid"],
                    room=q["room"],
                    scan=q["scan"],
                    type=q["type"],
                    split=split,
                    selector=sel,
                    k=k,
                    alpha=alpha if gate is None else None,
                    output_length=length,
                    views=ids[i],
                    visual_scan=scans[i],
                    selection_qid=sq[i],
                    guide_qid=gq[i],
                    target=q["target"],
                    prediction=pred,
                    score=score,
                    seed=cfg["seed"],
                    mode=cfg["mode"],
                    checkpoint=checkpoint,
                    control=control,
                    **diag,
                )
                if control == "wrong_selector":
                    rec["selection_changed"] = ids[i] != data.views(scans[i], q["qid"], sel, k)
                stream.write(json.dumps(rec, allow_nan=False) + "\n")
        group_counts = dict(zip(TASKS, counts.tolist()))
        if np.all(counts):
            means.append(float((sums / counts).mean() * 100))
    return {
        "mean_score": float(np.mean(means)) if means else None,
        "eligible": len(rows),
        "total": len(all_rows),
        "questions_by_task": group_counts,
    }


def balanced_batches(data, batch_size, rng):
    if batch_size < 5:
        raise ValueError("batch size must allow at least one question per task")
    pools = [[q for q in data.splits["train"] if q["task"] == t] for t in range(5)]
    for _ in range(math.ceil(sum(map(len, pools)) / batch_size)):
        tasks = np.tile(np.arange(5), batch_size // 5)
        tasks = rng.permutation(np.r_[tasks, rng.permutation(5)[: batch_size % 5]])
        yield [pools[t][rng.integers(len(pools[t]))] for t in tasks]


def configure(args, data):
    return {
        "seed": args.seed,
        "mode": args.mode,
        "width": args.width,
        "tokens": args.tokens,
        "batch": args.batch,
        "selectors": list(SELECTORS),
        "ks": args.ks,
        "alphas": args.alphas,
        "features": data.dim,
        "epochs": args.epochs,
        "patience": args.patience,
        "lr": 0.0003,
        "weight_decay": 0.01,
    }


def make_model(cfg, device):
    return AnswerModel(cfg["features"], cfg["tokens"], cfg["mode"], cfg["width"]).to(device)


def provenance(args):
    st = {p.name: [p.stat().st_size, p.stat().st_mtime_ns] for p in args.features.glob("*.npy")}
    sources = sorted(Path(__file__).parent.glob("*.py"))
    code = hashlib.sha256()
    for path in sources:
        code.update(path.name.encode())
        code.update(path.read_bytes())
    return {
        "code_sha": code.hexdigest(),
        "data_sha": digest(args.data / "questions.jsonl"),
        "audit_sha": digest(args.data / "audit.json"),
        "manifest_sha": digest(args.manifest),
        "text_ids_sha": digest(args.features / "txt_qids.json"),
        "feature_files": st,
        "extractor": args.extractor,
        "torch": str(torch.__version__),
        "git": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "numeric_transform": "natural log; train-only population mean/std",
    }


def atomic_save(payload, path):
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        temp = Path(f.name)
    try:
        torch.save(payload, temp)
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def check_inputs(old, new):
    for key in (
        "data_sha",
        "audit_sha",
        "manifest_sha",
        "text_ids_sha",
        "extractor",
        "feature_files",
    ):
        if old[key] != new[key]:
            raise ValueError(f"checkpoint inputs differ: {key}")


def train(args, data, device, meta):
    destination = args.out / f"seed{args.seed}"
    destination.mkdir(parents=True, exist_ok=True)
    with (destination / ".training.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        _train(args, data, device, meta.copy(), destination)


def _train(args, data, device, meta, destination):
    rng = np.random.default_rng(args.seed)
    torch.manual_seed(args.seed)
    cfg = configure(args, data)
    model = make_model(cfg, device)
    gate = None
    if args.base:
        base = torch.load(args.base, map_location=device, weights_only=True)
        check_inputs(base["provenance"], meta)
        if base["config"] != cfg or cfg["mode"] != "mix" or base["gate"] is not None:
            raise ValueError("gate needs the matching primary model configuration")
        decision = json.loads(args.decision.read_text())
        if not decision["train_gate"] or decision["base_checkpoints"].get(str(cfg["seed"])) != digest(
            args.base
        ):
            raise ValueError("gate criterion or checkpoint identity failed")
        model.load_state_dict(base["model"])
        model.requires_grad_(False)
        gate = WeightGate(data.dim, cfg["width"]).to(device)
        meta["base_sha256"] = digest(args.base)
    params = list((gate or model).parameters())
    optimizer = torch.optim.AdamW(params, lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    best, patience, history = -np.inf, 0, []
    latest = destination / "latest.pt"
    if latest.exists():
        state = torch.load(latest, map_location=device, weights_only=True)
        check_inputs(state["provenance"], meta)
        if state["config"] != cfg or state["provenance"].get("base_sha256") != meta.get("base_sha256"):
            raise ValueError(f"incompatible training state at {latest}")
        model.load_state_dict(state["model"])
        if gate:
            gate.load_state_dict(state["gate"])
        optimizer.load_state_dict(state["optimizer"])
        rng.bit_generator.state = state["rng"]
        best, patience, history = state["best"], state["patience"], state["history"]
    elif (destination / "best.pt").exists():
        previous = torch.load(destination / "best.pt", map_location="cpu", weights_only=True)
        check_inputs(previous["provenance"], meta)
        if previous["config"] != cfg:
            raise ValueError(f"incompatible partial checkpoint in {destination}")
    for epoch in range(len(history) + 1, args.epochs + 1):
        if patience >= args.patience:
            break
        model.train(gate is None)
        for rows in balanced_batches(data, args.batch, rng):
            n = len(rows)
            b, _ = data.batch(
                rows,
                rng.choice(cfg["selectors"], n),
                rng.choice(cfg["ks"], n),
                rng.choice(cfg["alphas"], n),
                device,
            )
            optimizer.zero_grad(set_to_none=True)
            loss = loss_for(model(b, gate), b)
            if not loss.isfinite():
                raise FloatingPointError("nonfinite training loss")
            loss.backward()
            optimizer.step()
        conditions = itertools.product(cfg["selectors"], cfg["ks"], [0.0] if gate else cfg["alphas"])
        metric = evaluate(model, data, "selection", cfg, device, conditions, gate=gate)["mean_score"]
        history.append(metric)
        print(f"seed {args.seed} epoch {epoch} selection {metric:.3f}", flush=True)
        if metric > best:
            best, patience = metric, 0
            atomic_save(
                {
                    "config": cfg,
                    "model": model.state_dict(),
                    "gate": gate.state_dict() if gate else None,
                    "epoch": epoch,
                    "selection": best,
                    "provenance": meta,
                },
                destination / "best.pt",
            )
        else:
            patience += 1
        write_json(
            destination / "training.json",
            {
                "config": cfg,
                "provenance": meta,
                "selection": history,
                "parameters": sum(p.numel() for p in model.parameters()),
                "optimized": sum(p.numel() for p in params),
                "log_target_mean": data.mean.tolist(),
                "log_target_std": data.sd.tolist(),
            },
        )
        atomic_save(
            {
                "config": cfg,
                "model": model.state_dict(),
                "gate": gate.state_dict() if gate else None,
                "optimizer": optimizer.state_dict(),
                "rng": rng.bit_generator.state,
                "provenance": meta,
                "history": history,
                "patience": patience,
                "best": best,
            },
            latest,
        )
    write_json(destination / "complete.json", {"sha256": digest(destination / "best.pt")})


def run_eval(args, data, device, meta):
    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=True)
    check_inputs(ckpt["provenance"], meta)
    cfg = ckpt["config"]
    model = make_model(cfg, device)
    model.load_state_dict(ckpt["model"])
    gate = None
    if ckpt["gate"] is not None:
        gate = WeightGate(data.dim, cfg["width"]).to(device).eval()
        gate.load_state_dict(ckpt["gate"])
    cfg = {**cfg, "batch": args.batch}
    args.out.mkdir(parents=True, exist_ok=True)
    checkpoint = digest(args.checkpoint)
    for split, control in itertools.product(args.splits, args.controls):
        selectors = args.selectors or cfg["selectors"]
        if control == "wrong_selector":
            selectors = [s for s in selectors if s in {"mmr", "topk"}]
        if not selectors:
            raise ValueError("wrong-selector control needs mmr or topk")
        conditions = itertools.product(
            selectors, args.ks or cfg["ks"], [0.0] if gate else (args.alphas or cfg["alphas"])
        )
        path = args.out / f"{split}-{control}.jsonl"
        with tempfile.NamedTemporaryFile(mode="w", dir=args.out, delete=False) as f:
            temp = Path(f.name)
            try:
                report = evaluate(
                    model,
                    data,
                    split,
                    cfg,
                    device,
                    conditions,
                    control=control,
                    stream=f,
                    checkpoint=checkpoint,
                    gate=gate,
                )
            except BaseException:
                temp.unlink(missing_ok=True)
                raise
        os.replace(temp, path)
        write_json(
            path.with_suffix(".json"),
            {
                **report,
                "provenance": meta,
                "config": cfg,
                "checkpoint": checkpoint,
                "best_epoch": ckpt["epoch"],
            },
        )
        print(path, report)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)
    tr, ev = sub.add_parser("train"), sub.add_parser("eval")
    for child in (tr, ev):
        for arg in ("data", "features", "manifest", "out"):
            child.add_argument("--" + arg, required=True, type=Path)
        child.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
        child.add_argument(
            "--extractor", required=True, help="SigLIP model ID and actual weight revision"
        )
        child.add_argument("--batch", type=int, default=64)
    tr.add_argument("--mode", choices=["mix", "question", "mean", "direct", "concat"], default="mix")
    tr.add_argument("--width", type=int, default=256)
    tr.add_argument("--tokens", type=int, choices=[8, 16], default=8)
    tr.add_argument("--seed", type=int, default=0)
    tr.add_argument("--epochs", type=int, default=20)
    tr.add_argument("--patience", type=int, default=3)
    tr.add_argument("--ks", nargs="+", type=int, choices=KS, default=list(KS))
    tr.add_argument("--alphas", nargs="+", type=float, choices=ALPHAS, default=list(ALPHAS))
    tr.add_argument("--base", type=Path, help="frozen primary checkpoint for gated extension")
    tr.add_argument(
        "--decision", type=Path, help="validation-only gate decision from conditioning.rules"
    )
    ev.add_argument("--checkpoint", type=Path, required=True)
    ev.add_argument("--selectors", nargs="+", choices=["fps", "mmr", "uniform", "topk"])
    ev.add_argument("--ks", nargs="+", type=int, choices=[2, 4, 8, 32])
    ev.add_argument("--alphas", nargs="+", type=float, choices=ALPHAS)
    ev.add_argument(
        "--controls",
        nargs="+",
        choices=["true", "wrong_selector", "wrong_guidance", "wrong_room"],
        default=["true"],
    )
    ev.add_argument("--splits", nargs="+", choices=["selection", "confirm", "test"], default=["test"])
    args = p.parse_args()
    if args.batch <= 0 or (
        args.cmd == "train"
        and (args.epochs <= 0 or args.patience <= 0 or args.width <= 0 or args.width % 4)
    ):
        p.error("positive batch/epochs/patience and a positive width divisible by four are required")
    if args.cmd == "train" and bool(args.base) != bool(args.decision):
        p.error("--base and --decision must be supplied together")
    data = StudyData(args.data, args.manifest, args.features)
    (train if args.cmd == "train" else run_eval)(args, data, torch.device(args.device), provenance(args))


if __name__ == "__main__":
    main()
