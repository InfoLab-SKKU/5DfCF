"""Train and evaluate a longitudinal fMRI classifier on local data."""

import argparse
import hashlib
import json
import random
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import precision_recall_fscore_support
from torch.nn import functional as F
from torch.utils.data import DataLoader

from longitudinal import (
    Scans,
    TrainingSections,
    convert,
    omit_visit,
    read_manifest,
    split_people,
)
from models import add_lora, build_model, load_config
from participant_stats import accuracy_interval


def make_demo(folder, cfg):
    """Create a small, artificial cohort. No clinical records are used."""
    if cfg["size"] > 16:
        raise ValueError("Use the smoke preset for the synthetic demonstration")
    rng = np.random.default_rng(13)
    folder.mkdir(parents=True, exist_ok=False)
    rows = []
    for i in range(20):
        y = int(i >= 12)
        pid = f"demo_{i:02d}"
        for j in range(2):
            data = rng.standard_normal(
                (cfg["frames"] * cfg["subsequences"], *[cfg["size"]] * 3),
                dtype=np.float32,
            )
            data[:, :3] += j * y * 0.5
            np.save(folder / f"{pid}_{j}.npy", data)
        for pos in range(cfg["positions"]):
            visit = int(pos == cfg["positions"] - 1)
            rows.append(
                [
                    pid,
                    y,
                    f"{pid}_{visit}",
                    pos,
                    "MCI",
                    "2022-01-01" if y else "",
                    f"{2020 + visit}-01-01",
                ]
            )
    pd.DataFrame(
        rows,
        columns=[
            "PTID",
            "label",
            "Image Data ID",
            "position",
            "DX",
            "cutoff",
            "Acq Date",
        ],
    ).to_csv(folder / "manifest.csv", index=False)


def seed_run(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def _timestamp(device):
    if torch.device(device).type == "cuda":
        torch.cuda.synchronize(device)
    return perf_counter()


def participant_logits(model, scans, person, device, batch, *, timings=None):
    """Optionally time the forward passes and logit aggregation for this person."""
    sections = []
    elapsed = 0.0
    for start in range(0, scans.sections, batch):
        stop = min(start + batch, scans.sections)
        x = torch.stack([scans.section(person, s) for s in range(start, stop)]).to(
            device
        )
        if timings is not None:
            begin = _timestamp(device)
        sections.append(model(x))
        if timings is not None and stop < scans.sections:
            elapsed += _timestamp(device) - begin
        del x
    logits = torch.cat(sections).mean(0)
    if timings is not None:
        # The last batch's timer also covers the participant-level reduction.
        elapsed += _timestamp(device) - begin
        timings.append(elapsed)
    return logits


@torch.inference_mode()
def evaluate(model, scans, people, device, batch, output=None, *, profile_repeats=0):
    model.eval()
    if not people:
        raise ValueError("No evaluable participants")
    timings = None
    if profile_repeats:
        # Warm up and benchmark a resident batch before timing the test set.
        inference = profile(model, scans, people[0], device, batch, profile_repeats)
        timings = []
    logits = torch.stack(
        [
            participant_logits(model, scans, p, device, batch, timings=timings)
            for p in people
        ]
    ).cpu()
    if not torch.isfinite(logits).all():
        raise FloatingPointError("Nonfinite evaluation logits")
    labels = torch.tensor([p.label for p in people])
    pred = logits.argmax(1).numpy()
    y = labels.numpy()
    prec, rec, f1, _ = precision_recall_fscore_support(
        y, pred, average="binary", zero_division=0
    )
    metrics = {
        "n": len(y),
        "correct": int((pred == y).sum()),
        "loss": F.cross_entropy(logits, labels).item(),
        "accuracy": float((pred == y).mean()),
        "sMCI_n": int((y == 0).sum()),
        "pMCI_n": int((y == 1).sum()),
        "sMCI_correct": int(((y == 0) & (pred == y)).sum()),
        "pMCI_correct": int(((y == 1) & (pred == y)).sum()),
        "precision": float(prec),
        "recall": float(rec),
        "f1": float(f1),
    }
    if timings is not None:
        inference["measured_seconds_per_participant"] = sum(timings) / len(timings)
        inference["participants_timed"] = len(timings)
        metrics["inference"] = inference
    if output:
        metrics["accuracy_ci95"] = accuracy_interval(metrics["correct"], metrics["n"])
        pd.DataFrame(
            {
                "PTID": [p.pid for p in people],
                "label": y,
                "prediction": pred,
                "pMCI": logits.softmax(1)[:, 1].numpy(),
            }
        ).to_csv(output, index=False)
    return metrics


def counts(model):
    return {
        "parameters": sum(p.numel() for p in model.parameters()),
        "trainable": sum(p.numel() for p in model.parameters() if p.requires_grad),
    }


def fit(model, scans, split, args, meta, folder):
    dataset = TrainingSections(scans, split["train"], args.seed, not args.no_smote)
    loader = DataLoader(
        dataset, batch_size=args.batch_size, shuffle=True, num_workers=args.workers
    )
    model.to(args.device)
    optimizer = torch.optim.Adam(
        [p for p in model.parameters() if p.requires_grad],
        lr=args.lr,
        weight_decay=args.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=20, gamma=0.5)
    best = float("inf")
    stale = 0
    start = perf_counter()
    print(
        json.dumps({**counts(model), "train_after_sampling": len(dataset.examples)}),
        flush=True,
    )
    for epoch in range(1, args.epochs + 1):
        model.train()
        losses = 0.0
        for x, y in loader:
            optimizer.zero_grad(set_to_none=True)
            loss = F.cross_entropy(model(x.to(args.device)), y.to(args.device))
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite training loss")
            loss.backward()
            optimizer.step()
            losses += loss.item() * len(y)
        scheduler.step()
        val = evaluate(model, scans, split["validation"], args.device, args.batch_size)
        line = json.dumps(
            {"epoch": epoch, "train_loss": losses / len(dataset), "validation": val}
        )
        print(line, flush=True)
        with (folder / "history.jsonl").open("a") as f:
            print(line, file=f)
        if val["loss"] < best:
            stale = 0
            best = val["loss"]
            torch.save(
                {**meta, "epoch": epoch, "model": model.state_dict()},
                folder / "best.pt",
            )
        else:
            stale += 1
            if stale >= args.patience:
                break
    return perf_counter() - start


def save_results(folder, result):
    line = json.dumps(result, indent=2, allow_nan=False)
    print(line)
    (folder / "metrics.json").write_text(line + "\n")


@torch.inference_mode()
def profile(model, scans, person, device, batch, repeats):
    """Time a resident batch, excluding disk reads and host-to-device transfers."""
    model.eval()
    x = torch.stack(
        [scans.section(person, s % scans.sections) for s in range(batch)]
    ).to(device)
    gpu = x.is_cuda
    model(x)
    if gpu:
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
    start = perf_counter()
    for _ in range(repeats):
        model(x)
    throughput = batch * repeats / (_timestamp(device) - start)
    return {
        "device": str(x.device),
        "device_name": torch.cuda.get_device_name(x.device) if gpu else str(x.device),
        "dtype": str(x.dtype),
        "repeats": repeats,
        "batch": batch,
        "subsequences_per_second": throughput,
        "subsequences_per_participant": scans.sections,
        "peak_allocated_gib": torch.cuda.max_memory_allocated(device) / 2**30
        if gpu
        else None,
    }


def test_model(model, scans, test, args, folder):
    result = evaluate(
        model,
        scans,
        test,
        args.device,
        args.batch_size,
        folder / "predictions.csv",
        profile_repeats=args.profile,
    )
    if args.omit_visit:
        # Keep omitted scans fixed across training seeds on the same split.
        omission_seed = 42
        rng = np.random.default_rng(omission_seed)
        result["omission_seed"] = omission_seed
        paired = sorted(
            (p for p in test if len(set(p.images)) >= 2), key=lambda p: p.pid
        )
        result["omission_excluded"] = len(test) - len(paired)
        if paired:
            omitted = [omit_visit(p, rng) for p in paired]
            result["paired_original"] = evaluate(
                model,
                scans,
                paired,
                args.device,
                args.batch_size,
                folder / "paired.csv",
            )
            result["paired_omitted"] = evaluate(
                model,
                scans,
                omitted,
                args.device,
                args.batch_size,
                folder / "omitted.csv",
            )
    return result


def restore_split(people, ids):
    """Require one complete, disjoint partition of the current cohort."""
    lookup = {p.pid: p for p in people}
    if not isinstance(ids, dict) or set(ids) != {"train", "validation", "test"}:
        raise ValueError("Expected train, validation and test assignments")
    if not all(isinstance(group, list) and group for group in ids.values()):
        raise ValueError("Expected three nonempty lists of participant IDs")
    flat = [pid for group in ids.values() for pid in group]
    if len(flat) != len(lookup) or set(flat) != set(lookup):
        raise ValueError("Split must contain each manifest participant exactly once")
    return {k: [lookup[pid] for pid in group] for k, group in ids.items()}


def run(args):
    checkpoint = None
    if args.checkpoint:
        checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
        cfg = checkpoint["config"]
        if args.mode == "evaluate" or args.seed is None:
            args.seed = checkpoint["seed"]
        args.split_seed = checkpoint.get("split_seed", checkpoint["seed"])
        args.site = checkpoint["site"]
    else:
        if args.seed is None:
            args.seed = 42
        cfg = load_config(args.config)
        for key in ["frames", "subsequences", "positions", "size", "skip"]:
            if getattr(args, key) is not None:
                cfg[key] = getattr(args, key)
        if args.positions is not None:
            cfg["period_window"][0] = args.positions

    seed_run(args.seed)
    if args.mode == "smoke":
        if args.output_dir.exists():
            raise FileExistsError("Choose a new output directory")
        args.data_root = args.output_dir / "synthetic"
        make_demo(args.data_root, cfg)
        args.manifest = args.data_root / "manifest.csv"
    people = read_manifest(args.manifest, cfg["positions"])
    if args.mode == "convert":
        convert(args.data_root, args.output_dir, people, cfg)
        return

    digest = hashlib.sha256(args.manifest.read_bytes()).hexdigest()
    if checkpoint:
        if checkpoint["manifest_sha256"] != digest:
            raise ValueError(
                "Manifest differs from checkpoint. Refusing to change evaluation cohort"
            )
        split = restore_split(people, checkpoint["split"])
    elif args.split_file:
        split = restore_split(people, json.loads(args.split_file.read_text()))
    else:
        split = split_people(people, args.split_seed, args.site)
    out = args.output_dir
    if args.mode != "smoke":
        out.mkdir(parents=True, exist_ok=False)
    ids = {name: [p.pid for p in rows] for name, rows in split.items()}
    (out / "split.json").write_text(json.dumps(ids, indent=2) + "\n")
    print("Participant counts:", {k: len(v) for k, v in ids.items()}, flush=True)
    if args.mode == "split":
        return

    scans = Scans(args.data_root, cfg)
    if checkpoint:
        model = build_model(cfg, rank=checkpoint["rank"])
        model.load_state_dict(checkpoint.pop("model"))
        if args.mode == "evaluate":
            model.to(args.device)
            result = test_model(model, scans, split["test"], args, out)
            save_results(
                out, dict(**counts(model), test=result, best_epoch=checkpoint["epoch"])
            )
            return
        if checkpoint["rank"]:
            raise ValueError("Start adaptation from a non-LoRA checkpoint")
        add_lora(model, args.rank)
        del checkpoint
    else:
        model = build_model(cfg)
    meta = {
        "config": cfg,
        "seed": args.seed,
        "split_seed": args.split_seed,
        "site": args.site,
        "rank": args.rank,
        "split": ids,
        "manifest_sha256": digest,
    }
    (out / "settings.json").write_text(
        json.dumps({"config": cfg, "args": vars(args)}, default=str, indent=2) + "\n"
    )
    elapsed = fit(model, scans, split, args, meta, out)
    # Release gradients from the last training step before measuring inference.
    model.zero_grad(set_to_none=True)
    # Restore the checkpoint selected on validation loss.
    saved = torch.load(out / "best.pt", map_location="cpu", weights_only=True)
    model.load_state_dict(saved.pop("model"))
    result = test_model(model, scans, split["test"], args, out)
    save_results(
        out,
        dict(
            **counts(model),
            training_seconds=elapsed,
            best_epoch=saved["epoch"],
            test=result,
        ),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "mode", choices=["smoke", "train", "adapt", "evaluate", "convert", "split"]
    )
    p.add_argument("--config")
    p.add_argument("--manifest", type=Path)
    p.add_argument("--data-root", "--data_root", type=Path)
    p.add_argument("--output-dir", "--output_dir", type=Path, required=True)
    p.add_argument("--checkpoint", type=Path)
    p.add_argument("--device", default="cpu")
    p.add_argument(
        "--seed",
        type=int,
        help="Training seed (default 42, or checkpoint seed for adaptation)",
    )
    partition = p.add_mutually_exclusive_group()
    partition.add_argument(
        "--split-seed", type=int, help="Participant split seed (default 42)"
    )
    partition.add_argument(
        "--split-file", type=Path, help="Reuse local split.json for training"
    )
    p.add_argument("--site")
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--weight-decay", type=float, default=1e-5)
    p.add_argument("--batch-size", "--batch_size", type=int, default=16)
    p.add_argument("--epochs", type=int)
    p.add_argument("--patience", type=int, default=10)
    p.add_argument("--workers", type=int, default=0)
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--rank", type=int)
    for k in ("size", "frames", "subsequences", "positions"):
        p.add_argument("--" + k, type=int)
    p.add_argument("--skip", action="store_true", default=None)
    p.add_argument("--no-smote", action="store_true")
    p.add_argument(
        "--profile",
        type=int,
        default=0,
        help="Time N resident batches for throughput and each test participant once",
    )
    p.add_argument("--omit-visit", action="store_true")
    a = p.parse_args()
    if a.mode != "smoke" and (
        not a.manifest or (not a.data_root and a.mode != "split")
    ):
        p.error("Provide --manifest and --data-root (split only needs --manifest)")
    if bool(a.checkpoint) != (a.mode in ("adapt", "evaluate")):
        p.error("--checkpoint is required only for adapt and evaluate")
    if a.checkpoint and any(
        v is not None
        for v in [
            a.config,
            a.split_seed,
            a.split_file,
            a.site,
            a.frames,
            a.subsequences,
            a.positions,
            a.size,
            a.skip,
        ]
    ):
        p.error(
            "The checkpoint supplies architecture, input dimensions and participant split"
        )
    if a.split_file and (a.mode != "train" or a.site):
        p.error("--split-file is for training with a saved partition, without --site")
    if a.split_seed is None and not a.split_file:
        a.split_seed = 42
    if a.mode == "evaluate" and a.seed is not None:
        p.error("Evaluation restores the checkpoint seed")
    if a.rank is not None and a.mode != "adapt":
        p.error("Only adapt accepts --rank")
    if a.mode == "smoke" and (a.config not in (None, "smoke") or a.site):
        p.error("Smoke uses the synthetic preset and split")
    a.config = a.config or ("smoke" if a.mode == "smoke" else "tiny")
    if a.epochs is None:
        a.epochs = 1 if a.mode == "smoke" else 100
    if a.rank is None:
        a.rank = 4 if a.mode == "adapt" else 0
    if (
        min(a.batch_size, a.threads, a.epochs, a.patience) < 1
        or a.workers < 0
        or a.profile < 0
    ):
        p.error("Invalid training or loader settings")
    torch.set_num_threads(a.threads)
    run(a)


if __name__ == "__main__":
    main()
