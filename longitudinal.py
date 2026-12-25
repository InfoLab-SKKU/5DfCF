"""Participant-level splitting and lazy subsequences from aligned fMRI scans."""

from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset


@dataclass(frozen=True)
class Participant:
    pid: str
    label: int
    images: tuple[str, ...]


def read_manifest(path, positions):
    table = pd.read_csv(path, dtype={"PTID": str, "Image Data ID": str})
    required = {
        "PTID",
        "label",
        "Image Data ID",
        "position",
        "DX",
        "cutoff",
        "Acq Date",
    }
    if not required.issubset(table):
        raise ValueError(
            "Regenerate the input with prepare_adni_csv.py (missing audit columns)"
        )
    if table.empty or table[list(required - {"cutoff"})].isna().any().any():
        raise ValueError("Empty manifest or missing required fields")
    table["cutoff"] = pd.to_datetime(table.cutoff)
    table["Acq Date"] = pd.to_datetime(table["Acq Date"])
    if (table.groupby("Image Data ID").PTID.nunique() > 1).any():
        raise ValueError("One image assigned to several participants")
    people = []
    for pid, group in table.sort_values(["PTID", "position"]).groupby("PTID"):
        if group.position.tolist() != list(range(positions)):
            raise ValueError(
                "Manifest position count/order does not match the configuration"
            )
        labels = group.label.unique()
        if len(labels) != 1 or labels[0] not in (0, 1) or not group.DX.eq("MCI").all():
            raise ValueError("Expected one binary label and MCI scans per participant")
        dates = group["Acq Date"]
        if not dates.is_monotonic_increasing or group.cutoff.nunique(dropna=False) != 1:
            raise ValueError("Inconsistent chronology or cutoff")
        if labels[0] == 1:
            if not (dates < group.cutoff).all():
                raise ValueError("Missing cutoff or scan at/after conversion")
        elif group.cutoff.notna().any():
            raise ValueError("Stable label conflicts with a conversion date")
        ids = tuple(group["Image Data ID"])
        if not all(x and x == Path(x).name and x not in (".", "..") for x in ids):
            raise ValueError("Image IDs must be plain file stems")
        people.append(Participant(pid, int(labels[0]), ids))
    return people


def split_people(people, seed, site=None):
    def split(rows, fraction):
        return train_test_split(
            rows,
            test_size=fraction,
            random_state=seed,
            stratify=[p.label for p in rows],
        )

    if site is None:
        train, rest = split(people, 0.3)
        val, test = split(rest, 0.5)
    else:

        def held(p):
            return p.pid.split("_")[0] == str(site)

        test = [p for p in people if held(p)]
        if not test:
            raise ValueError("No PTID prefix matches the held-out site")
        train, val = split([p for p in people if not held(p)], 0.15 / 0.85)
    return {"train": train, "validation": val, "test": test}


def omit_visit(person, rng):
    """Remove all copies of one image and fill from the next (or last) scan."""
    distinct = list(dict.fromkeys(person.images))
    if len(distinct) < 2:
        raise ValueError(
            "Omission requires at least two distinct eligible scans per participant"
        )
    i = int(rng.integers(len(distinct)))
    other = distinct[i + 1] if i + 1 < len(distinct) else distinct[i - 1]
    return replace(
        person, images=tuple(other if x == distinct[i] else x for x in person.images)
    )


def prepare_scan(volume, size):
    """Input [H,W,D,T] from upstream registration, output float32 [T,H,W,D]."""
    if volume.ndim != 4 or size < 1 or min(volume.shape) < 1:
        raise ValueError("Expected a nonempty aligned 4D image and positive size")
    data = np.moveaxis(volume, -1, 0).astype(np.float32, copy=True)
    if not np.isfinite(data).all():
        raise ValueError("Nonfinite scan intensities")
    mask = np.any(data != 0, axis=0)
    if not mask.any():
        raise ValueError("Empty foreground")
    values = data[:, mask]
    sd = values.std(dtype=np.float64)
    if sd == 0:
        raise ValueError("Constant foreground")
    data -= values.mean(dtype=np.float64)
    data /= sd
    low = data[:, mask].min()
    data[:, ~mask] = low
    crop = [slice(None)]
    pad = [(0, 0)]
    for n in data.shape[1:]:
        start = max(0, (n - size) // 2)
        gap = max(0, size - n)
        crop.append(slice(start, start + size))
        pad.append((gap // 2, gap - gap // 2))
    return np.pad(data[tuple(crop)], pad, constant_values=low)


def convert(directory, output, people, cfg):
    import nibabel as nib

    output.mkdir(parents=True, exist_ok=True)
    total = cfg["frames"] * cfg["subsequences"]
    for image in sorted({key for p in people for key in p.images}):
        volume = nib.load(directory / f"{image}.nii.gz")
        if len(volume.shape) != 4 or volume.shape[-1] != total:
            raise ValueError(f"Expected exactly {total} frames per aligned volume")
        target = output / f"{image}.npy"
        if target.exists():
            raise FileExistsError(f"Destination already exists: {target}")
        np.save(target, prepare_scan(volume.get_fdata(dtype=np.float32), cfg["size"]))


class Scans:
    def __init__(self, directory, cfg):
        self.directory = Path(directory)
        self.sections = cfg["subsequences"]
        self.frames = cfg["frames"]
        self.size = cfg["size"]

    def array(self, image):
        data = np.load(
            self.directory / f"{image}.npy", mmap_mode="r", allow_pickle=False
        )
        shape = (self.frames * self.sections, self.size, self.size, self.size)
        if data.shape != shape or data.dtype != np.float32:
            raise ValueError(f"Expected float32 {shape}, got {data.dtype} {data.shape}")
        return data

    def section(self, person, s):
        ts = slice(s * self.frames, (s + 1) * self.frames)
        data = {key: self.array(key)[ts] for key in set(person.images)}
        block = np.stack([data[key] for key in person.images])
        if not np.isfinite(block).all():
            raise ValueError("Nonfinite model input")
        return torch.from_numpy(block)

    def descriptor(self, person):
        # Spatially subsampled trajectories bound the neighbor search memory.
        stride = max(1, self.size // 4)
        features = {
            key: self.array(key)[:, ::stride, ::stride, ::stride].flatten()
            for key in set(person.images)
        }
        return np.concatenate([features[key] for key in person.images])


class TrainingSections(Dataset):
    """Each synthetic participant uses the same source pair and coefficient for all S sections."""

    def __init__(self, scans, people, seed, smote=True):
        self.scans = scans
        self.examples = [(p, None, 0) for p in people]
        groups = [[p for p in people if p.label == y] for y in (0, 1)]
        small, large = sorted(groups, key=len)
        if not small:
            raise ValueError("Both classes required in training")
        if not smote or len(small) == len(large):
            return
        if len(small) < 2:
            raise ValueError(
                "SMOTE needs at least two training participants in the minority class"
            )
        rng = np.random.default_rng(seed)
        features = np.stack([scans.descriptor(p) for p in small])
        distances = torch.cdist(torch.from_numpy(features), torch.from_numpy(features))
        distances.fill_diagonal_(float("inf"))
        neighbors = distances.topk(
            min(5, len(small) - 1), largest=False
        ).indices.numpy()
        for _ in range(len(large) - len(small)):
            i = rng.integers(len(small))
            j = rng.choice(neighbors[i])
            self.examples.append((small[i], small[j], float(rng.random())))

    def __len__(self):
        return len(self.examples) * self.scans.sections

    def __getitem__(self, index):
        i, s = divmod(index, self.scans.sections)
        p, q, alpha = self.examples[i]
        x = self.scans.section(p, s)
        if q is not None:
            x.lerp_(self.scans.section(q, s), alpha)
        return x, p.label
