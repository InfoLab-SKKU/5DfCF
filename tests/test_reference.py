import json
import subprocess
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import nibabel as nib
import numpy as np
import pandas as pd
import torch

from longitudinal import (
    Participant,
    Scans,
    TrainingSections,
    convert,
    omit_visit,
    read_manifest,
    split_people,
)
from models import add_lora, build_model, load_config
from models.five_d import TokenGroups
from prepare_adni_csv import build_manifest
from summarize import summarize
from train import make_demo, participant_logits, restore_split

torch.set_num_threads(2)


class Architecture(unittest.TestCase):
    def test_local_and_strided_groups(self):
        local = TokenGroups((5,), (3,))
        distant = TokenGroups((5,), (3,), interval=2)
        self.assertEqual(local.index[0].tolist(), [0, 1, 2])
        self.assertEqual(distant.index[0].tolist(), [0, 2, 4])
        for shape, interval in [((3, 4, 2, 5), 2), ((5, 3, 2, 3, 2), 1)]:
            groups = TokenGroups(shape, (2,) * len(shape), interval)
            restored = groups.index.flatten()[groups.restore]
            torch.testing.assert_close(restored, torch.arange(np.prod(shape)))

    def test_edge_padding_is_masked(self):
        groups = TokenGroups((3,), (2,))
        x = torch.tensor([[[6.0], [2.0], [11.0]]])

        def qkv(y):
            return torch.cat([0 * y, 0 * y, y], dim=-1)

        torch.testing.assert_close(
            groups.attend(x, qkv, 1), torch.tensor([[[4.0], [4.0], [11.0]]])
        )

    def test_shared_blocks_and_once_per_stage(self):
        cfg = load_config("smoke")
        cfg.update(skip=True, positions=3, checkpoint_blocks=True)
        model = build_model(cfg)
        calls = []
        stage = model.stages[0]
        for mod in [*stage.blocks, stage.period]:
            mod.register_forward_hook(lambda _, args, out: calls.append(out.shape[0]))
        out = model(torch.randn(2, *model.input_shape))
        self.assertEqual(calls, [6, 6, 2])
        self.assertEqual(tuple(out.shape), (2, 2))
        out.sum().backward()
        self.assertTrue(all(p.grad is not None for p in model.parameters()))

    def test_lora(self):
        m = build_model("smoke")
        x = torch.randn(2, *m.input_shape)
        base = m(x)
        add_lora(m, 2)
        torch.testing.assert_close(base, m(x))
        m(x).sum().backward()
        for name, p in m.named_parameters():
            self.assertEqual(
                p.grad is not None,
                any(key in name for key in (".up.", ".down.", "classifier.")),
            )

    def test_table_2(self):
        for name, width, depths in (
            ("tiny", 64, [1, 1, 8, 6]),
            ("base", 96, [2, 2, 18, 2]),
        ):
            cfg = load_config(name)
            self.assertEqual(cfg["pairs"], depths)
            self.assertEqual(cfg["width"], width)
            self.assertEqual(cfg["size"], 96)
            self.assertEqual((cfg["frames"], cfg["subsequences"]), (2, 20))
            self.assertEqual(cfg["intervals"], [8, 4, 2, 1])
            self.assertEqual(cfg["kernels"], [4, 8, 16, 32])


class DataTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_history_and_cutoff(self):
        clinical = self.root / "clinical.csv"
        imaging = self.root / "scans.csv"
        visits = []
        scans = []
        for pid, labels in [
            ("a", ["MCI", "MCI", "Dementia"]),
            ("b", ["Dementia", "MCI", "MCI"]),
            ("c", ["MCI", "MCI", "MCI"]),
        ]:
            for i, (year, dx) in enumerate(zip([2015, 2017, 2019], labels)):
                date = f"{year}-01-01"
                visits.append([1, pid, date, 70, dx])
                scans.append([f"{pid}{i}", pid, dx, 70, date])
        pd.DataFrame(visits, columns=["RID", "PTID", "EXAMDATE", "AGE", "DX"]).to_csv(
            clinical, index=False
        )
        pd.DataFrame(
            scans, columns=["Image Data ID", "Subject", "Group", "Age", "Acq Date"]
        ).to_csv(imaging, index=False)
        result = build_manifest(clinical, imaging)
        self.assertEqual(set(result.PTID), {"a", "c"})
        a = result[result.PTID == "a"]
        self.assertTrue((a.label == 1).all())
        self.assertEqual(a["Image Data ID"].tolist(), ["a0", "a0", "a0", "a1", "a1"])
        self.assertTrue((a["Acq Date"] < a.cutoff).all())
        result.loc[result.PTID == "a", "Acq Date"] = "2019-01-01"
        result.to_csv(self.root / "bad.csv", index=False)
        with self.assertRaisesRegex(ValueError, "conversion"):
            read_manifest(self.root / "bad.csv", 5)

    def test_fixed_cohort_and_annual_visits(self):
        clinical = self.root / "clinical.csv"
        imaging = self.root / "imaging.csv"
        roster = self.root / "roster.csv"
        clinical.write_text(
            "RID,PTID,EXAMDATE,AGE,DX\n"
            "1,a,2016-07-01,65,MCI\n"
            "1,a,2017-07-01,65,MCI\n"
            "1,a,2020-07-01,65,MCI\n"
            "1,a,2021-06-01,65,MCI\n"
            "1,a,2021-07-01,65,Dementia\n"
            "2,b,2020-04-01,70,MCI\n"
            "2,b,2021-04-01,70,MCI\n"
            "3,c,2020-07-01,70,MCI\n"
            "3,c,2021-02-01,70,Dementia\n"
            "4,d,2020-07-01,70,MCI\n"
        )
        imaging.write_text(
            "Image Data ID,Subject,Group,Age,Acq Date\n"
            "a1,a,MCI,65,2016-07-01\n"
            "a2,a,MCI,66,2017-07-01\n"
            "a3,a,MCI,69,2020-07-01\n"
            "a4,a,MCI,70,2021-06-01\n"
            "a5,a,Dementia,70,2021-07-01\n"
            "b1,b,MCI,70,2020-04-01\n"
            "b2,b,MCI,71,2021-04-01\n"
            "c1,c,MCI,70,2020-07-01\n"
            "c2,c,Dementia,71,2021-02-02\n"
            "d1,d,MCI,70,2020-07-01\n"
            "d2,d,MCI,70,2020-07-01\n"
        )
        unrestricted = build_manifest(clinical, imaging)
        self.assertEqual(set(unrestricted.PTID), {"a", "b"})
        roster.write_text("PTID\na\na\n")
        fixed = build_manifest(clinical, imaging, cohort_path=roster)
        self.assertEqual(set(fixed.PTID), {"a"})
        self.assertEqual(fixed.label.unique().tolist(), [1])
        self.assertEqual(
            fixed["Image Data ID"].tolist(), ["a2", "a2", "a3", "a3", "a3"]
        )
        longer = build_manifest(clinical, imaging, positions=6, cohort_path=roster)
        self.assertEqual(set(longer["Image Data ID"]), {"a2", "a3"})
        roster.write_text("PTID\na\nc\n")
        with self.assertRaisesRegex(ValueError, "1/2 eligible.*1 pMCI"):
            build_manifest(clinical, imaging, cohort_path=roster)

    def test_participant_split_and_training_only_sampling(self):
        cfg = load_config("smoke")
        folder = self.root / "samples"
        make_demo(folder, cfg)
        people = read_manifest(folder / "manifest.csv", 5)
        splits = split_people(people, 42)
        ids = [p.pid for rows in splits.values() for p in rows]
        self.assertEqual(len(ids), len(set(ids)))
        self.assertEqual(len(ids), 20)
        data = TrainingSections(Scans(folder, cfg), splits["train"], 42)
        self.assertGreater(len(data.examples), len(splits["train"]))
        for p, q, _ in data.examples:
            self.assertIn(p, splits["train"])
            if q is not None:
                self.assertIn(q, splits["train"])
                self.assertNotEqual(p, q)
        held = [Participant("heldout_case", 1, ("a", "a", "b"))]
        self.assertEqual(split_people(people + held, 42, "heldout")["test"], held)
        reduced = omit_visit(held[0], np.random.default_rng(1))
        self.assertEqual(len(set(reduced.images)), 1)
        with self.assertRaises(ValueError):
            omit_visit(reduced, np.random.default_rng(1))

    def test_nifti_and_mean_logits(self):
        p = Participant("subject", 0, ("x",) * 5)
        raw = np.arange(6 * 10 * 8 * 40, dtype=np.float32).reshape(6, 10, 8, 40)
        nib.save(nib.Nifti1Image(raw, np.eye(4)), self.root / "x.nii.gz")
        cfg = load_config("smoke")
        convert(self.root, self.root / "out", [p], cfg)
        data = Scans(self.root / "out", cfg)
        self.assertEqual(data.section(p, 1).shape, (5, 2, 8, 8, 8))

        class Fake:
            def __call__(self, x):
                return x[:, 0, :, 3, 3, 3]

        expected = torch.stack(
            [Fake()(data.section(p, i)[None])[0] for i in range(20)]
        ).mean(0)
        torch.testing.assert_close(
            participant_logits(Fake(), data, p, "cpu", 7), expected
        )

    def test_timing_excludes_loading_and_counts_partial_batch(self):
        class SyntheticScans:
            sections = 5

            def section(self, person, index):
                nonlocal clock
                clock += 10  # Loading time must not enter the model timing.
                return torch.tensor([float(index), 1.0])

        def forward(x):
            nonlocal clock
            clock += 0.25 + x.shape[0]
            return x

        clock = 0.0
        timings = []
        with patch("train.perf_counter", side_effect=lambda: clock):
            logits = participant_logits(
                forward, SyntheticScans(), None, "cpu", 2, timings=timings
            )
        self.assertEqual(timings, [5.75])  # Batches of 2, 2 and 1.
        torch.testing.assert_close(logits, torch.tensor([2.0, 1.0]))

    def test_split_does_not_require_images(self):
        demo = self.root / "data"
        make_demo(demo, load_config("smoke"))
        out = self.root / "split"
        subprocess.run(
            [
                sys.executable,
                "train.py",
                "split",
                "--manifest",
                str(demo / "manifest.csv"),
                "--output-dir",
                str(out),
            ],
            check=True,
        )
        groups = json.loads((out / "split.json").read_text())
        self.assertEqual(
            [len(groups[k]) for k in ("train", "validation", "test")], [14, 3, 3]
        )

    def test_repeated_runs_keep_one_partition(self):
        for seed in [42, 43, 44]:
            out = self.root / str(seed)
            subprocess.run(
                [
                    sys.executable,
                    "train.py",
                    "smoke",
                    "--seed",
                    str(seed),
                    "--output-dir",
                    str(out),
                ],
                check=True,
                stdout=subprocess.DEVNULL,
            )
            settings = json.loads((out / "settings.json").read_text())["args"]
            self.assertEqual(settings["seed"], seed)
            self.assertEqual(settings["split_seed"], 42)
        runs = [self.root / str(seed) for seed in [42, 43, 44]]
        stats = summarize(runs)
        self.assertEqual(set(stats), {"accuracy", "precision", "recall", "f1"})
        settings_path = runs[-1] / "settings.json"
        saved_settings = settings_path.read_text()
        duplicate = json.loads(saved_settings)
        duplicate["args"]["seed"] = 42
        settings_path.write_text(json.dumps(duplicate))
        with self.assertRaisesRegex(ValueError, "distinct training seed"):
            summarize(runs)
        settings_path.write_text(saved_settings)
        ref = runs[0]
        saved = ref / "split.json"
        people = read_manifest(ref / "synthetic/manifest.csv", 5)
        ids = json.loads(saved.read_text())
        self.assertEqual(restore_split(people, ids), split_people(people, 42))
        ids["train"][0] = ids["test"][0]
        with self.assertRaisesRegex(ValueError, "exactly once"):
            restore_split(people, ids)
        saved.write_text(json.dumps(ids))
        with self.assertRaisesRegex(ValueError, "disjoint"):
            summarize(runs)

    def test_reject_different_test_groups(self):
        for i in (1, 2):
            folder = self.root / str(i)
            folder.mkdir()
            (folder / "split.json").write_text(
                json.dumps({"train": ["a"], "validation": ["b"], "test": ["c", "d"]})
            )
            (folder / "metrics.json").write_text(json.dumps({"test": {"n": 2}}))
            (folder / "predictions.csv").write_text(
                f"PTID,label,prediction\nc,{i - 1},1\nd,0,0\n"
            )
        with self.assertRaisesRegex(ValueError, "same participant split"):
            summarize([self.root / "1", self.root / "2"])

    def test_end_to_end(self):
        def invoke(mode, name, *args):
            folder = self.root / name
            subprocess.run(
                [sys.executable, "train.py", mode, "--output-dir", str(folder), *args],
                check=True,
            )
            return json.loads((folder / "metrics.json").read_text())

        a = invoke("smoke", "demo", "--omit-visit", "--profile", "2")
        root = self.root / "demo"
        common = [
            "--checkpoint",
            str(root / "best.pt"),
            "--manifest",
            str(root / "synthetic/manifest.csv"),
            "--data-root",
            str(root / "synthetic"),
        ]
        b = invoke("evaluate", "eval", *common)
        self.assertEqual(a["test"]["n"], 3)
        profile = a["test"]["inference"]
        self.assertEqual(profile["subsequences_per_participant"], 20)
        self.assertEqual(profile["participants_timed"], a["test"]["n"])
        self.assertGreater(profile["measured_seconds_per_participant"], 0)
        self.assertGreater(profile["subsequences_per_second"], 0)
        self.assertNotIn("inference", b["test"])
        self.assertEqual(profile["repeats"], 2)
        self.assertIsNone(profile["peak_allocated_gib"])
        for result in (
            a["test"],
            a["test"]["paired_original"],
            a["test"]["paired_omitted"],
        ):
            self.assertEqual(result["n"], result["sMCI_n"] + result["pMCI_n"])
            self.assertEqual(
                result["correct"], result["sMCI_correct"] + result["pMCI_correct"]
            )
            low, high = result["accuracy_ci95"]
            self.assertTrue(low <= result["accuracy"] <= high)
        self.assertEqual(a["test"]["f1"], b["test"]["f1"])
        self.assertEqual(
            (root / "predictions.csv").read_bytes(),
            (self.root / "eval/predictions.csv").read_bytes(),
        )
        c = invoke(
            "adapt",
            "adapt",
            *common,
            "--epochs",
            "1",
            "--rank",
            "2",
            "--seed",
            "109",
            "--omit-visit",
        )
        adapted = self.root / "adapt"
        self.assertEqual(
            json.loads((adapted / "settings.json").read_text())["args"]["seed"], 109
        )
        self.assertEqual(a["test"]["omission_seed"], c["test"]["omission_seed"])
        self.assertEqual(
            (adapted / "split.json").read_bytes(), (root / "split.json").read_bytes()
        )
        self.assertLess(c["trainable"], c["parameters"])
        with self.assertRaisesRegex(ValueError, "checkpoint evaluations"):
            summarize([root, self.root / "eval"])
        with self.assertRaisesRegex(ValueError, "different models"):
            summarize([root, adapted])
