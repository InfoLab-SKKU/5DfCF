# 5D fMRI CrossFormer (5DfCF)

**5D Transformer Architecture for Joint Temporal and Spatial Attentions of Timeseries 4D fMRI Images**

5DfCF classifies stable versus progressive mild cognitive impairment (sMCI vs. pMCI) from longitudinal fMRI. The model distinguishes BOLD frames within a scan from visits across follow-up. It combines features across visits before classification.

This repository provides a PyTorch implementation of 5DfCF and a CPU example using synthetic data. See [Manuscript results](#manuscript-results) for the ADNI experiments.

## Quick start

Run from the repository root using Python 3.11. The CPU example requires no scans, clinical records, or external services.

```bash
git clone https://github.com/InfoLab-SKKU/5DfCF.git
cd 5DfCF
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python train.py smoke --output-dir runs/smoke --omit-visit --profile 2
python -m unittest discover -s tests -v
```

The example trains a two-stage network for one epoch on 20 artificial participants. It saves the checkpoint with the lowest validation loss, reloads it, and scores the three held-out participants. Check `runs/smoke/metrics.json` and `runs/smoke/predictions.csv`. Each training or evaluation command needs a new output directory.

To repeat evaluation from disk and to test low-rank adaptation on the synthetic checkpoint:

```bash
python train.py evaluate --checkpoint runs/smoke/best.pt \
  --manifest runs/smoke/synthetic/manifest.csv --data-root runs/smoke/synthetic \
  --output-dir runs/reloaded
python train.py adapt --checkpoint runs/smoke/best.pt --rank 4 --epochs 1 \
  --manifest runs/smoke/synthetic/manifest.csv --data-root runs/smoke/synthetic \
  --output-dir runs/smoke-lora
```

## Architecture

![5DfCF stages, within-scan attention, and the Period CrossFormer Block](readme_files/architecture.png)

Each input subsequence has shape `[B, P, T, H, W, D]`. Here `P` counts longitudinal input positions and `T` counts frames **per subsequence per position**. The Base and Tiny presets use 40 retained BOLD frames per scan, split into 20 nonoverlapping subsequences of two consecutive frames. Stacking the same subsequence index across five positions gives a model input of shape `[B, 5, 2, 96, 96, 96]`. Several positions can contain the same scan.

1. **5D cross-scale embedding.** Apply parallel 3D convolutions to each frame. The first stage uses kernel side lengths 4, 8, 16 and 32, stride 4, and channel fractions 1/2, 1/4, 1/8 and 1/8. Subsequent stages take the preceding stage's output and use kernels of side 2 and 4 with stride 2.
2. **Within-scan attention.** Share the 4D block across all input positions at a stage. Each repetition applies short-distance attention (SDA) followed by long-distance attention (LDA). The subblocks normalize before adding spatial and temporal embeddings. Attention and the feed-forward network each have a residual connection.
3. **Cross-visit attention.** Apply one Period CrossFormer Block (PCB) per stage. Stack positions in order, apply a shared spatial convolution per frame and position, then normalize, add visit embeddings and apply windowed 5D attention. Stage-level skip connections are optional and disabled for Base.
4. **Participant prediction.** Global average pooling and a linear classifier produce two logits per subsequence. Average logits over the 20 subsequences, then compute probabilities and the predicted class once per participant.

| Backbone | Stage widths | SDA–LDA repetitions | Group sizes | LDA intervals |
|---|---|---|---|---|
| Base | 96, 192, 384, 768 | 2, 2, 18, 2 | 7, 7, 7, 7 | 8, 4, 2, 1 |
| Tiny | 64, 128, 256, 512 | 1, 1, 8, 6 | 7, 7, 7, 7 | 8, 4, 2, 1 |

| Contiguous groups within scans (Fig. 1b) | Strided groups within scans (Fig. 1c) |
|---|---|
| ![4D-SDA](readme_files/sda.png) | ![4D-LDA](readme_files/lda.png) |

[Cross-visit grouping (Fig. 1d)](readme_files/pcb.png) · [Cross-scale embedding (Fig. 2)](readme_files/embedding.png) · [Model implementation](models/five_d.py) · [Presets](configs/longitudinal/)

## Data preparation

ADNIMERGE and participant-level imaging metadata are subject to data-use restrictions. Obtain access through [ADNI](https://adni.loni.usc.edu/) and supply authorized local exports. Keep source files, participant-level derivatives, splits, checkpoints and predictions in access-controlled storage. The commands below write to the ignored `runs/` directory.

### 1. Prepare the ADNI CSV manifest

```bash
python prepare_adni_csv.py \
  --adnimerge /path/to/ADNIMERGE.csv \
  --imaging-csv /path/to/imaging_metadata.csv \
  --cohort-csv /path/to/private_cohort.csv \
  --output runs/manifest.csv
python train.py split --manifest runs/manifest.csv --split-seed 42 --output-dir runs/split
```

For a fixed cohort, supply the study roster or visit table with `--cohort-csv`. The script reads only the `PTID` column from this file and checks that every listed participant has eligible inputs. To verify the class totals as well, pass `--expected-counts SMCI PMCI` with the two participant counts from the study protocol. The checks run before the script writes the manifest. Keep the roster and both source exports on the authorized server.

The script matches clinical and imaging records by PTID and calendar month. Beginning with the latest matched month, it looks back four years and selects visits at least 365 days apart, measured between the first days of the matched months. Participants must have at least two selected visits. A pMCI history must include MCI followed by dementia, with both diagnoses represented among the selected visits. Only MCI scans acquired strictly before the first recorded dementia diagnosis enter pMCI model inputs.

The last of the `P` annual input positions corresponds to the year of the latest eligible scan. Each position uses the first eligible scan acquired in or after its target year. Repeated scans retain their original IDs and acquisition dates. The number of positions does not change the visit selection window. Use the same `--positions` for manifest generation and training.

Use the generated `runs/manifest.csv` for splitting, training and evaluation. The loader requires the cutoff and position fields.

### 2. Prepare aligned volumes

Session-level NIAK processing and cross-visit registration are upstream steps. Supply registered NIfTI files named `<Image Data ID>.nii.gz` in the same anatomical space, with axes `[H,W,D,total_frames]`. Conversion normalizes nonbackground voxels across each scan, fills background with the minimum normalized foreground intensity and center crops or pads each spatial axis. The loader also accepts equivalent float32 `<Image Data ID>.npy` files with time first.

```bash
# 40 retained BOLD frames per scan, with 2 frames in each of 20 subsequences.
python train.py convert --config tiny --frames 2 --manifest runs/manifest.csv \
  --data-root /path/to/aligned_nifti --output-dir runs/volumes
```

Set `--frames` to the number of frames per subsequence. The converter expects exactly `frames × subsequences` retained frames per scan. The data loader reads consecutive, nonoverlapping subsequences.

## Training and evaluation

The examples below assume the converted 40-frame inputs above and a CUDA device. Set `--device cpu` for CPU execution. Base and Tiny require substantially more memory than the smoke preset. Start with a small batch and choose a batch size appropriate for the hardware.

```bash
python train.py train --config tiny --frames 2 --manifest runs/manifest.csv \
  --data-root runs/volumes --device cuda --batch-size 1 --split-file runs/split/split.json --seed 42 \
  --output-dir runs/tiny42
python train.py evaluate --checkpoint runs/tiny42/best.pt \
  --manifest runs/manifest.csv --data-root runs/volumes --device cuda \
  --batch-size 1 --profile 10 --output-dir runs/tiny42-test
python train.py adapt --checkpoint runs/tiny42/best.pt --rank 4 \
  --manifest runs/manifest.csv --data-root runs/volumes --device cuda \
  --batch-size 1 --output-dir runs/tiny42-lora
# Optional site holdout. Set SITE_ID to the site prefix in your local manifest.
python train.py train --config base --frames 2 --site "${SITE_ID:?Set SITE_ID to the held-out site prefix}" --omit-visit \
  --manifest runs/manifest.csv --data-root runs/volumes --device cuda \
  --batch-size 1 --output-dir runs/base-site
```

- **Splits.** Stratified 70/15/15 splitting operates on participant IDs before oversampling. The partition uses `--split-seed` (default 42), independently of the training seed. To reuse an exact partition, supply its local `split.json` with `--split-file` during training. Each participant must appear exactly once across training, validation and test sets. Site holdout uses the PTID site prefix and reserves all participants at that site for testing. The checkpoint stores the split, manifest digest, configuration and weights. Evaluation and adaptation restore that split and reject a changed manifest.
- **Training.** Default settings are Adam, learning rate 0.0001 halved every 20 epochs, batch size 16 and at most 100 epochs. The examples override batch size. Early stopping monitors participant-level validation cross-entropy. `--no-smote` disables training-only interpolation. `--skip` adds stage-level residual connections.
- **Metrics.** The positive class is pMCI. Classification metrics in `metrics.json` are fractions. `predictions.csv` contains one row per participant.
- **Inference timing.** After warm-up, `--profile N` measures throughput over N forward passes on a batch already on the device. It then times each test participant once, including all subsequence batches and the final averaging of logits. The `test.inference` entry in `metrics.json` reports the mean in `measured_seconds_per_participant`, the number of participants in `participants_timed` and throughput in `subsequences_per_second`. Timing excludes data loading and transfer to the device. On CUDA, `peak_allocated_gib` reports peak memory allocated by PyTorch during the throughput benchmark.
- **Missing visits.** `--omit-visit` removes every copy of one randomly selected scan per eligible participant and refills from the next scan, or the preceding scan at the end. Compare `paired_original` with `paired_omitted`. The paired analysis requires at least two distinct eligible scans per participant. Sorting participants by ID and using a fixed omission seed (42) keeps the omitted scans consistent across model runs for the same manifest and split. The `omission_excluded` field records how many participants were excluded.
- **Repeated runs.** Keep the manifest, participant split, model and training settings fixed. Repeat the training command with `--seed 43` and `--seed 44`, writing to `runs/tiny43` and `runs/tiny44`. The training seed controls initialization, minibatch order and SMOTE sampling. Run `python summarize.py runs/tiny42 runs/tiny43 runs/tiny44` to check the split, test labels, settings and seeds. The script rejects repeated seeds and checkpoint re-evaluations. It reports each metric’s mean and sample standard deviation across runs on one split, with values expressed as percentages.

### Participant-level uncertainty

Each test result in `metrics.json` includes the number evaluated and the number classified correctly for each class. `accuracy_ci95` gives the two-sided 95% Clopper–Pearson interval for that test accuracy, expressed as fractions. The interval assumes independent participants and a fixed classifier. It does not measure variation across training runs.

```bash
# Example with synthetic counts (15 correct predictions out of 20).
python participant_stats.py interval 15 20

# Example with paired synthetic predictions from Quick start.
python participant_stats.py paired runs/smoke/paired.csv runs/smoke/omitted.csv
```

The paired command matches rows by `PTID` and checks that both files contain the same participants and labels. It reports the accuracy difference (first minus second, in percentage points), discordant counts and a two-sided exact McNemar test. Use predictions from the same held-out participants in a single run. Aggregate accuracies alone cannot determine the discordant counts.

## Reference implementation choices

The YAML files expose the input dimensions, attention windows and stage settings. Edge windows mask padding, and strided groups can become singletons on short axes. The PCB uses a shared 3³ convolution and a feed-forward hidden width of `P × stage_width`. LoRA learns low-rank updates on combined query/key/value projections and trains the classifier while freezing the rest of the checkpoint. The reference defaults for weight decay and patience are 0.00001 and 10 epochs.

The SMOTE implementation selects up to five nearest minority participants using spatially subsampled trajectories. It interpolates the full input with a fixed neighbor and coefficient across all subsequences of each synthetic participant.

Each training run records the total and trainable parameter counts. The repository includes training and evaluation scripts for 5DfCF. It does not include pretrained checkpoints, registration software or training scripts for the comparison models.

## Manuscript results

We evaluated each run on the same held-out ADNI participants, treating pMCI as the positive class. Table 4 reports each metric as the mean ± sample standard deviation of the three run-level values.

| ADNI benchmark, selected models | Accuracy (%) | Precision (%) | Recall (%) | F1 (%) | Training (h) | Parameters (M) |
|---|---:|---:|---:|---:|---:|---:|
| ACI-FBN, Full Asynch, six ROIs | 91.0 ± 1.6 | 81.4 ± 16.4 | 88.9 ± 19.2 | 82.5 ± 2.9 | 101.5 | 190.40 |
| BNT | 89.2 ± 2.7 | 77.8 ± 19.4 | 88.9 ± 19.2 | 80.0 ± 1.8 | 56.6 | 127.64 |
| SwiFT | 91.9 ± 2.7 | 83.7 ± 15.5 | 88.9 ± 19.2 | 83.9 ± 5.3 | 65.7 | 150.01 |
| 5DfCF Base | 94.6 ± 0.0 | 90.2 ± 9.2 | 88.9 ± 11.1 | 88.8 ± 1.3 | 67.1 | 150.74 |

5DfCF and SwiFT each identified an average of eight of the nine pMCI cases per run. On average, 5DfCF produced one false positive per run and SwiFT produced two. Mean accuracy and F1 were 2.7 and 4.9 percentage points higher for 5DfCF, respectively. Training took 1.4 hours longer with 0.73 million more parameters. The [training curves](readme_files/fig_4.png) show training accuracy and loss over 100 epochs.

| Separate efficiency comparison (Table 14) | Accuracy (%) | F1 (%) | Training (h) | Total parameters (M) | Peak inference memory (GiB) | Throughput (subsequences/s) | Measured inference time (s/participant) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Base | 94.6 | 90.0 | 67.1 | 150.74 | 1.85 | 4.0 | 5.02 |
| Tiny | 91.9 | 84.2 | 19.2 | 75.04 | 0.90 | 8.5 | 2.35 |
| Tiny+LoRA | 89.2 | 80.0 | 15.7 | 75.22 | 0.83 | 11.1 | 1.81 |

Table 14 reports one run per configuration. Each inference time covers 20 subsequences per participant. Compared with Base, Tiny used 50.2% fewer parameters, took 71.4% less time to train and reduced measured inference time by 2.67 s per participant (53.2%), with one fewer correct classification. Tiny+LoRA added 0.18 million parameters to Tiny, shortened training by 3.5 hours and reduced inference time by a further 0.54 s per participant (23.0%), with one additional false positive.
