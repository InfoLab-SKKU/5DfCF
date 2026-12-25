# Model configurations

Use [longitudinal/base.yaml](longitudinal/base.yaml), [longitudinal/tiny.yaml](longitudinal/tiny.yaml) or [longitudinal/smoke.yaml](longitudinal/smoke.yaml) with `train.py`. The first two specify the widths, sampling intervals and numbers of SDA–LDA repetitions in Table 2. The smoke preset is a reduced two-stage test.

`frames` counts BOLD frames per position per subsequence. `subsequences` counts sections per participant. The product must match the retained frames per scan. `period_window` is ordered by position, frame and three spatial axes. `--positions` also updates the window's position extent. Checkpoints record the resolved configuration.

The older `5DfCF/` and `5DfCF_pp/` directories contain image-model presets with a different schema. See the [reference settings](../README.md#reference-implementation-choices).
