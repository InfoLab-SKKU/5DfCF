# Model source

[FiveDfCF](five_d.py) processes one batch of longitudinal subsequences. [build.py](build.py) loads the [longitudinal presets](../configs/longitudinal/) or a configuration dictionary. The [training entry point](../train.py) averages logits across subsequences at inference.

```python
import torch
from models import build_model

model = build_model("smoke").eval()
with torch.inference_mode():
    logits = model(torch.randn(1, *model.input_shape))
assert logits.shape == (1, 2)
```

[5DfCF.py](5DfCF.py) forwards CLI arguments to the same entry point. The older 2D Crossformer and utilities remain for historical reference. The longitudinal model does not import them. See the [CPU example](../README.md#quick-start) for training and evaluation.
