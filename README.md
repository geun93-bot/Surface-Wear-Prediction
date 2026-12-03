# Recursive Multi-Step Prediction of Worn Surface Evolution from Height-Map Histories with Increment Filtering

Hyeonggeun Jo<sup>†</sup>, Ilkwang Jang<sup>†</sup>, Yong Hoon Jang

School of Mechanical Engineering, Yonsei University, Seoul, Republic of Korea

<sup>†</sup> Equal contribution

## Contents

- `models/architectures.py`: the three forecasting networks of the paper (ConvLSTM encoder–decoder, stacked-frame convolutional network, pixel-wise LSTM), TensorFlow 2.15.1.
- `data/`: simulated height-map trajectories of the 31 surfaces.

## Data

| Item | Value |
|---|---|
| Surfaces | 31: training TR01–TR16, validation VA01–VA02, test TE01–TE13 (`data/surfaces.csv`) |
| Simulation | Elastic rough surface (E = 130 GPa, ν = 0.33, Sq = 2.000 µm) against a rigid flat, normal load 10 N, elastic contact with local Archard wear (k = 1.0 × 10⁻¹³ m³/(N·m), 0.25 mm sliding per update), 10,000 cycles |
| Grid | 128 × 128 points over 5 mm × 5 mm, spacing 5 mm/127 = 39.37 µm, non-periodic |
| File | `data/<split>/<ID>_profile_f32_tmajor.npy.xz`: xz-compressed NumPy array |
| Array | float32, shape (10001, 128, 128) = (frame, grid, grid), heights in metres |
| Frames | frame 0 is the initial surface; frame f ≥ 1 is the surface after f + 1 wear updates |

The networks take three height maps 500 frames apart, each divided by the maximum height of frame 0 of the same surface, and predict the next three.

Load one surface:

```python
import lzma
import numpy as np

with lzma.open("data/training/TR01_profile_f32_tmajor.npy.xz") as f:
    z = np.load(f)  # (10001, 128, 128), float32, metres
```

or decompress with `xz -dk <file>`. The SHA-256 of each decompressed `.npy` file is listed in `data/surfaces.csv`.
