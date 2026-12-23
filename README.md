# Shaped labels

Shaped labels are hard labels that are chosen together so that their errors cancel in the averages that learning algorithms form. This repository contains the method, the comparison rules and the experiments.

## Requirements

- Python 3.10 or later and a C compiler (`gcc`)
- `pip install -r requirements.txt`

The C library `src/libcore.so` is built automatically at the first import. To build it by hand:

```bash
gcc -O3 -march=native -ffast-math -shared -fPIC src/core.c -o src/libcore.so -lm
```

## Shaped labels for your own data

```python
import sys; sys.path.insert(0, "src")
from shaping import shaped_labels
q = shaped_labels(X, y, seed=0)   # X: n x p array of inputs, y: values in [0, 1], q: 0 or 1 for every example
```

## Experiments

```bash
python run_experiments.py                     # all experiments
python run_experiments.py comparison images   # selected experiments
```

The public data sets are downloaded to `data/` at the first use, and the results are written to `results/`.

| Name | File | Content |
|---|---|---|
| `map` | `src/exp_map.py` | House prices on the map of California (Figure 1) |
| `response` | `src/exp_response.py` | Response of learners to patterns of different frequency (Figure 2) |
| `scaling` | `src/exp_scaling.py` | Averaged coin flips and number of training examples (Figure 4(c) to (e)) |
| `comparison` | `src/exp_comparison.py` | 11 rules for hard labels and subtractive dither on 24 data sets (Figures 4(a), 4(b) and 5) |
| `images` | `src/exp_images.py` | Convolutional networks (Figure 6) |
| `variants` | `src/exp_variants.py` | Training time, sample size, training loss, variants and compressed labels (Figure 7) |
| `additional_learners` | `src/exp_additional_learners.py` | Four additional learners (Supplementary Table 8) |

`src/shaping.py` and `src/core.c` contain the averaging model and the search, and `src/comparison_rules.py` contains the comparison rules, which were implemented from the cited publications.

## Parameters

The parameters of shaped labels and of the comparison rules were selected on the data sets houses, fried, mv and house 8L. The weights of the averaging model for images were selected by the test performance on MNIST (angles) and Fashion-MNIST (ten classes).

## Data

- 24 data sets of the Penn Machine Learning Benchmarks, https://github.com/EpistasisLab/pmlb
- MNIST, Fashion-MNIST and notMNIST in the MNIST file format

Small numerical differences between computers can occur because of different linear algebra libraries. The shaped labels for images depend on the features of a trained network, and the angle errors can therefore change slightly, by about 0.1 to 0.2 degrees.
