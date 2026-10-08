"""Online permuted (Fashion-)MNIST, following Kong & Sutton (2026), Sec. 2.1.

- Pixels normalised to [0, 1].
- A task of N samples uses the first N/10 training images of each class.
- Each task applies its own random pixel permutation.
- Samples are presented one at a time (order shuffled per task; the paper does not
  state the order, see README).
"""
from __future__ import annotations

import gzip
import struct
import urllib.request
from pathlib import Path

import numpy as np

_SOURCES = {
    "mnist": [
        "https://ossci-datasets.s3.amazonaws.com/mnist/",
        "https://storage.googleapis.com/cvdf-datasets/mnist/",
    ],
    "fmnist": [
        "https://github.com/zalandoresearch/fashion-mnist/raw/master/data/fashion/",
        "http://fashion-mnist.s3-website.eu-central-1.amazonaws.com/",
    ],
}
_FILES = {"images": "train-images-idx3-ubyte.gz", "labels": "train-labels-idx1-ubyte.gz"}


def _download(name: str, fname: str, data_dir: Path) -> Path:
    path = data_dir / name / fname
    if path.exists():
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    errors = []
    for base in _SOURCES[name]:
        tmp = path.with_name(path.name + ".part")
        try:
            urllib.request.urlretrieve(base + fname, tmp)
            tmp.replace(path)
            return path
        except Exception as e:  # try next mirror
            errors.append(f"{base}{fname}: {e}")
            if tmp.exists():
                tmp.unlink()
    raise RuntimeError(
        f"Could not download {fname}. Place it manually in {path.parent}.\n" + "\n".join(errors)
    )


def _read_idx(path: Path) -> np.ndarray:
    with gzip.open(path, "rb") as f:
        magic = struct.unpack(">I", f.read(4))[0]
        ndim = magic & 0xFF
        dims = struct.unpack(">" + "I" * ndim, f.read(4 * ndim))
        return np.frombuffer(f.read(), dtype=np.uint8).reshape(dims)


def load_subset(name: str, n_per_task: int, data_dir: str | Path = "data"):
    """Return X (N, 784) float32 in [0,1] and y (N,) int64 for one task's sample pool."""
    if name not in _SOURCES:
        raise ValueError(f"dataset must be one of {list(_SOURCES)}")
    if n_per_task % 10:
        raise ValueError("n_per_task must be divisible by 10 (N/10 images per class)")
    data_dir = Path(data_dir)
    X = _read_idx(_download(name, _FILES["images"], data_dir))
    y = _read_idx(_download(name, _FILES["labels"], data_dir)).astype(np.int64)
    X = X.reshape(len(X), -1).astype(np.float32) / 255.0

    per_class = n_per_task // 10
    idx = []
    for k in range(10):
        cls = np.flatnonzero(y == k)
        if len(cls) < per_class:
            raise ValueError(f"class {k} has only {len(cls)} images, need {per_class}")
        idx.append(cls[:per_class])  # "first N/10 images ... corresponding to each class"
    idx = np.sort(np.concatenate(idx))
    return np.ascontiguousarray(X[idx]), y[idx]


TASK_TYPES = ("permuted_pixels", "permuted_labels")


class TaskStream:
    """Generates tasks. Uses its own RNG so every method sees the same tasks for a given
    seed (paired comparisons).

    permuted_pixels: new random pixel permutation per task (Kong & Sutton). Destroys
                     input-space structure.
    permuted_labels: pixels stay in place; the 10 class labels are randomly re-assigned
                     per task (class k -> perm[k]). Input-space structure is preserved,
                     so spatially local input wiring is meaningful.
    """

    def __init__(self, X: np.ndarray, y: np.ndarray, seed: int, task_type: str = "permuted_pixels"):
        if task_type not in TASK_TYPES:
            raise ValueError(f"task_type must be one of {TASK_TYPES}")
        self.X, self.y = X, y
        self.task_type = task_type
        self.rng = np.random.default_rng([seed, 0])

    def next_task(self):
        order = self.rng.permutation(len(self.y))
        if self.task_type == "permuted_pixels":
            perm = self.rng.permutation(self.X.shape[1])
            return np.ascontiguousarray(self.X[order][:, perm]), self.y[order]
        label_perm = self.rng.permutation(10)
        return np.ascontiguousarray(self.X[order]), label_perm[self.y[order]]
