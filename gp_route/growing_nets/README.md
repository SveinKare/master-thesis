# growing_nets

Reproduction of Kong & Sutton (2026), *Plasticity of Growing and Elastic Neural Networks in
Online Continual Learning* (arXiv:2608.01475), with the growth operator made pluggable so
random growth can be replaced by a spatial encoding.

Pure NumPy (no torch): online SGD with batch size 1 is dominated by per-op overhead, so CPU
NumPy is faster than torch here, and a GPU does not help. Parallelise over seeds/configs.

## Files

| File | Content |
|---|---|
| `data.py` | MNIST/FMNIST download (idx files), N/10-per-class subset, permuted task stream |
| `nets.py` | `CascadeNet` (SGN/AGN/AEN + two-layer variants), `FixedMLP` (F-FCNN) |
| `growth.py` | `RandomGrower` (paper), `SpatialGrower` (**placeholder**), growth schedule |
| `run.py` | One run → `results/<name>_<timestamp>.json/.txt` (config, git commit, per-task records) |
| `test_growing.py` | Finite-difference gradient checks, pruning, freezing, mask tests |

## Run (PowerShell, repo root)

```powershell
python -m growing_nets.test_growing          # run first
python -m growing_nets.run --method aen --dataset mnist --n-per-task 10000 --K 6500 --seed 0
python -m growing_nets.run --method aen --grower spatial --genome growing_nets/configs/spatial_default.json --seed 0
```

Same `--seed` ⇒ identical task sequence across methods (separate RNG), so runs are paired.

## Paper experiment matrix (both `mnist` and `fmnist`)

| Method | `--method` | N=10000 | N=40000 |
|---|---|---|---|
| F-FCNN 3×200 | `ffcnn` | ✓ | ✓ |
| SGN | `sgn` | K=6500 | K=24000 |
| AGN | `agn` | K=6500 | K=24000 |
| AEN | `aen` | K=6500, 4000, 3000 | K=24000, 12000 |
| AEN, random pruning | `aen_random` | K=6500 | K=24000 |
| Two-layer AGN | `agn2` | K=6500 | K=24000 |
| Two-layer AEN | `aen2` | K=6500, 4000, 3000 | K=24000, 12000 |

Spatial comparison: add `--grower spatial` to the growing methods (main one: `aen`).

## What the paper states (implemented as stated)

- SGD, step size 0.001, cross-entropy, one sample per update; online accuracy = correct
  predictions during training / N.
- Pool per task: first N/10 training images of each class; pixels in [0,1]; new random
  permutation per task.
- Start: linear network (inputs → outputs). A unit is added every K samples, counter reset
  per task. New unit: input from all inputs (+ all earlier hidden units unless two-layer),
  output to all outputs. Input→output connections always adaptive.
- SGN: on adding a unit, incoming weights of existing units are frozen.
- AEN: at the start of each task, prune units estimated dead on a random 5% of the task's
  samples. Random-pruning AEN: draw how many to remove (0 included), then which.
- Dormancy: fraction of hidden units outputting 0 on a random 5% of N, at task start.

## Assumptions where the paper is silent (check these)

1. **Number of tasks**: not in the text; read from the figures. Default 2000 tasks for
   N=10000 and 500 for N=40000 (assumed pairing: both give 20M samples).
2. **Number of seeds / error bars**: not stated.
3. **Initialisation**: paper says "e.g., Kaiming or uniform". Default: PyTorch `nn.Linear`
   rule, U(±1/√fan_in), for the initial linear net, new-unit incoming weights and bias, and
   new outgoing weights (fan_in = output-layer fan-in after the addition). `--init kaiming_normal` available.
4. **Sample order within a task**: shuffled per task.
5. **Dormancy for AEN**: logged both before pruning (`dormancy_pre`) and after pruning on an
   independent 5% sample (`dormancy_post`). The paper's "hovers around 0%" suggests the
   post-pruning value; `dormancy_post` on the same sample would be exactly 0.
6. **Random-pruning count**: uniform over 0..H.
7. **Connections**: counted as weights, excluding biases.
8. **F-FCNN**: only 3×200 is given explicitly (Fig. 4); other depths/widths in Fig. 1 unknown.
9. **Biases**: hidden and output units have biases.

## Spatial grower: placeholder, replace with your encoding

`SpatialGrower.new_unit` returns a `UnitSpec` (incoming/outgoing weights and masks). Current
version: unit position from a Gaussian mixture (genome), each candidate connection
(input→unit, earlier unit→unit, unit→output) sampled with probability
`p_max·exp(-d²/2σ²)`; at least one incoming and one outgoing connection guaranteed;
connections are fixed for the unit's lifetime. Weight scale uses the actual fan-in, so
the only difference from `RandomGrower` is connectivity.

Caveats for interpreting results:
- **Permutation removes input locality.** Input position i holds a different pixel each task,
  so input-side spatial structure is equivalent to a random sparse mask. Spatial structure
  can only matter through hidden–hidden and hidden–output wiring, and through sparsity itself.
- So a needed control: **`--grower spatial_shuffled`** samples masks spatially, then permutes
  them, giving identical per-unit connection counts without spatial placement. If spatial
  ≈ shuffled, the effect is sparsity, not space.
- Cascade order (creation order) keeps the graph acyclic; spatial wiring is restricted to
  earlier → later units.

## Runtime

Cost per sample grows with H (the cascade is computed unit by unit). AEN stays small and
is fast; AGN/SGN grow by K-dependent units per task and slow down steadily, as the paper notes.
Run one short config first (`--n-tasks 5`) to measure seconds/task before scheduling sweeps.
