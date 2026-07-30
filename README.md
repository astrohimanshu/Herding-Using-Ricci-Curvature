# Herding Using Ricci Curvature

Replication of **GeomHerd** ([arXiv:2605.11645](https://arxiv.org/abs/2605.11645)) —
forward-looking herding detection via Ollivier-Ricci curvature on agent-interaction graphs.

## Setup

The environment is defined by `pyproject.toml` + `uv.lock` and managed with
[uv](https://docs.astral.sh/uv/) (Python 3.12 is pinned).

```bash
# install uv (once)
wget -qO- https://astral.sh/uv/install.sh | sh

# create/sync the environment from the lockfile
uv sync

# run anything inside the environment
uv run pytest
uv run python -c "import herding_ricci, ot, networkx"
```

`uv run` resolves and syncs automatically, so there is no venv to activate manually.

## Layout

```
herding_ricci/   Python package (pipeline implementation)
scripts/         entry points for experiments and runs
tests/           pytest suite
configs/         experiment configs (each run pins commit + config + seed)
results/         run artifacts -- gitignored, never committed
```

## Method constraints

These bind all code in this repo:

- Wasserstein-1 is computed by **exact linear programming** (`ot.emd`) over the graph
  shortest-path ground metric. The Sinkhorn approximation is never substituted.
- Edges are **binary windowed action-agreement**: agreement frequency over a window
  `Tw = 100`, sparsified at `w0 = 0.5`, graph rebuilt every `dt = 10` steps.
- Edge length is `d_t(i,j) = w_t(i,j)` (similarity-as-distance) — not `1 - w` or `-log w`.
- Lazy-walk kernel `alpha = 0.5`; sign decomposition at `kappa_pm = +/-0.1`; detectors are
  rolling-baseline CUSUM on mean positive Ollivier-Ricci curvature, and CUSUM plus
  Kendall-tau on the negative-curvature edge fraction.

Every experiment run is pinned to a commit hash, a config file, and a seed.
