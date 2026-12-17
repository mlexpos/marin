# DANA on the Delphi recipe

Work branch for running the Delphi (AdamH) scaling recipe on our own GPU clusters and adding
long-momentum (DANA-family) scaling rules on top of it. Upstream: marin-community/marin.

- `delphi_train.py`: the Delphi training config from `experiments/references/train_delphi_seeds.py`,
  copied verbatim, but run with plain `levanter.main.train_lm` on local data (a JSON manifest of raw
  files; Levanter builds the caches) instead of the Marin executor, Iris and TPUs.

Setup (single GPU node):

    uv sync --package marin-levanter --extra gpu
    uv run --no-sync python experiments/dana/delphi_train.py --slug 3e18 \
        --manifest manifest.json --cache-root CACHE --out-root RUNS

Manifest format: `{component: {"train": [urls], "val": [urls], "weight": w, "text_key": "text"}}`.
