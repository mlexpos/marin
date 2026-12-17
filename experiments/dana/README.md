# DANA on the Delphi recipe

Work branch (`dana` on [mlexpos/marin](https://github.com/mlexpos/marin), a fork of
[marin-community/marin](https://github.com/marin-community/marin)) for running Marin's
[Delphi](https://openathena.ai/blog/delphi/) scaling recipe on our own GPU clusters, then adding
long-momentum (DANA-family) scaling rules on top of it.

Delphi is a scaling suite: Qwen3 models trained with AdamH on a Nemotron-CC mixture, from 3e18 to
1e23 FLOPs. Marin publishes the final loss of every run (`eval/paloma/macro_loss`, Hugging Face
dataset `marin-community/delphi-blog-data`) and public wandb runs (`marin-community/marin`). We
adopt the recipe unchanged, so their published losses are our baseline.

This directory holds:

| File | Purpose |
|---|---|
| `delphi_train.py` | The Delphi training config, copied verbatim from `experiments/references/train_delphi_seeds.py`, run with plain `levanter.main.train_lm` on local data. |
| `stage_delphi_data.py` | Stages a sampled local copy of the Delphi training mixture and the Paloma validation sets, and builds the Levanter caches. |
| `slurm/env.rorqual.sh` | Environment for rorqual (paths for code, venv, data, caches). |
| `slurm/stage_cache.sbatch` | Builds the data caches on one CPU node. |
| `slurm/train.sbatch` | Trains one Delphi config on 1 or 4 GPUs. |

Manifest format (written by `stage_delphi_data.py plan`):
`{component: {"train": [paths], "val": [paths], "weight": w, "text_key": "text"}}`; components
with weight 0 are validation-only.

## What differs from Marin's own runs

- **Same:** model, AdamH optimizer and its per-run hyperparameters, schedule (10% warmup, constant,
  20% linear decay to 0), batch size, sequence length 4096, z-loss, data mixture weights, data
  loader (Feistel shuffle, document masking), precision (fp32 params, bf16 compute).
- **Different:**
  - Data comes from local files listed in a manifest, not Marin's private GCS caches. For each
    training component we take a uniform random sample of its files (seed 0) holding enough tokens
    for a 25B-token run with a 30% margin, so the token stream is statistically, not byte-for-byte,
    the same as theirs.
  - The tokenizer is `marin-community/marin-tokenizer`, byte-identical to Llama-3.1's except two
    renamed reserved special tokens (Delphi used the gated `meta-llama/Meta-Llama-3.1-8B`).
  - The uncheatable-eval sets are not staged. They do not enter `eval/paloma/macro_loss`; only the
    top-level `eval/macro_loss` differs.
  - No Marin executor, Iris or TPUs: one Levanter process per GPU under Slurm (or nohup).
- Seed reruns at the same budget differ by up to ~0.01 in loss at 3e18 (Marin's own runs: 3.5897,
  3.5924, 3.5950, 3.5996), so a reproduction should land within about 0.01.

## One-time setup per person (rorqual)

All commands run on a **login node** (they need internet). Compute nodes have none.

1. **Code and environment.**

       curl -LsSf https://astral.sh/uv/install.sh | sh          # installs uv to ~/.local/bin
       mkdir -p ~/scratch/delphi && cd ~/scratch/delphi
       git clone --single-branch -b dana https://github.com/mlexpos/marin.git
       cp marin/experiments/dana/slurm/env.rorqual.sh env.sh   # edit paths if needed
       source env.sh
       cd marin && uv sync --package marin-levanter --extra gpu   # several GB of wheels; a few minutes

   Do not load the `cuda` or `python` modules: the JAX and PyTorch wheels bring their own CUDA 13
   libraries, and uv brings Python 3.12.

2. **Hugging Face files the runs need offline.**

       $UV_PROJECT_ENVIRONMENT/bin/hf download marin-community/marin-tokenizer
       $UV_PROJECT_ENVIRONMENT/bin/hf download NousResearch/Llama-2-7b-hf \
           config.json tokenizer.json tokenizer.model tokenizer_config.json special_tokens_map.json

   The second is the `reference_checkpoint` named in Delphi's model config; only its small config
   and tokenizer files are read.

3. **wandb.** `wandb login` once (or reuse `~/.netrc`). Jobs log offline; sync afterwards (below).

## One-time data staging per group

The staged data and caches live in `$DELPHI_DATA` (rorqual: `/project/rrg-epaq/shared/delphi_data`,
readable by group `rrg-epaq`). **If `$DELPHI_DATA/manifest.json` and `$DELPHI_DATA/cache` already
exist, skip this section.** To stage from scratch (about 76 GB of downloads and ~170 GB of caches):

1. Accept the terms of the two gated datasets on Hugging Face, with the account you log in with:
   [allenai/paloma](https://huggingface.co/datasets/allenai/paloma) and
   [bigcode/starcoderdata](https://huggingface.co/datasets/bigcode/starcoderdata). Then, on the login
   node: `$UV_PROJECT_ENVIRONMENT/bin/hf auth login`.
2. Plan and download (login node; Nemotron-CC comes from data.commoncrawl.org):

       cd $DELPHI/marin
       S="$UV_PROJECT_ENVIRONMENT/bin/python experiments/dana/stage_delphi_data.py --root $DELPHI_DATA"
       $S plan        # writes plan.json and manifest.json; deterministic (seed 0)
       $S download    # 784 files; reruns skip complete files

3. Build the caches on a CPU node (tokenization is too heavy for a login node):

       sbatch experiments/dana/slurm/stage_cache.sbatch

   The job ends with a report of staged tokens per component against what a 25B-token run needs;
   any component marked `SHORT` would repeat data in runs that long. Rerunning `plan` with a larger
   `--train-tokens`, then `download` and the cache job, tops the sample up.

## Running

Smoke test (a few minutes on one H100; it shortens the schedule, so its loss means nothing):

    cd $DELPHI/marin
    sbatch --time=0:30:00 experiments/dana/slurm/train.sbatch --slug 3e18 --run-id smoke-$USER \
        --steps 200 --steps-per-eval 100 --max-eval-batches 10 --ckpt-minutes 2

Full runs (`--slug` is one of 3e18, 9e18, 2e19, 3e19, 5e19, 9e19, 2e20, 3e20, 6e20):

    sbatch experiments/dana/slurm/train.sbatch --slug 3e18 --seed 0
    sbatch --gpus-per-node=h100:4 --ntasks-per-node=4 --time=24:00:00 \
        experiments/dana/slurm/train.sbatch --slug 3e19 --seed 0

- Checkpoints are written every 10 minutes to `$DELPHI/runs/<run-id>/checkpoints`. Resubmitting
  the same command (same `--run-id`, or the same slug and seed) resumes from the latest one; this
  survived a SIGKILL in testing.
- The metric to compare is `eval/paloma/macro_loss` at the last step. Delphi's values for every
  IsoFLOP run are in `marin-community/delphi-blog-data` (config `delphi-ladder`), e.g. 3e18:
  3.5897 (d1024, batch 8, 37,335 steps).
- Throughput on one H100 NVL (math-slurm): 3e18 runs at 2.2-2.3 steps/s (~75k tokens/s), about
  4.5 h for the full 37,335 steps, using 17 GB of GPU memory. Cost scales with the budget.

Sync wandb from a login node when a run finishes (project and entity come from `delphi_train.py`'s
`--wandb-project` / `--wandb-entity`, default `delphi_dev` / `ep-rmt-ml-opt`):

    $UV_PROJECT_ENVIRONMENT/bin/wandb sync $DELPHI/wandb/wandb/offline-run-*

A resumed run writes a second offline directory with the same run id; sync both.

## Single GPU box without Slurm (e.g. math-slurm)

Same steps, with paths of your choice (put the venv, data and runs on fast local disk), and run
`stage_delphi_data.py cache` and `delphi_train.py` directly under `nohup`. When killing a run over
ssh, match the Python binary (`pgrep -f venv/bin/python`), not the run name: `pkill -f <name>`
also matches the ssh shell that runs it.

## Status

- math-slurm (1x H100 NVL): environment, smoke runs, checkpoint/resume verified (17 Dec 2026).
- rorqual: setup in progress; GPU driver compatibility with the CUDA 13 wheels and 4-GPU runs not
  yet verified.

## Packed attention (Transformer Engine)

Delphi runs (`delphi_train.py`, `dana_train.py`) default to `--attn-backend nvte`, the packed
Transformer Engine kernel (1.52x over JAX Flash in the benchmark below). Pass `--attn-backend
jax_flash` where Transformer Engine is not installed. Keep the backend fixed within an optimizer
comparison: the fused kernel changes BF16 rounding.

The tested setup used Python 3.12, JAX 0.11.1, CUDA 13, cuDNN 9.20 and Transformer Engine
2.21.0 on one H100 NVL. In a separate copy of the GPU environment, use a CUDA 13 toolkit
with nvcc, CCCL, cuDNN and NCCL headers, plus a C++ compiler. Set CUDA_HOME to the toolkit
and include any separate header roots in CPATH. With the environment active, build the
JAX extension against the installed JAX and CUDA 13 core. The extension's package metadata
may otherwise select the CUDA 12 core.

```bash
export CUDA_VERSION=13 CUDNN_FRONTEND_CUDART_LIB_NAME=libcudart.so.13
uv pip install pybind11 setuptools wheel ninja nvidia-cudnn-frontend==1.35.1
uv pip install --no-deps transformer-engine==2.21.0 transformer-engine-cu13==2.21.0
uv pip install --no-deps --no-build-isolation transformer-engine-jax==2.21.0
python experiments/dana/check_attention.py
```

The check covers causal masking, cross-document isolation in forward and backward passes,
and selected BF16 outputs against an FP32 calculation. The kernel expects unpadded, causal
self-attention with matching nondecreasing document IDs, at most 128 documents per row,
and no dropout. It rejects unsupported masks. Rows with 128 or more documents (Paloma
twitterAAE has up to ~290 tweets per row) switch to a descriptor sized to the row.
`check_attention_dp.py` checks such rows against a dense FP32 reference, on one GPU and
data-parallel over all GPUs (verified on 4x H100: identical to one GPU).

From the repository root, use the staged data to measure 40 updates with the original
38,014-step schedule. The benchmark stops before final evaluation. It prints a batch hash
and divides tokens by summed training step times for the last 30 updates. Compare hashes
before interpreting the timings. Use fresh IDs on each invocation.

```bash
stamp=$(date +%s)
for backend in jax_flash nvte; do
  python -m experiments.dana.benchmark_attention --slug 3e19 --seed 0 \
    --manifest "$DELPHI_DATA/manifest.json" --cache-root "$DELPHI_DATA/cache" \
    --out-root "$DELPHI/runs" --run-id "ab-$backend-$stamp" --ckpt-minutes 60 \
    --attn-backend "$backend"
done
```

In the initial paired experiment with the smoke manifest, 32 sequences of 4096 tokens per
update and gradient checkpointing enabled, JAX Flash achieved 35,736 tokens/s and packed
NVTE achieved 54,370 tokens/s (1.52×). Estimated MFU was 25.8% and 39.2% using Levanter's
model FLOPs and 835.5 dense BF16 TFLOP/s. These are warmup measurements on one GPU.

The initial experiment also compared saved states outside the timing window. Starting from
identical weights on the same 40 batches, the relative L2 difference between cumulative
parameter displacements was 0.787% (cosine 0.999969). The largest absolute loss difference
was 0.000286. The benchmark above reports timing and losses only. Long-run trajectory
equivalence remains untested.
