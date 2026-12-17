# Delphi / Levanter environment on rorqual. Copy to $HOME/scratch/delphi/env.sh and edit if needed;
# every job script sources it (override the location with DELPHI_ENV=/path/to/env.sh).
export PATH=$HOME/.local/bin:$PATH
export DELPHI=$HOME/scratch/delphi                      # per-user: code, venv, runs, caches of compiled programs
export UV_PROJECT_ENVIRONMENT=$DELPHI/venv
export UV_CACHE_DIR=$DELPHI/uv-cache
export UV_PYTHON_INSTALL_DIR=$DELPHI/uv-python
export HF_HOME=$DELPHI/hf                               # tokenizer cache (filled once on a login node)
export HF_TOKEN_PATH=$HOME/.cache/huggingface/token     # written by `hf auth login`
export DELPHI_DATA=/project/rrg-epaq/shared/delphi_data # shared staged data + Levanter caches (group rrg-epaq)
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export JAX_COMPILATION_CACHE_DIR=$DELPHI/jax-cache
