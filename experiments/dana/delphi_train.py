# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Run a Delphi (Marin AdamH scaling suite) config on GPU with plain Levanter.

The model, optimizer, schedule, data-loader and trainer settings are copied verbatim from
marin experiments/references/train_delphi_seeds.py (commit ded26b4). Only these differ:
  * data comes from local raw files listed in a manifest (Levanter builds the caches),
  * no Marin executor / Iris / TPU resources: plain `levanter.main.train_lm.main`,
  * wandb entity/project/mode and checkpoint paths are ours,
  * optional smoke overrides (--steps, --max-eval-batches, --per-device).

Manifest (JSON): {component_name: {"train": [urls], "val": [urls], "weight": w, "text_key": "text"}}.
Components with weight 0 are validation-only (Paloma / uncheatable in the real mixture).
"""

import argparse
import json
import os
from dataclasses import dataclass
from datetime import timedelta

import jmp
from levanter.callbacks.profiler import ProfilerConfig
from levanter.callbacks.watch import WatchConfig
from levanter.checkpoint import CheckpointerConfig
from levanter.data.text.datasets import DatasetComponent, LmDataConfig, UrlDatasetSourceConfig
from levanter.data.text.formats import TextLmDatasetFormat
from levanter.layers.attention import AttentionBackend
from levanter.layers.rotary import Llama3RotaryEmbeddingsConfig
from levanter.main import train_lm
from levanter.main.train_lm import TrainLmConfig
from levanter.models.qwen import Qwen3Config
from levanter.optim.adamh import AdamHConfig
from levanter.store.cache import CacheOptions
from levanter.tracker.wandb import WandbConfig
from levanter.trainer import TrainerConfig
from levanter.utils.activation import ActivationFunctionEnum
from levanter.utils.mesh import MeshConfig

# Byte-identical to meta-llama/Meta-Llama-3.1-8B except two renamed reserved special tokens.
TOKENIZER = "marin-community/marin-tokenizer"
SEQUENCE_LENGTH = 4096


@dataclass(frozen=True)
class ModelSpec:
    hidden_dim: int
    num_layers: int
    num_heads: int
    intermediate_dim: int
    batch_size: int
    num_train_steps: int
    learning_rate: float
    adam_lr: float
    beta2: float
    epsilon: float


# Copied from train_delphi_seeds.MODELS (TPU fields dropped).
MODELS = {
    "3e18": ModelSpec(
        1024, 11, 8, 4096, 8, 37335, 0.00275999052746201, 0.00033154735825338737, 0.9999, 3.6604122149949323e-8
    ),
    "9e18": ModelSpec(
        1152, 12, 9, 4608, 16, 44317, 0.003011461785505323, 0.000304311605183897, 0.9999, 3.988017477238883e-8
    ),
    "2e19": ModelSpec(
        1408, 15, 11, 5632, 16, 55125, 0.002820610414485248, 0.0002728525996258053, 0.9999, 4.4478227499549274e-8
    ),
    "3e19": ModelSpec(
        1536, 16, 12, 6144, 32, 38014, 0.0036221806669679214, 0.0003285714083231954, 0.9999, 3.693565445007487e-8
    ),
    "5e19": ModelSpec(
        1664, 17, 13, 6656, 32, 56177, 0.0032217113312772803, 0.000270286256418283, 0.9999, 4.490054418904255e-08
    ),
    "9e19": ModelSpec(
        1792, 18, 14, 7168, 64, 40283, 0.004089070809779834, 0.0003191861039276992, 0.9999, 3.802170536455749e-8
    ),
    "2e20": ModelSpec(
        2048, 21, 16, 8192, 64, 56477, 0.003694876216643079, 0.0002695686680789442, 0.9999, 4.502006886217921e-8
    ),
    "3e20": ModelSpec(
        2304, 23, 18, 9216, 128, 35510, 0.004878221521523273, 0.00033996075743610645, 0.99980001, 3.5698237912888785e-8
    ),
    "hid512": ModelSpec(512, 6, 4, 2048, 32, 38150, 0.004454772721, 0.000463862, 0.9999, 2.616295e-08),
    # d1024-L11 at B=16, 3.67B tokens: hparams of the ladder run isoflop-9e+18-d1024-L11-B16-adamh_scaling_v6 (paloma 3.392)
    # Delphi ladder anchors (exact settings of the W&B runs isoflop-3e+18-d768-L8-B16 / -9e+18-d896-L10-B32 / -3e+18-d512-L6-B32)
    "d768": ModelSpec(768, 8, 6, 3072, 16, 33965, 0.003261660643752264, 0.0003476062231157549, 0.9999, 3.4913068849054065e-08),
    "d896": ModelSpec(896, 10, 7, 3584, 32, 36079, 0.003679420694095519, 0.00033727074080143194, 0.9999, 3.5982961258845364e-08),
    "d512": ModelSpec(512, 6, 4, 2048, 32, 32844, 0.0037845829424083, 0.0003534893237253991, 0.9999, 3.433201283733141e-08),
    "d1024": ModelSpec(1024, 11, 8, 4096, 16, 56003, 0.0028072831112969624, 0.00027070728442951073, 0.9999, 4.4830710874941697e-08),
    "6e20": ModelSpec(
        2432, 24, 19, 9728, 128, 57061, 0.004231208493199293, 0.0002681844758689343, 0.99980001, 4.5252432903428175e-08
    ),
}


def data_config(manifest: dict, cache_root: str) -> LmDataConfig:
    components, weights = {}, {}
    for name, spec in manifest.items():
        fmt = TextLmDatasetFormat(text_key=spec.get("text_key", "text"))
        cache_dir = os.path.join(cache_root, name)
        source = UrlDatasetSourceConfig(
            cache_dir=cache_dir,
            format=fmt,
            tags=[],
            train_urls=list(spec.get("train", [])),
            validation_urls=list(spec.get("val", [])),
        )
        components[name] = DatasetComponent(
            source=source, cache_dir=cache_dir, format=fmt, pack=None, split="validation", flat_cache=False, tags=[]
        )
        weights[name] = float(spec.get("weight", 0.0))
    return LmDataConfig(
        tokenizer=TOKENIZER,
        cache_dir=None,
        components=components,
        train_weights=weights,
        auto_build_caches=True,
        cache_options=CacheOptions(batch_size=128),
        shuffle=True,
        permutation_type="feistel",
        block_cross_document_attention=True,
        enforce_eos=True,
        mixture_block_size=2048,
        stop_strategy="restart",
        shuffle_before_trainval_split=True,
    )


def build_config(args) -> TrainLmConfig:
    spec = MODELS[args.slug]
    # Flags of this script that other entry points (dana_train.py) may not define.
    for k, v in dict(lr=None, adam_lr=None, batch_size=None, epsilon=None, beta2=None, warmup_steps=None, decay_steps=None, keep_every=None, keep_until=None,
                     initialize_from=None, wandb_group=None, tags=[], no_grad_ckpt=False, ckpt_root=None, beta1=0.9, z_loss=1e-7).items():
        if not hasattr(args, k):
            setattr(args, k, v)
    steps = args.steps or spec.num_train_steps
    lr = args.lr if args.lr is not None else spec.learning_rate
    adam_lr = args.adam_lr if args.adam_lr is not None else spec.adam_lr
    warmup = args.warmup_steps if args.warmup_steps is not None else 0.1
    decay = args.decay_steps if args.decay_steps is not None else 0.2
    keep = [dict(every=args.keep_every, until=args.keep_until)] if args.keep_every else [dict(every=10000)]
    run_id = args.run_id or f"delphi-{args.slug}-seed{args.seed}"
    model = Qwen3Config(
        hidden_dim=spec.hidden_dim,
        intermediate_dim=spec.intermediate_dim,
        num_layers=spec.num_layers,
        num_heads=spec.num_heads,
        num_kv_heads=spec.num_heads,
        head_dim=None,
        max_seq_len=SEQUENCE_LENGTH,
        activation_function=ActivationFunctionEnum.silu,
        initializer_range=0.02,
        layer_norm_epsilon=1e-5,
        tie_word_embeddings=False,
        hybrid_norm=False,
        input_embedding_norm=False,
        use_qk_norm=False,  # Qwen3 enables QK norm in attention_config regardless (as in Delphi)
        use_bias=False,
        use_layer_norm_weight=True,
        upcast_attn=False,
        scan_layers=True,
        gradient_checkpointing=not args.no_grad_ckpt,
        attn_backend=AttentionBackend.NVTE_PACKED if args.attn_backend == "nvte" else AttentionBackend.JAX_FLASH,
        flash_attention_block_size=None,
        reference_checkpoint="NousResearch/Llama-2-7b-hf",
        tokenizer=None,
        use_sliding_window=False,
        sliding_window=4096,
        rope=Llama3RotaryEmbeddingsConfig(
            theta=500000, factor=8, low_freq_factor=1, high_freq_factor=4, original_max_position_embeddings=8192
        ),
    )
    optimizer = AdamHConfig(
        learning_rate=lr,
        adam_lr=adam_lr,
        beta1=args.beta1,
        beta2=args.beta2 if args.beta2 is not None else spec.beta2,
        epsilon=args.epsilon if args.epsilon is not None else spec.epsilon,
        max_grad_norm=0.1,
        weight_decay=0.1,
        lr_schedule="linear",
        warmup=warmup,
        decay=decay,
        min_lr_ratio=0.0,
        rewarmup=0.0,
    )
    per_device = args.per_device if args.per_device else -1
    out = os.path.join(args.out_root, run_id)
    trainer = TrainerConfig(
        seed=args.seed,
        id=run_id,
        tracker=WandbConfig(
            entity=args.wandb_entity,
            project=args.wandb_project,
            id=run_id,
            name=run_id,
            mode=args.wandb_mode,
            resume="allow",
            tags=[f"slug={args.slug}", "delphi-repro", "gpu", *args.tags],
            group=args.wandb_group,
            save_code=False,
        ),
        mp=jmp.get_policy("p=f32,c=bf16,o=bf16"),
        train_batch_size=args.batch_size or spec.batch_size,
        per_device_parallelism=per_device,
        per_device_eval_parallelism=per_device,
        num_train_steps=steps,
        allow_nondivisible_batch_size=True,
        mesh=MeshConfig(
            axes={"data": -1, "model": 1, "replica": 1},
            dcn_axes={"replica_dcn": -1},
            batch_axis_name="batch",
            compute_mapping={
                "token": ["replica_dcn", "replica", "data"],
                "token_repeat": ["replica_dcn", "replica", "data"],
            },
            param_mapping={"embed": "data"},
        ),
        use_explicit_mesh_axes=False,
        jax_config={"jax_softmax_custom_jvp": True, "jax_threefry_partitionable": True},
        require_accelerator=True,
        steps_per_eval=args.steps_per_eval,
        max_eval_batches=args.max_eval_batches,
        watch=WatchConfig(
            watch_targets=["grads", "params"],
            interval=10,
            include_norms=True,
            include_per_parameter_norms=True,
            include_histograms=False,
            split_scan_layers=True,
        ),
        profiler=ProfilerConfig(enabled=False, start_step=5, num_steps=25, perfetto_link=False),
        checkpointer=CheckpointerConfig(
            base_path=os.path.join(args.ckpt_root or args.out_root, run_id, "checkpoints"),
            keep=keep,
            save_interval=timedelta(minutes=args.ckpt_minutes),
            append_run_id_to_base_path=False,
            delete_old_temp_checkpoints=True,
            keep_last_temporary_checkpoints=1,
        ),
        initialize_from=args.initialize_from,
        load_checkpoint=None,
        load_checkpoint_path=None,
        allow_partial_checkpoint=False,
    )
    with open(args.manifest) as f:
        manifest = json.load(f)
    return TrainLmConfig(
        data=data_config(manifest, args.cache_root),
        trainer=trainer,
        model=model,
        optimizer=optimizer,
        train_seq_len=SEQUENCE_LENGTH,
        data_seed=None,
        z_loss_weight=args.z_loss,
        initialize_from_hf=False,
        initialize_from_checkpoint_path=None,
        initialize_model_from_checkpoint_path=None,
        use_hf_model_config=False,
        pad_tokenizer_to_match_model=False,
        hf_save_steps=None,
        hf_upload=None,
        merged_hf_upload=None,
        eval_harness=None,
        eval_harness_steps=10000,
        log_entropy=False,
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--slug", default="3e18", choices=sorted(MODELS))
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--run-id", default=None)
    p.add_argument("--manifest", required=True)
    p.add_argument("--cache-root", required=True)
    p.add_argument("--out-root", required=True)
    p.add_argument("--ckpt-root", default=None, help="checkpoint root (default: out-root); eval_metrics.jsonl is written there too")
    p.add_argument("--steps", type=int, default=None, help="override num_train_steps (smoke only; changes the schedule)")
    p.add_argument("--per-device", type=int, default=None, help="per-device microbatch; default = whole batch")
    p.add_argument("--steps-per-eval", type=int, default=1000)
    p.add_argument("--max-eval-batches", type=int, default=None)
    p.add_argument("--ckpt-minutes", type=float, default=10.0)
    p.add_argument("--wandb-entity", default="ep-rmt-ml-opt")
    p.add_argument("--wandb-project", default="delphi_dev")
    p.add_argument("--wandb-mode", default="offline")
    p.add_argument("--attn-backend", choices=("jax_flash", "nvte"), default="nvte")
    p.add_argument("--lr", type=float, default=None, help="hyperball (matrix) lr; default = the spec's")
    p.add_argument("--batch-size", type=int, default=None, help="sequences per step; default = the spec's")
    p.add_argument("--epsilon", type=float, default=None, help="Adam epsilon; default = the spec's")
    p.add_argument("--beta2", type=float, default=None, help="Adam beta2; default = the spec's")
    p.add_argument("--beta1", type=float, default=0.9, help="Adam beta1 (Delphi default 0.9)")
    p.add_argument("--z-loss", type=float, default=1e-7, help="z-loss weight (Delphi default 1e-7)")
    p.add_argument("--adam-lr", type=float, default=None, help="Adam lr for embeddings/norms; default = the spec's")
    p.add_argument("--warmup-steps", type=int, default=None, help="absolute warmup steps (default 10%% of steps)")
    p.add_argument("--decay-steps", type=int, default=None, help="absolute linear-decay steps (default 20%% of steps)")
    p.add_argument("--keep-every", type=int, default=None, help="permanent checkpoint every N steps")
    p.add_argument("--keep-until", type=int, default=None)
    p.add_argument("--initialize-from", default=None, help="trainer checkpoint to branch from (WSD decay branch)")
    p.add_argument("--wandb-group", default=None)
    p.add_argument("--tags", nargs="*", default=[])
    p.add_argument("--no-grad-ckpt", action="store_true", help="no rematerialisation (small models; same numerics)")
    args = p.parse_args()
    if args.attn_backend == "nvte":
        from transformer_engine.jax.sharding import MeshResource, global_shard_guard  # noqa: PLC0415

        with global_shard_guard(MeshResource()):
            train_lm.main(build_config(args))
    else:
        train_lm.main(build_config(args))


if __name__ == "__main__":
    main()
