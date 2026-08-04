# News for CAPT

🚀 2026.8: We have recently released CAPT, a continuous autoregressive Transformer that enables cross-dataset and cross-species transfer for calcium trace

# CAPT Continuous Model Hydra Pipeline

This repository reorganizes the continuous multi-session forecasting and decoding code into a Hydra-based project. It provides four explicit stages:

1. `pretrain`: forecasting pretraining on held-in sessions.
2. `finetune`: forecasting fine-tuning on held-out sessions, initialized from a pretrained forecasting checkpoint.
3. `decode_training`: behavior decoding head training on held-in sessions, using a frozen forecasting backbone.
4. `decode_finetune`: behavior decoding head fine-tuning on held-out sessions, initialized from the held-in decoding head.

The old monolithic scripts are not kept as `legacy` files. Their logic has been split into modules under `src/capt_hydra/`.

## 1. Installation

```bash
cd capt_hydra_modular
pip install -e .
```

Required Python packages are listed in `requirements.txt`:

```bash
pip install -r requirements.txt
```

Recommended launch style for multi-GPU runs:

```bash
torchrun --nproc_per_node=4 -m capt_hydra.run_stage stage=pretrain ...
```

Single-GPU / debug runs can use:

```bash
python -m capt_hydra.run_stage stage=pretrain ...
```

`ddp: 1` is the default for decoding, but DDP is initialized only when the process is launched with `torchrun` and `WORLD_SIZE > 1`.

## 2. Expected data format

Each session is an `.npz` file. Forecasting expects:

```text
train_padded_X, val_padded_X, test_padded_X      # [B, N, Tpad]
train_lengths,  val_lengths,  test_lengths       # [B]
train_trial_ids, val_trial_ids, test_trial_ids    # optional
```

Decoding additionally expects behavior arrays. By default it searches for one of:

```text
{split}_padded_behavior
{split}_padded_Y
{split}_padded_beh
{split}_behavior
```

with shape `[B, C, Tpad]` or `[B, Tpad, C]`.

Optional behavior length keys:

```text
{split}_behavior_lengths
{split}_y_lengths
{split}_beh_lengths
```

## 3. Registry files

The registry defines session order and therefore global session IDs and global neuron offsets.

Expected format:

```json
{
  "paths": [
    "/path/to/session_001.npz",
    "/path/to/session_002.npz"
  ]
}
```

The same registry order must be used consistently for forecasting and decoding.

## 4. Stage 1: forecasting pretraining

```bash
python -m capt_hydra.run_stage stage=pretrain \
  stage.args.data_root=/path/to/heldin/root \
  stage.args.registry_json=/path/to/heldin_registry.json \
  stage.args.out_dir=/path/to/outputs/forecast_pretrain
```

DDP example:

```bash
torchrun --nproc_per_node=4 -m capt_hydra.run_stage stage=pretrain \
  stage.args.data_root=/path/to/heldin/root \
  stage.args.registry_json=/path/to/heldin_registry.json \
  stage.args.out_dir=/path/to/outputs/forecast_pretrain
```

Important outputs:

```text
/path/to/outputs/forecast_pretrain/checkpoints/best_model_rollout.pth
/path/to/outputs/forecast_pretrain/final_rollout_metrics.json
/path/to/outputs/forecast_pretrain/val_rollout_best.npz
/path/to/outputs/forecast_pretrain/test_rollout_best.npz
```

Use no preload:

```bash
python -m capt_hydra.run_stage stage=pretrain \
  stage.args.data_root=/path/to/heldin/root \
  stage.args.registry_json=/path/to/heldin_registry.json \
  stage.args.preload=false
```

## 5. Stage 2: forecasting fine-tuning

Fine-tuning expands the session/neuron embeddings and loads the pretrained forecasting checkpoint.

```bash
python -m capt_hydra.run_stage stage=finetune \
  stage.args.heldout_root=/path/to/heldout/root \
  stage.args.registry_json=/path/to/heldin_registry.json \
  stage.args.registry_json_heldout=/path/to/heldout_registry.json \
  stage.args.init_ckpt=/path/to/outputs/forecast_pretrain/checkpoints/best_model_rollout.pth \
  stage.args.out_dir=/path/to/outputs/forecast_finetune
```

Important output:

```text
/path/to/outputs/forecast_finetune/checkpoints/best_model_rollout.pth
```

This checkpoint should be used as the frozen backbone for held-out decoding.

## 6. Stage 3: decoding pretraining on held-in sessions

Decoding always loads a forecasting checkpoint as a frozen backbone.

```bash
python -m capt_hydra.run_stage stage=decode_pretrain \
  stage.args.data_root=/path/to/global/root \
  stage.args.heldin_root=/path/to/heldin/root \
  stage.args.heldout_root=/path/to/heldout/root \
  stage.args.registry_json=/path/to/global_registry.json \
  stage.args.backbone_ckpt=/path/to/outputs/forecast_pretrain/checkpoints/best_model_rollout.pth \
  stage.args.save_dir=/path/to/outputs/decode_pretrain \
  stage.args.feature_cache_dir=/path/to/outputs/decode_pretrain/cache
```

Important outputs:

```text
/path/to/outputs/decode_pretrain/best_base.pt
/path/to/outputs/decode_pretrain/last_base.pt
/path/to/outputs/decode_pretrain/final_head.pt
/path/to/outputs/decode_pretrain/final_metrics.json
```

For a clean decoding pretraining run, leave:

```yaml
init_head_ckpt: ''
init_head_registry_json: ''
```

## 7. Stage 4: decoding fine-tuning on held-out sessions

This stage should run after:

1. forecasting pretraining,
2. forecasting held-out fine-tuning,
3. held-in decoding pretraining.

```bash
python -m capt_hydra.run_stage stage=decode_finetune \
  stage.args.data_root=/path/to/global/root \
  stage.args.heldin_root=/path/to/heldin/root \
  stage.args.heldout_root=/path/to/heldout/root \
  stage.args.registry_json=/path/to/global_registry.json \
  stage.args.backbone_ckpt=/path/to/outputs/forecast_finetune/checkpoints/best_model_rollout.pth \
  stage.args.init_head_ckpt=/path/to/outputs/decode_pretrain/best_base.pt \
  stage.args.init_head_registry_json=/path/to/heldin_registry.json \
  stage.args.save_dir=/path/to/outputs/decode_finetune \
  stage.args.feature_cache_dir=/path/to/outputs/decode_finetune/cache
```

Important outputs:

```text
/path/to/outputs/decode_finetune/best_heldout.pt
/path/to/outputs/decode_finetune/last_heldout.pt
/path/to/outputs/decode_finetune/final_head.pt
/path/to/outputs/decode_finetune/final_metrics.json
```

## 8. Config overrides

All parameters can be overridden from the command line:

```bash
python -m capt_hydra.run_stage stage=pretrain \
  stage.args.patch_len=8 \
  stage.args.context_len=40 \
  stage.args.n_layers=6 \
  stage.args.batch_size=4 \
  stage.args.epochs=200
```

You can also use the shallow `overrides` namespace:

```bash
python -m capt_hydra.run_stage stage=pretrain \
  overrides.data_root=/path/to/data \
  overrides.out_dir=/path/to/out
```

## 9. Feature cache behavior

Decoding supports feature caching:

```yaml
feature_cache_build: 1
feature_cache_use: 1
feature_cache_force: 0
feature_cache_dtype: bf16
```

Set `feature_cache_force=1` to rebuild existing cache files.

If `feature_cache_dir` is empty, cache is disabled. If it is set, the stage can build and use cached frozen-backbone features.

## 10. Common checkpoints

Typical dependency graph:

```text
pretrain/checkpoints/best_model_rollout.pth
        ↓
forecasting finetune/checkpoints/best_model_rollout.pth
        ↓
decode_pretrain/best_base.pt
        ↓
decode_finetune/best_heldout.pt
```

For decoding pretraining, use the pretraining backbone.

For held-out decoding fine-tuning, use the held-out forecasting fine-tuned backbone and the held-in decoding head.

## 11. Code layout

```text
src/capt_hydra/
  run_stage.py
  common_imports.py

  models/
    continuous_backbone.py

  data/
    continuous.py
    behavior.py

  forecasting/
    utils.py
    losses.py
    ema.py
    checkpoint.py
    ops.py
    trainer.py
    entrypoint.py

  decoding/
    utils.py
    backbone_loader.py
    heads.py
    feature_cache.py
    train_eval.py
    checkpoints.py
    entrypoint.py
```

## 12. Sanity checks

After installation, check imports:

```bash
python -m compileall src
python -m capt_hydra.run_stage --help
```

For a tiny dry run, reduce epochs and eval frequency:

```bash
python -m capt_hydra.run_stage stage=pretrain \
  stage.args.data_root=/path/to/small/root \
  stage.args.registry_json=/path/to/small_registry.json \
  stage.args.epochs=1 \
  stage.args.eval_every=1 \
  stage.args.num_workers=0 \
  stage.args.compile_model=0
```

## 📚 Citation

⭐ If you find **CAPT** useful for your research, please consider giving this repository a star and citing our paper:

```bibtex
@article{xu2026capt,
  title={CAPT: A Multi-task Continuous Autoregressive Transformer enabling Cross-dataset and Cross-species Transfer for Calcium Population Dynamics},
  author={Xu, Xinhong and Zhang, Yimeng and Zhang, Yuanlong},
  journal={arXiv preprint arXiv:2607.23258},
  year={2026}
}
```