# -*- coding: utf-8 -*-
from __future__ import annotations
from capt_hydra.common_imports import *
from capt_hydra.forecasting.utils import *
from capt_hydra.data.continuous import *
from capt_hydra.models.continuous_backbone import *
from capt_hydra.forecasting.losses import *
from capt_hydra.forecasting.ema import *
from capt_hydra.forecasting.checkpoint import *
from capt_hydra.forecasting.ops import *
from capt_hydra.forecasting.trainer import *

# =========================
# CLI
# =========================

def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", type=str, default="train", choices=["train", "finetune_heldout", "eval_test"])
    ap.add_argument("--data_root", type=str, default="")
    ap.add_argument("--heldout_root", type=str, default=None)
    ap.add_argument("--pattern", type=str, default="*.npz")
    ap.add_argument("--exclude_dir_prefix", type=str, nargs="*", default=["prev_"])
    ap.add_argument("--registry_json", type=str, default="")
    ap.add_argument("--out_dir", type=str, default="")
    ap.add_argument("--registry_json_heldout", type=str, default="")
    ap.add_argument("--registry_per_rank", type=int, default=1)
    ap.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "cuda"])
    ap.add_argument("--seed", type=int, default=1337)
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--heldout_epochs", type=int, default=120)
    ap.add_argument("--batch_size", type=int, default=4)
    ap.add_argument("--eval_batch_size", type=int, default=1)
    ap.add_argument("--num_workers", type=int, default=4)
    ap.add_argument("--pin_memory", action="store_true")
    ap.add_argument("--preload", dest="preload", action="store_true", default=True, help="Preload data into CPU RAM. Under DDP session sharding, each rank only preloads its own sessions.")
    ap.add_argument("--no-preload", dest="preload", action="store_false", help="Disable CPU RAM preload and use metadata-only indexing.")
    ap.add_argument("--ddp_timeout_min", type=int, default=120, help="NCCL process-group timeout in minutes.")
    ap.add_argument("--ddp_shard_mode", type=str, default="session", choices=["session", "trial"], help="session = each rank owns/preloads a balanced subset of sessions; trial = legacy DistributedSampler over all trials.")
    ap.add_argument("--session_balance_by", type=str, default="timepoints", choices=["timepoints", "trials"], help="How to balance sessions across ranks for DDP session sharding.")
    ap.add_argument("--length_bucket_width", type=int, default=32, help="Bucket width for length-aware local training sampler under session sharding.")
    ap.add_argument("--allow_ddp_full_trial_train", type=int, default=1, help="Allow train_window_T=0 under DDP. Safe when max trial length is small and session sharding is used.")
    ap.add_argument("--amp", type=int, default=1, help="Enable CUDA AMP autocast. Default 1.")
    ap.add_argument("--amp_dtype", type=str, default="bf16", choices=["bf16", "fp16", "fp32"], help="AMP dtype. bf16 is recommended on Ampere/Hopper; fp16 uses GradScaler.")
    ap.add_argument("--fused_adamw", type=int, default=1, help="Try torch.optim.AdamW(fused=True) on CUDA.")
    ap.add_argument("--ddp_gradient_as_bucket_view", type=int, default=1, help="Reduce DDP gradient memory/copy overhead when supported.")
    ap.add_argument("--ddp_static_graph", type=int, default=0, help="Experimental. Enable only if DDP logging says can_set_static_graph=True.")
    ap.add_argument("--enable_flash_sdp", type=int, default=1, help="Enable PyTorch SDPA flash backend candidate.")
    ap.add_argument("--enable_mem_efficient_sdp", type=int, default=1, help="Enable PyTorch SDPA memory efficient backend candidate.")
    ap.add_argument("--enable_math_sdp", type=int, default=1, help="Enable PyTorch SDPA math backend fallback.")
    ap.add_argument("--eval_all_neurons", type=int, default=1)
    ap.add_argument("--n_sub", type=int, default=512)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--heldout_lr", type=float, default=None)
    ap.add_argument("--min_lr", type=float, default=1e-6)
    ap.add_argument("--warmup_ratio", type=float, default=0.1)
    ap.add_argument("--lr_schedule", type=str, default="cosine", choices=["cosine", "linear"])
    ap.add_argument("--weight_decay", type=float, default=1e-2)
    ap.add_argument("--grad_clip", type=float, default=1.0)
    ap.add_argument("--eval_every", type=int, default=5)
    ap.add_argument("--ckpt_every", type=int, default=5)
    ap.add_argument("--compile_model", type=int, default=1)
    ap.add_argument("--compile_dynamic", type=int, default=1)
    ap.add_argument("--compile_mode", type=str, default="default", choices=["default", "reduce-overhead", "max-autotune"])
    ap.add_argument("--compile_disable_ddp_optimizer", type=int, default=1, help="Disable TorchDynamo DDP graph splitting. This avoids BackendCompilerFailed on dynamic autoregressive graphs with SymFloat/SymInt outputs.")
    ap.add_argument("--min_trial_len", type=int, default=2)
    ap.add_argument("--patch_len", type=int, default=8)
    ap.add_argument("--context_len", type=int, default=40)
    ap.add_argument("--ss_burnin", type=int, default=8)
    ap.add_argument("--train_window_T", type=int, default=0, help="0 uses full variable-length trials. Set >0 to random-crop long trials to this length.")
    ap.add_argument("--train_context_cap", type=int, default=0)
    ap.add_argument("--rollout_context_cap", type=int, default=0)
    ap.add_argument("--predict_mode", type=str, default="raw", choices=["raw", "delta"])
    ap.add_argument("--loss_type", type=str, default="mse", choices=["mse", "gaussian_nll"])
    ap.add_argument("--min_logvar", type=float, default=-7.0)
    ap.add_argument("--max_logvar", type=float, default=5.0)
    ap.add_argument("--ss_start_prob", type=float, default=0.0)
    ap.add_argument("--ss_end_prob", type=float, default=0.6)
    ap.add_argument("--ss_granularity", type=str, default="trial", choices=["trial", "neuron"])
    ap.add_argument("--ss_block_patches", type=int, default=4, help="Pseudo scheduled sampling block length measured in patches for teacher-forced continuous training.")
    ap.add_argument("--warmup_aux_weight", type=float, default=0.20)
    ap.add_argument("--rollout_backprop_chunk", type=int, default=2)
    ap.add_argument("--nr_prob", type=float, default=0.10)
    ap.add_argument("--nr_radius", type=int, default=4)
    ap.add_argument("--nr_weight", type=float, default=1.0)
    ap.add_argument("--gauss_raw_std", type=float, default=0.0)
    ap.add_argument("--gauss_raw_weight", type=float, default=0.0)
    ap.add_argument("--gauss_delta_std", type=float, default=0.0)
    ap.add_argument("--gauss_delta_weight", type=float, default=0.0)
    ap.add_argument("--d_model", type=int, default=512)
    ap.add_argument("--n_heads", type=int, default=8)
    ap.add_argument("--n_layers", type=int, default=6)
    ap.add_argument("--d_ff", type=int, default=2048)
    ap.add_argument("--dropout", type=float, default=0.10)
    ap.add_argument("--emb_dropout", type=float, default=0.10)
    ap.add_argument("--attn_dropout", type=float, default=0.10)
    ap.add_argument("--rope_theta", type=float, default=10000.0)
    ap.add_argument("--use_abs_time_emb", type=int, default=0)
    ap.add_argument("--max_time_emb_len", type=int, default=512)
    ap.add_argument("--neuron_topk", type=int, default=-1)
    ap.add_argument("--train_mode", type=str, default="full", choices=["full", "embed_only"])
    ap.add_argument("--init_ckpt", type=str, default=None)
    ap.add_argument("--heldout_init_ckpt", type=str, default=None)
    ap.add_argument("--eval_ckpt", type=str, default=None)
    ap.add_argument("--save_ema_weights", type=int, default=1)
    ap.add_argument("--use_ema", type=int, default=0)
    ap.add_argument("--ema_decay", type=float, default=0.999)
    ap.add_argument("--ema_eval_only", type=int, default=1)
    ap.add_argument("--eval_use_ema_weights", type=int, default=1)
    ap.add_argument("--init_use_ema_weights", type=int, default=0)
    ap.add_argument("--heldout_init_use_ema_weights", type=int, default=0)
    ap.add_argument("--sampler_pad", type=int, default=1)
    ap.add_argument("--eval_sampler_pad", type=int, default=0, help="Use padded DistributedSampler for val/test. Default 0 avoids duplicate eval trials.")
    ap.add_argument("--eval_target", type=str, default="base", choices=["base", "heldout", "both"])
    return ap


def _ceil_to_multiple(x: int, m: int) -> int:
    x = int(x)
    m = max(1, int(m))
    return ((x + m - 1) // m) * m



def enforce_ddp_train_window(args: argparse.Namespace, ddp_on: bool) -> None:
    """Training length policy.

    With session-level sharding and max trial length around 200, full variable
    trials are preferred because they preserve all temporal information. For
    the legacy trial-level DDP sampler, we still force a crop unless the user
    explicitly allows full-trial training, because random trial-level sharding
    can create larger per-rank timing skew.
    """
    if not ddp_on:
        return
    if int(getattr(args, "train_window_T", 0)) > 0:
        args.train_window_T = _ceil_to_multiple(int(args.train_window_T), int(args.patch_len))
        if int(args.train_window_T) < 2 * int(args.patch_len):
            args.train_window_T = 2 * int(args.patch_len)
        return
    if str(getattr(args, "ddp_shard_mode", "session")) == "session":
        if is_main_process():
            print("[DDP Safety] Using full variable-length trials with session-level sharding.")
        return
    if bool(getattr(args, "allow_ddp_full_trial_train", 0)):
        if is_main_process():
            print("[Warn] Legacy trial-level DDP with full-trial training is enabled. This can cause rank timing skew.")
        return
    auto_T = _ceil_to_multiple(max(int(args.ss_burnin) + 5 * int(args.patch_len), 2 * int(args.patch_len)), int(args.patch_len))
    args.train_window_T = int(auto_T)
    if is_main_process():
        print(f"[DDP Safety] legacy trial-level sharding set --train_window_T to {args.train_window_T}.")



def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.patch_len < 1:
        raise ValueError("--patch_len must be >= 1")
    if args.context_len < args.patch_len:
        raise ValueError("--context_len must be >= --patch_len")
    if args.ss_burnin < args.patch_len:
        raise ValueError("--ss_burnin must be >= --patch_len")
    if args.min_trial_len < 2:
        raise ValueError("--min_trial_len must be >= 2")
    if args.train_window_T > 0 and args.train_window_T < 2 * args.patch_len:
        raise ValueError("--train_window_T must be 0 or >= 2 * --patch_len for DDP-safe patch rollout")
    if args.train_window_T > 0 and args.train_window_T % args.patch_len != 0:
        args.train_window_T = _ceil_to_multiple(args.train_window_T, args.patch_len)
    if args.train_window_T > 0 and args.train_window_T < args.ss_burnin + args.patch_len:
        raise ValueError("--train_window_T must be 0 or >= --ss_burnin + --patch_len, otherwise no rollout target remains after burn-in")
    if args.train_context_cap < 0 or args.rollout_context_cap < 0:
        raise ValueError("context caps must be >= 0")
    if args.train_context_cap > 0 and args.train_context_cap % args.patch_len != 0:
        raise ValueError("--train_context_cap must be 0 or divisible by --patch_len")
    if args.rollout_context_cap > 0 and args.rollout_context_cap % args.patch_len != 0:
        raise ValueError("--rollout_context_cap must be 0 or divisible by --patch_len")
    if args.rollout_backprop_chunk < 0:
        raise ValueError("--rollout_backprop_chunk must be >= 0")
    if not (0.0 <= float(args.nr_weight) <= 1.0):
        raise ValueError("--nr_weight must be in [0,1]")
    ddp_on = False
    if args.device == "auto":
        device_pref = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        device_pref = args.device
    if device_pref == "cuda":
        ddp_on, ddp_device = ddp_setup(device_pref, timeout_min=int(args.ddp_timeout_min))
        args.device = ddp_device if ddp_on else device_pref
    else:
        setup_for_distributed(True)
        args.device = device_pref
    configure_sdp_kernels(args)
    if str(args.device).startswith("cuda") and not bool(args.pin_memory):
        args.pin_memory = True
        if is_main_process():
            print("[Accel] CUDA detected, enabling DataLoader pin_memory automatically.")
    enforce_ddp_train_window(args, ddp_on)
    set_seed(int(args.seed) + (get_rank() if ddp_on else 0))
    print(args)

    def _build_root(root: str, registry_json: Optional[str]):
        registry_use, commit_back = ddp_prepare_registry(registry_json, per_rank=bool(args.registry_per_rank))
        # A trial must contain at least one prediction patch after the burn-in/context.
        # This avoids whole-rank skipped batches in DDP and does not remove usable
        # forecasting targets.
        valid_min_T = max(
            int(args.min_trial_len),
            2 * int(args.patch_len),
            int(args.ss_burnin) + int(args.patch_len),
            int(args.context_len) + int(args.patch_len),
        )
        dl_tr, dl_va, dl_te, meta = build_multisession_continuous_loaders_fixedN(
            data_root=root,
            n_sub=args.n_sub,
            pattern=args.pattern,
            batch_size=args.batch_size,
            eval_batch_size=args.eval_batch_size,
            num_workers=args.num_workers,
            pin_memory=bool(args.pin_memory),
            preload=bool(args.preload),
            exclude_dir_prefix=tuple(args.exclude_dir_prefix),
            registry_json=registry_use,
            base_seed=args.seed,
            eval_all_neurons=bool(args.eval_all_neurons),
            min_T=valid_min_T,
            ddp_session_shard=bool(ddp_on and str(args.ddp_shard_mode) == "session"),
            session_balance_by=str(args.session_balance_by),
            length_bucket_width=int(args.length_bucket_width),
        )
        commit_back()
        already_sharded = bool(getattr(dl_tr, "_already_ddp_sharded", False))
        if ddp_on and not already_sharded:
            if str(args.mode) != "eval_test" and not bool(args.sampler_pad):
                raise ValueError("--sampler_pad 0 is unsafe for DDP training because ranks can have different numbers of backward calls. Keep train padding on; use --eval_sampler_pad 0 for unbiased eval.")
            dl_tr_full, dl_va_full, dl_te_full = dl_tr, dl_va, dl_te
            eval_pad = bool(getattr(args, "eval_sampler_pad", 0))
            dl_tr = make_distributed_dataloader(dl_tr, shuffle=True, seed=args.seed, pad=True)
            dl_va = make_distributed_dataloader(dl_va, shuffle=False, seed=args.seed, pad=eval_pad)
            dl_te = make_distributed_dataloader(dl_te, shuffle=False, seed=args.seed, pad=eval_pad)
            setattr(dl_tr, "_full", dl_tr_full)
            setattr(dl_va, "_full", dl_va_full)
            setattr(dl_te, "_full", dl_te_full)
        return dl_tr, dl_va, dl_te, meta

    if args.mode == "train":
        dl_tr, dl_va, dl_te, meta = _build_root(args.data_root, args.registry_json if args.registry_json else None)
        run_training_multisession(
            dl_tr=dl_tr,
            dl_va=dl_va,
            dl_te=dl_te,
            meta=meta,
            args=args,
            init_ckpt=args.init_ckpt,
            init_use_ema_weights=bool(args.init_use_ema_weights),
            id_offset_neuron=0,
            id_offset_session=0,
        )
        return

    if args.mode == "finetune_heldout":
        if args.heldout_root is None:
            raise ValueError("--heldout_root is required for finetune_heldout")
        ckpt_init = args.heldout_init_ckpt or args.init_ckpt
        if ckpt_init is None:
            raise ValueError("--heldout_init_ckpt or --init_ckpt is required for finetune_heldout")
        raw, sd_use, sd_raw, sd_ema, saved_cfg = load_ckpt_state_dict(ckpt_init, prefer_ema=False)
        base_n_neu = int(sd_raw["neuron_emb.weight"].shape[0])
        base_n_ses = int(sd_raw["session_emb.weight"].shape[0])
        heldout_registry = _get_registry_canonical_for_heldout(args)
        _prepare_canonical_heldout_registry(args, heldout_registry)
        dl_tr, dl_va, dl_te, meta = _build_root(args.heldout_root, heldout_registry)
        args_ft = argparse.Namespace(**vars(args))
        args_ft.epochs = int(args.heldout_epochs)
        if args.heldout_lr is not None:
            args_ft.lr = float(args.heldout_lr)
        run_training_multisession(
            dl_tr=dl_tr,
            dl_va=dl_va,
            dl_te=dl_te,
            meta=meta,
            args=args_ft,
            init_ckpt=ckpt_init,
            init_use_ema_weights=bool(args.heldout_init_use_ema_weights),
            id_offset_neuron=base_n_neu,
            id_offset_session=base_n_ses,
        )
        return

    if args.mode == "eval_test":
        if args.eval_ckpt is None:
            raise ValueError("--eval_ckpt is required for eval_test")
        raw, sd_use, sd_raw, sd_ema, saved_cfg = load_ckpt_state_dict(args.eval_ckpt, prefer_ema=bool(args.eval_use_ema_weights))
        ckpt_extra = raw.get("extra", {}) if isinstance(raw, dict) else {}
        ckpt_cfg = dict(saved_cfg) if isinstance(saved_cfg, dict) else {}
        cfg = PatchAxialARCFG(**ckpt_cfg) if ckpt_cfg else None
        if cfg is None:
            raise ValueError("Checkpoint missing cfg")
        eval_amp_enabled, eval_amp_dtype = get_amp_settings(args.device, args.amp, args.amp_dtype)
        model = PatchContinuousAxialAR(cfg).to(args.device)
        model.load_state_dict(sd_use, strict=False)
        configure_torch_compile_runtime(args)
        if bool(args.compile_model):
            model = maybe_compile_model(model, True, dynamic=bool(args.compile_dynamic), mode=str(args.compile_mode))
        if _dist_avail_and_initialized():
            model = wrap_ddp_model(model, args, find_unused_parameters=False)
        model_eval = unwrap_model(model)
        eval_target = str(args.eval_target).lower()
        if eval_target in ("base", "both"):
            dl_tr, dl_va, dl_te, meta = _build_root(args.data_root, args.registry_json if args.registry_json else None)
            base_loader_eval, base_reduce, base_should_run = _eval_loader_for_ddp(dl_te)
            test_metrics = None
            if base_should_run:
                test_metrics = rollout_eval_loader(
                    model=model_eval,
                    loader=base_loader_eval,
                    device=args.device,
                    context_len=args.context_len,
                    rollout_context_cap=args.rollout_context_cap,
                    predict_mode=args.predict_mode,
                    out_npz_path=os.path.join(args.out_dir, "eval_base_test_rollout.npz"),
                    split_name="test_base",
                    id_offset_neuron=0,
                    id_offset_session=0,
                    distributed_reduce=base_reduce,
                    amp_enabled=eval_amp_enabled,
                    amp_dtype=eval_amp_dtype,
                )
            if is_main_process():
                print(f"[Eval][base] mse={test_metrics['mse']:.6f} mae={test_metrics['mae']:.6f} corr={test_metrics['corr']:.6f} corr_24={test_metrics['corr_24']:.6f}")
        if eval_target in ("heldout", "both"):
            if args.heldout_root is None:
                raise ValueError("--heldout_root is required when --eval_target heldout/both")
            # For a finetuned heldout checkpoint, the base offsets are stored in
            # checkpoint["extra"]. Inferring them from embedding shape is wrong after
            # expansion because shape == base + heldout.
            base_n_neu = int(ckpt_extra.get("id_offset_neuron", sd_raw["neuron_emb.weight"].shape[0]))
            base_n_ses = int(ckpt_extra.get("id_offset_session", sd_raw["session_emb.weight"].shape[0]))
            heldout_registry = _get_registry_canonical_for_heldout(args)
            _prepare_canonical_heldout_registry(args, heldout_registry)
            dl_tr_ho, dl_va_ho, dl_te_ho, meta_ho = _build_root(args.heldout_root, heldout_registry)
            if base_n_neu + int(meta_ho["n_neurons_total"]) > int(cfg.n_neurons) or base_n_ses + int(meta_ho["n_sessions"]) > int(cfg.n_sessions):
                raise ValueError(
                    "The checkpoint does not contain expanded heldout embeddings. "
                    "Evaluate heldout with the finetuned heldout checkpoint, or pass a checkpoint whose extra.id_offset_* matches the heldout registry."
                )
            held_loader_eval, held_reduce, held_should_run = _eval_loader_for_ddp(dl_te_ho)
            test_metrics_ho = None
            if held_should_run:
                test_metrics_ho = rollout_eval_loader(
                    model=model_eval,
                    loader=held_loader_eval,
                    device=args.device,
                    context_len=args.context_len,
                    rollout_context_cap=args.rollout_context_cap,
                    predict_mode=args.predict_mode,
                    out_npz_path=os.path.join(args.out_dir, "eval_heldout_test_rollout.npz"),
                    split_name="test_heldout",
                    id_offset_neuron=base_n_neu,
                    id_offset_session=base_n_ses,
                    distributed_reduce=held_reduce,
                    amp_enabled=eval_amp_enabled,
                    amp_dtype=eval_amp_dtype,
                )
            if is_main_process():
                print(f"[Eval][heldout] mse={test_metrics_ho['mse']:.6f} mae={test_metrics_ho['mae']:.6f} corr={test_metrics_ho['corr']:.6f} corr_24={test_metrics_ho['corr_24']:.6f}")
        return


if __name__ == "__main__":
    main()

__all__ = [name for name in globals() if not name.startswith('__')]
