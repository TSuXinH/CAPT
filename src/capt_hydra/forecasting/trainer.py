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

# =========================
# Main training runner
# =========================


def _eval_loader_for_ddp(loader: DataLoader) -> Tuple[DataLoader, bool, bool]:
    """
    Keep evaluation distributed under DDP.
    Every rank evaluates its own shard loader, and rollout_eval_loader handles
    scalar all-reduce internally. No Python-object broadcast is used.
    """
    return loader, _dist_avail_and_initialized(), True


def run_training_multisession(
    dl_tr: DataLoader,
    dl_va: DataLoader,
    dl_te: Optional[DataLoader],
    meta: Dict[str, Any],
    args: argparse.Namespace,
    init_ckpt: Optional[str] = None,
    init_use_ema_weights: bool = False,
    id_offset_neuron: int = 0,
    id_offset_session: int = 0,
) -> None:
    os.makedirs(args.out_dir, exist_ok=True)
    ckpt_dir = os.path.join(args.out_dir, "checkpoints")
    os.makedirs(ckpt_dir, exist_ok=True)
    device = args.device
    target_n_neurons = int(meta["n_neurons_total"]) + int(id_offset_neuron)
    target_n_sessions = int(meta["n_sessions"]) + int(id_offset_session)
    out_dim = 1 if args.loss_type == "mse" else 2
    model_raw: PatchContinuousAxialAR
    if init_ckpt is not None:
        raw, sd_use, sd_raw, sd_ema, saved_cfg = load_ckpt_state_dict(init_ckpt, prefer_ema=bool(init_use_ema_weights))
        ckpt_cfg = dict(saved_cfg) if isinstance(saved_cfg, dict) else {}
        cfg = PatchAxialARCFG(
            n_neurons=int(ckpt_cfg.get("n_neurons", target_n_neurons)),
            n_sessions=int(ckpt_cfg.get("n_sessions", target_n_sessions)),
            patch_len=int(ckpt_cfg.get("patch_len", args.patch_len)),
            d_model=int(ckpt_cfg.get("d_model", args.d_model)),
            n_heads=int(ckpt_cfg.get("n_heads", args.n_heads)),
            n_layers=int(ckpt_cfg.get("n_layers", args.n_layers)),
            d_ff=int(ckpt_cfg.get("d_ff", args.d_ff)),
            dropout=float(ckpt_cfg.get("dropout", args.dropout)),
            emb_dropout=float(ckpt_cfg.get("emb_dropout", args.emb_dropout)),
            attn_dropout=float(ckpt_cfg.get("attn_dropout", args.attn_dropout)),
            rope_theta=float(ckpt_cfg.get("rope_theta", args.rope_theta)),
            use_abs_time_emb=bool(ckpt_cfg.get("use_abs_time_emb", bool(args.use_abs_time_emb))),
            max_time_emb_len=int(ckpt_cfg.get("max_time_emb_len", args.max_time_emb_len)),
            neuron_topk=int(ckpt_cfg.get("neuron_topk", args.neuron_topk)),
            out_dim=int(ckpt_cfg.get("out_dim", out_dim)),
        )
        model_raw = PatchContinuousAxialAR(cfg).to(device)
        missing, unexpected = model_raw.load_state_dict(sd_use, strict=False)
        print(f"[InitCKPT] loaded {init_ckpt}; missing={len(missing)} unexpected={len(unexpected)}")
        if cfg.n_neurons < target_n_neurons or cfg.n_sessions < target_n_sessions:
            model_raw = expand_embeddings_for_new_sessions(
                model_raw,
                new_n_sessions=target_n_sessions,
                new_n_neurons=target_n_neurons,
                init_session="mean",
                init_neuron="normal",
                freeze_old=(args.train_mode == "embed_only"),
            )
    else:
        cfg = PatchAxialARCFG(
            n_neurons=target_n_neurons,
            n_sessions=target_n_sessions,
            patch_len=args.patch_len,
            d_model=args.d_model,
            n_heads=args.n_heads,
            n_layers=args.n_layers,
            d_ff=args.d_ff,
            dropout=args.dropout,
            emb_dropout=args.emb_dropout,
            attn_dropout=args.attn_dropout,
            rope_theta=args.rope_theta,
            use_abs_time_emb=bool(args.use_abs_time_emb),
            max_time_emb_len=args.max_time_emb_len,
            neuron_topk=args.neuron_topk,
            out_dim=out_dim,
        )
        model_raw = PatchContinuousAxialAR(cfg).to(device)
    if args.train_mode == "embed_only":
        for p in model_raw.parameters():
            p.requires_grad = False
        model_raw.neuron_emb.weight.requires_grad = True
        model_raw.session_emb.weight.requires_grad = True
    trainable = [(n, p.numel()) for n, p in model_raw.named_parameters() if p.requires_grad]
    print(f"[Trainable] {len(trainable)} tensors | total={sum(x[1] for x in trainable) / 1e6:.3f}M")
    amp_enabled, amp_dtype = get_amp_settings(device, args.amp, args.amp_dtype)
    grad_scaler = create_grad_scaler(device, amp_enabled, amp_dtype)
    configure_torch_compile_runtime(args)
    model_run: nn.Module = maybe_compile_model(
        model_raw,
        bool(args.compile_model),
        dynamic=bool(args.compile_dynamic),
        mode=str(args.compile_mode),
    )
    if _dist_avail_and_initialized():
        model_run = wrap_ddp_model(
            model_run,
            args,
            find_unused_parameters=(args.train_mode == "embed_only"),
        )
    if is_main_process():
        print(
            f"[Accel] amp={int(amp_enabled)} dtype={str(amp_dtype).replace('torch.', '')} "
            f"grad_scaler={int(scaler_enabled(grad_scaler))} compile={int(bool(args.compile_model))} "
            f"compile_mode={args.compile_mode} fused_adamw={int(bool(args.fused_adamw))} "
            f"ddp_bucket_view={int(bool(args.ddp_gradient_as_bucket_view))} "
            f"ddp_static_graph={int(bool(args.ddp_static_graph))}"
        )
    decay, no_decay = [], []
    for name, p in model_run.named_parameters():
        if not p.requires_grad:
            continue
        lname = name.lower()
        if p.ndim == 1 or name.endswith("bias") or "norm" in lname or name.endswith("neuron_emb.weight") or name.endswith("session_emb.weight"):
            no_decay.append(p)
        else:
            decay.append(p)
    optimizer = build_adamw_optimizer([
        {"params": decay, "weight_decay": args.weight_decay},
        {"params": no_decay, "weight_decay": 0.0},
    ], lr=args.lr, use_fused=bool(args.fused_adamw))
    scheduler = build_scheduler(optimizer, args.epochs * max(1, len(dl_tr)), args.warmup_ratio, args.lr, args.min_lr, args.lr_schedule)
    ema = EMAHelper(model_run, decay=args.ema_decay) if bool(args.use_ema) else None
    best_val_roll_corr_24 = float("-inf")
    best_ckpt_path = os.path.join(ckpt_dir, "best_model_rollout.pth")
    best_saved = False
    for epoch in range(1, args.epochs + 1):
        epoch_train_start = time.time()
        if _dist_avail_and_initialized() and hasattr(dl_tr, "sampler") and hasattr(dl_tr.sampler, "set_epoch"):
            dl_tr.sampler.set_epoch(epoch)
        ss_prob = compute_ss_prob(epoch, args.epochs, args.ss_start_prob, args.ss_end_prob)
        train_loss_sum = 0.0
        train_roll_sum = 0.0
        warm_sum = 0.0
        warm_count = 0
        train_batches = 0
        for batch in dl_tr:
            x_bnt = to_device_tensor(batch["xBNT"], device)
            lengths = to_device_tensor(batch["lengths"], device)
            neuron_ids_bn = to_device_tensor(batch["neuron_idsBN"], device)
            session_id_b = to_device_tensor(batch["session_idB"], device)
            if id_offset_neuron:
                neuron_ids_bn = neuron_ids_bn + int(id_offset_neuron)
            if id_offset_session:
                session_id_b = session_id_b + int(id_offset_session)
            x_bnt, lengths = maybe_random_crop(x_bnt, lengths, args.train_window_T)
            stats = autoregressive_train_batch(
                model_run=model_run,
                x_bnt=x_bnt,
                lengths=lengths,
                neuron_ids_bn=neuron_ids_bn,
                session_id_b=session_id_b,
                optimizer=optimizer,
                scheduler=scheduler,
                ss_prob=ss_prob,
                ss_granularity=args.ss_granularity,
                predict_mode=args.predict_mode,
                loss_type=args.loss_type,
                min_logvar=args.min_logvar,
                max_logvar=args.max_logvar,
                nr_prob=args.nr_prob,
                nr_radius=args.nr_radius,
                nr_weight=args.nr_weight,
                gauss_raw_std=args.gauss_raw_std,
                gauss_raw_weight=args.gauss_raw_weight,
                gauss_delta_std=args.gauss_delta_std,
                gauss_delta_weight=args.gauss_delta_weight,
                ss_burnin=args.ss_burnin,
                train_context_cap=args.train_context_cap,
                warmup_aux_weight=args.warmup_aux_weight,
                grad_clip=args.grad_clip,
                rollout_backprop_chunk=args.rollout_backprop_chunk,
                patch_len=args.patch_len,
                amp_enabled=amp_enabled,
                amp_dtype=amp_dtype,
                grad_scaler=grad_scaler,
                ss_block_patches=int(getattr(args, "ss_block_patches", 4)),
            )
            if stats is None:
                continue
            if ema is not None:
                ema.update(model_run)
            train_loss_sum += stats["loss"]
            train_roll_sum += stats["rollout_train_loss"]
            if np.isfinite(stats["warmup_aux_loss"]):
                warm_sum += stats["warmup_aux_loss"]
                warm_count += 1
            train_batches += 1
        if _dist_avail_and_initialized():
            stat_vec = torch.tensor([
                float(train_loss_sum),
                float(train_roll_sum),
                float(warm_sum),
                float(train_batches),
                float(warm_count),
            ], device=device if str(device).startswith("cuda") else "cpu", dtype=torch.float64)
            dist.all_reduce(stat_vec, op=dist.ReduceOp.SUM)
            train_loss_sum = float(stat_vec[0].item())
            train_roll_sum = float(stat_vec[1].item())
            warm_sum = float(stat_vec[2].item())
            train_batches = int(stat_vec[3].item())
            warm_count = int(stat_vec[4].item())
        train_loss = train_loss_sum / max(1, train_batches)
        train_roll_loss = train_roll_sum / max(1, train_batches)
        warm_loss = warm_sum / max(1, warm_count) if warm_count > 0 else float("nan")
        line = (
            f"[Epoch {epoch:03d}] lr={scheduler.get_last_lr()[0]:.6g} | patch_len={args.patch_len} "
            f"| predict={args.predict_mode} loss={args.loss_type} | "
            f"ss_prob={ss_prob:.4f} ss_granularity={args.ss_granularity} | "
            f"nr_prob={args.nr_prob:.4f} nr_weight={args.nr_weight:.4f} nr_radius={args.nr_radius} | "
            f"graw_std={args.gauss_raw_std:.4f} graw_weight={args.gauss_raw_weight:.4f} | "
            f"gdelta_std={args.gauss_delta_std:.4f} gdelta_weight={args.gauss_delta_weight:.4f} | "
            f"train_loss={train_loss:.6f} rollout_train_loss={train_roll_loss:.6f}"
        )
        if np.isfinite(warm_loss):
            line += f" warmup_aux_loss={warm_loss:.6f}"
        if is_main_process():
            print(line)
            epoch_train_elapsed = time.time() - epoch_train_start
            print(f"[Time][epoch {epoch:03d}] training took {str(timedelta(seconds=int(epoch_train_elapsed)))}")
        should_eval = ((args.eval_every > 0 and (epoch % args.eval_every == 0 or epoch == args.epochs)) or (args.eval_every <= 0 and epoch == args.epochs))
        if should_eval:
            model_eval = unwrap_model(model_run)
            if ema is not None and bool(args.ema_eval_only):
                ema.apply_shadow(model_run)
            try:
                val_loader_eval, val_reduce, val_should_run = _eval_loader_for_ddp(dl_va)
                val_roll = None
                if val_should_run:
                    val_start = time.time()
                    val_roll = rollout_eval_loader(
                        model=model_eval,
                        loader=val_loader_eval,
                        device=device,
                        context_len=args.context_len,
                        rollout_context_cap=args.rollout_context_cap,
                        predict_mode=args.predict_mode,
                        out_npz_path=os.path.join(args.out_dir, f"val_rollout_ep{epoch:03d}.npz"),
                        split_name="val",
                        id_offset_neuron=id_offset_neuron,
                        id_offset_session=id_offset_session,
                        distributed_reduce=val_reduce,
                        amp_enabled=amp_enabled,
                        amp_dtype=amp_dtype,
                    )
                    val_end = time.time()
                    if is_main_process():
                        print(f"[Time][val][ep {epoch:03d}] val took {str(timedelta(seconds=int(val_end - val_start)))}")
                msg = f"[Rollout][val][ep{epoch:03d}] context={args.context_len} cap={args.rollout_context_cap} | mse={val_roll['mse']:.6f} mae={val_roll['mae']:.6f} corr={val_roll['corr']:.6f} corr_24={val_roll['corr_24']:.6f}"
                test_roll = None
                if dl_te is not None:
                    te_loader_eval, te_reduce, te_should_run = _eval_loader_for_ddp(dl_te)
                    if te_should_run:
                        test_roll = rollout_eval_loader(
                            model=model_eval,
                            loader=te_loader_eval,
                            device=device,
                            context_len=args.context_len,
                            rollout_context_cap=args.rollout_context_cap,
                            predict_mode=args.predict_mode,
                            out_npz_path=os.path.join(args.out_dir, f"test_rollout_ep{epoch:03d}.npz"),
                            split_name="test",
                            id_offset_neuron=id_offset_neuron,
                            id_offset_session=id_offset_session,
                            distributed_reduce=te_reduce,
                            amp_enabled=amp_enabled,
                            amp_dtype=amp_dtype,
                        )
                    msg += f" | test mse={test_roll['mse']:.6f} mae={test_roll['mae']:.6f} corr={test_roll['corr']:.6f} corr_24={test_roll['corr_24']:.6f}"
                if is_main_process():
                    print(msg)
                if np.isfinite(val_roll["corr_24"]) and val_roll["corr_24"] > best_val_roll_corr_24:
                    best_val_roll_corr_24 = float(val_roll["corr_24"])
                    if is_main_process():
                        save_checkpoint(best_ckpt_path, epoch, model_eval.cfg, model_run, optimizer, scheduler, best_val_roll_corr_24, extra={
                            "val_roll": val_roll,
                            "test_roll": test_roll,
                            "patch_len": args.patch_len,
                            "ss_prob": ss_prob,
                            "predict_mode": args.predict_mode,
                            "loss_type": args.loss_type,
                            "nr_prob": args.nr_prob,
                            "nr_weight": args.nr_weight,
                            "nr_radius": args.nr_radius,
                            "gauss_raw_std": args.gauss_raw_std,
                            "gauss_raw_weight": args.gauss_raw_weight,
                            "gauss_delta_std": args.gauss_delta_std,
                            "gauss_delta_weight": args.gauss_delta_weight,
                            "id_offset_neuron": int(id_offset_neuron),
                            "id_offset_session": int(id_offset_session),
                        }, ema=(ema if bool(args.save_ema_weights) else None))
                        print(f"[Best] saved -> {best_ckpt_path}")
                    best_saved = True
            finally:
                if ema is not None and bool(args.ema_eval_only):
                    ema.restore(model_run)
        if args.ckpt_every > 0 and epoch % args.ckpt_every == 0 and is_main_process():
            ckpt_path = os.path.join(ckpt_dir, f"epoch_{epoch:03d}.pth")
            save_checkpoint(ckpt_path, epoch, unwrap_model(model_run).cfg, model_run, optimizer, scheduler, best_val_roll_corr_24, extra={
                "id_offset_neuron": int(id_offset_neuron),
                "id_offset_session": int(id_offset_session),
            }, ema=(ema if bool(args.save_ema_weights) else None))
            print(f"[CKPT] saved -> {ckpt_path}")
        if _dist_avail_and_initialized():
            ddp_barrier()
    if not best_saved and is_main_process():
        print("[Warn] No finite val rollout corr_24 observed; saving final model as fallback.")
        save_checkpoint(best_ckpt_path, args.epochs, unwrap_model(model_run).cfg, model_run, optimizer, scheduler, float("nan"), extra={
            "id_offset_neuron": int(id_offset_neuron),
            "id_offset_session": int(id_offset_session),
        }, ema=(ema if bool(args.save_ema_weights) else None))
    if _dist_avail_and_initialized():
        ddp_barrier()
    raw, sd_use, sd_raw, sd_ema, saved_cfg = load_ckpt_state_dict(best_ckpt_path, prefer_ema=bool(args.eval_use_ema_weights))
    model_raw.load_state_dict(sd_use, strict=False)
    model_raw.to(device)
    val_loader_eval, val_reduce, val_should_run = _eval_loader_for_ddp(dl_va)
    final_val = None
    if val_should_run:
        final_val = rollout_eval_loader(
            model=model_raw,
            loader=val_loader_eval,
            device=device,
            context_len=args.context_len,
            rollout_context_cap=args.rollout_context_cap,
            predict_mode=args.predict_mode,
            out_npz_path=os.path.join(args.out_dir, "val_rollout_best.npz"),
            split_name="val",
            id_offset_neuron=id_offset_neuron,
            id_offset_session=id_offset_session,
            distributed_reduce=val_reduce,
            amp_enabled=amp_enabled,
            amp_dtype=amp_dtype,
        )
    if is_main_process():
        print(f"[Final][val] context={args.context_len} cap={args.rollout_context_cap} | mse={final_val['mse']:.6f} mae={final_val['mae']:.6f} corr={final_val['corr']:.6f} corr_24={final_val['corr_24']:.6f}")
    final_test = None
    if dl_te is not None:
        te_loader_eval, te_reduce, te_should_run = _eval_loader_for_ddp(dl_te)
        if te_should_run:
            final_test = rollout_eval_loader(
                model=model_raw,
                loader=te_loader_eval,
                device=device,
                context_len=args.context_len,
                rollout_context_cap=args.rollout_context_cap,
                predict_mode=args.predict_mode,
                out_npz_path=os.path.join(args.out_dir, "test_rollout_best.npz"),
                split_name="test",
                id_offset_neuron=id_offset_neuron,
                id_offset_session=id_offset_session,
                distributed_reduce=te_reduce,
                amp_enabled=amp_enabled,
                amp_dtype=amp_dtype,
            )
        if is_main_process():
            print(f"[Final][test] context={args.context_len} cap={args.rollout_context_cap} | mse={final_test['mse']:.6f} mae={final_test['mae']:.6f} corr={final_test['corr']:.6f} corr_24={final_test['corr_24']:.6f}")
    if is_main_process():
        with open(os.path.join(args.out_dir, "final_rollout_metrics.json"), "w", encoding="utf-8") as f:
            json.dump({
                "val": final_val,
                "test": final_test,
                "best_ckpt_path": best_ckpt_path,
                "patch_len": args.patch_len,
                "predict_mode": args.predict_mode,
                "loss_type": args.loss_type,
                "id_offset_neuron": int(id_offset_neuron),
                "id_offset_session": int(id_offset_session),
            }, f, indent=2, ensure_ascii=False)

__all__ = [name for name in globals() if not name.startswith('__')]
