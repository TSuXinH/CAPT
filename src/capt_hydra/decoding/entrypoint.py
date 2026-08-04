# -*- coding: utf-8 -*-
from __future__ import annotations
from capt_hydra.common_imports import *
from capt_hydra.decoding.utils import *
from capt_hydra.models.continuous_backbone import *
from capt_hydra.decoding.backbone_loader import *
from capt_hydra.data.behavior import *
from capt_hydra.decoding.heads import *
from capt_hydra.decoding.feature_cache import *
from capt_hydra.decoding.train_eval import *
from capt_hydra.decoding.checkpoints import *

# ============================================================
# CLI / Main
# ============================================================

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser()
    # Data / registry
    p.add_argument("--data_root", type=str, default="", help="Recursive root containing session npz files. Ignored if --registry_json is set.")
    p.add_argument("--pattern", type=str, default="*.npz")
    p.add_argument("--registry_json", type=str, default="", help="Global registry. Path order defines session ids and global neuron offsets.")
    p.add_argument("--heldin_root", type=str, default="", help="Root used to select held-in sessions. Empty means all non-heldout sessions.")
    p.add_argument("--heldout_root", type=str, default="", help="Root used to select held-out sessions.")
    p.add_argument("--save_dir", type=str, default="")

    # Backbone
    p.add_argument("--backbone_ckpt", type=str, default="")
    p.add_argument("--prefer_ema_backbone", type=int, default=1)
    p.add_argument("--allow_expand_backbone_embeddings", type=int, default=0)

    # Behavior keys
    p.add_argument("--beh_channels", type=int, default=3)
    p.add_argument("--behavior_names", type=str, default="")
    p.add_argument("--behavior_key_templates", type=str, default="{split}_padded_behavior,{split}_padded_Y,{split}_padded_beh,{split}_behavior")
    p.add_argument("--behavior_lengths_key_templates", type=str, default="{split}_behavior_lengths,{split}_y_lengths,{split}_beh_lengths")
    p.add_argument("--min_used_len", type=int, default=0)

    # Head
    p.add_argument("--head_type", type=str, default="neuron_mlp", choices=["per_neuron_b", "neuron_mlp"],
                   help="per_neuron_b: original free B[O,N,R] table. neuron_mlp: shared MLP generates B_n from backbone neuron embeddings.")
    p.add_argument("--decode_rank", type=int, default=16)
    p.add_argument("--decode_dropout", type=float, default=0.6)
    p.add_argument("--mlp_hidden", type=int, default=512, help="Hidden width for --head_type neuron_mlp.") #256
    p.add_argument("--mlp_layers", type=int, default=2, help="Number of MLP linear layers for --head_type neuron_mlp.") #2
    p.add_argument("--mlp_dropout", type=float, default=0.1, help="Dropout inside the neuron-conditioning MLP.")
    p.add_argument("--mlp_train_neuron_embedding", type=int, default=0,
                   help="If 1, copy backbone neuron embeddings into trainable head embeddings. Default 0 keeps no trainable per-neuron params.")
    p.add_argument("--decode_conv_kernel", type=int, default=9)
    p.add_argument("--decode_conv_init_identity", type=int, default=1)
    p.add_argument("--decode_conv_bias", type=int, default=1)
    p.add_argument("--init_head_ckpt", type=str, default="")
    p.add_argument("--init_head_registry_json", type=str, default="")

    # Stage toggles
    p.add_argument("--do_train_base", type=int, default=0)
    p.add_argument("--do_finetune_heldout", type=int, default=0)
    p.add_argument("--eval_held_in", type=int, default=1)
    p.add_argument("--eval_held_out", type=int, default=0)
    p.add_argument("--ft_mode", type=str, default="all", choices=["all", "newrows"])

    # Training
    p.add_argument("--batch_size", type=int, default=8) #8
    p.add_argument("--num_workers", type=int, default=4)
    p.add_argument("--seed", type=int, default=1337)
    p.add_argument("--epochs_base", type=int, default=200)
    p.add_argument("--epochs_heldout", type=int, default=100)
    p.add_argument("--lr_base", type=float, default=2e-3) #5e-4
    p.add_argument("--lr_heldout", type=float, default=1e-3)
    p.add_argument("--min_lr", type=float, default=1e-5)
    p.add_argument("--wd_base", type=float, default=1e-2)
    p.add_argument("--wd_heldout", type=float, default=1e-3)
    p.add_argument("--warmup_frac", type=float, default=0.1)
    p.add_argument("--grad_clip", type=float, default=1.0)
    p.add_argument("--eval_every_epochs", type=int, default=10)
    p.add_argument("--do_test_during_train", type=int, default=1)
    p.add_argument("--max_eval_batches", type=int, default=-1)
    p.add_argument("--print_each_session", type=int, default=1)
    p.add_argument("--print_limit_sessions", type=int, default=-1)

    # Feature cache
    p.add_argument("--feature_cache_dir", type=str, default="")
    p.add_argument("--feature_cache_build", type=int, default=1)
    p.add_argument("--feature_cache_use", type=int, default=1)
    p.add_argument("--feature_cache_force", type=int, default=0)
    p.add_argument("--feature_cache_dtype", type=str, default="bf16", choices=["fp16", "bf16", "fp32"])
    p.add_argument("--feature_cache_max_batches", type=int, default=-1)
    p.add_argument("--feature_cache_allow_mismatch", type=int, default=0, help="Allow using feature cache even if meta validation detects mismatch.")

    # Runtime / DDP
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--ddp", type=int, default=1)
    p.add_argument("--dist_backend", type=str, default="nccl")
    p.add_argument("--dist_url", type=str, default="env://")
    p.add_argument("--local_rank", type=int, default=-1)
    p.add_argument("--run_name", type=str, default="run")
    return p


def main(argv: Optional[Sequence[str]] = None) -> None:
    p = build_parser()
    args = p.parse_args(argv)

    use_ddp = (int(args.ddp) == 1) and int(os.environ.get("WORLD_SIZE", "1")) > 1
    if use_ddp:
        if str(args.device).startswith("cpu"):
            raise ValueError("DDP in this script expects CUDA")
        local_rank = int(os.environ.get("LOCAL_RANK", str(args.local_rank)))
        if local_rank < 0:
            local_rank = 0
        torch.cuda.set_device(local_rank)
        dist.init_process_group(backend=str(args.dist_backend), init_method=str(args.dist_url))
        rank = get_rank()
        world_size = get_world_size()
    else:
        local_rank = 0
        rank = 0
        world_size = 1

    set_seed(int(args.seed) + int(rank))
    device = str(args.device)
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if device.startswith("cuda") and torch.cuda.is_available():
        device = f"cuda:{local_rank}"
    elif device.startswith("cuda"):
        device = "cpu"
    ddp_print(f"[Device] {device} world_size={world_size}")

    behavior_key_templates = parse_csv(args.behavior_key_templates)
    behavior_lengths_key_templates = parse_csv(args.behavior_lengths_key_templates)
    behavior_names = parse_behavior_names(args.behavior_names, int(args.beh_channels))

    # First read ckpt cfg to get patch_len before loading data.
    ck = torch.load(args.backbone_ckpt, map_location="cpu")
    ck_cfg = dict(ck.get("cfg", {})) if isinstance(ck, dict) else {}
    patch_len = int(ck_cfg.get("patch_len", 4))
    sessions, meta, cache = build_sessions_and_cache(
        data_root=args.data_root,
        pattern=args.pattern,
        registry_json=args.registry_json,
        splits=("train", "val", "test"),
        patch_len=patch_len,
        behavior_key_templates=behavior_key_templates,
        behavior_lengths_key_templates=behavior_lengths_key_templates,
        beh_channels=int(args.beh_channels),
        min_used_len=int(args.min_used_len) if int(args.min_used_len) > 0 else int(patch_len),
    )
    ddp_print(f"[Index] sessions={meta['n_sessions']} n_neurons_total={meta['n_neurons_total']}")

    heldout_sids = filter_sessions_by_root(sessions, args.heldout_root) if str(args.heldout_root).strip() else []
    if str(args.heldin_root).strip():
        heldin_sids = filter_sessions_by_root(sessions, args.heldin_root)
    else:
        heldout_set = set(heldout_sids)
        heldin_sids = [int(s["session_id"]) for s in sessions if int(s["session_id"]) not in heldout_set]
    if str(args.heldin_root).strip() and not heldin_sids:
        raise ValueError(f"No held-in sessions found under {args.heldin_root}")
    if str(args.heldout_root).strip() and not heldout_sids:
        raise ValueError(f"No held-out sessions found under {args.heldout_root}")
    ddp_print(f"[Split] heldin_sessions={len(heldin_sids)} heldout_sessions={len(heldout_sids)}")

    backbone = load_backbone_from_ckpt(
        args.backbone_ckpt,
        device=device,
        target_n_neurons=int(meta["n_neurons_total"]),
        target_n_sessions=int(meta["n_sessions"]),
        prefer_ema=bool(int(args.prefer_ema_backbone)),
        allow_expand=bool(int(args.allow_expand_backbone_embeddings)),
    )
    if int(backbone.cfg.patch_len) != int(patch_len):
        raise ValueError(f"Backbone patch_len changed unexpectedly: {backbone.cfg.patch_len} vs data-built {patch_len}")

    save_dir = os.path.join(args.save_dir, args.run_name)
    _safe_makedirs(save_dir)

    need_heldin_loaders = bool(int(args.do_train_base) == 1 or int(args.eval_held_in) == 1)
    need_heldout_loaders = bool(len(heldout_sids) > 0 and (int(args.do_finetune_heldout) == 1 or int(args.eval_held_out) == 1))
    dl_tr_in = dl_va_in = dl_te_in = None
    dl_tr_ho = dl_va_ho = dl_te_ho = None
    if need_heldin_loaders:
        dl_tr_in = make_loader(sessions, cache, "train", heldin_sids, args.batch_size, True, args.seed,
                               args.num_workers, use_ddp, rank, world_size, pad_to_world_size=True)
        dl_va_in = make_loader(sessions, cache, "val", heldin_sids, args.batch_size, False, args.seed,
                               args.num_workers, use_ddp, rank, world_size, pad_to_world_size=False)
        dl_te_in = make_loader(sessions, cache, "test", heldin_sids, args.batch_size, False, args.seed,
                               args.num_workers, use_ddp, rank, world_size, pad_to_world_size=False)
    if need_heldout_loaders:
        dl_tr_ho = make_loader(sessions, cache, "train", heldout_sids, args.batch_size, True, args.seed,
                               args.num_workers, use_ddp, rank, world_size, pad_to_world_size=True)
        dl_va_ho = make_loader(sessions, cache, "val", heldout_sids, args.batch_size, False, args.seed,
                               args.num_workers, use_ddp, rank, world_size, pad_to_world_size=False)
        dl_te_ho = make_loader(sessions, cache, "test", heldout_sids, args.batch_size, False, args.seed,
                               args.num_workers, use_ddp, rank, world_size, pad_to_world_size=False)

    head = build_decode_head(args, backbone, meta)
    ddp_print(
        f"[Head] type={getattr(head, 'head_type', str(args.head_type))} "
        f"rank={args.decode_rank} params_trainable_initial={sum(p.numel() for p in head.parameters())/1e6:.3f}M"
    )

    if str(args.init_head_ckpt).strip():
        ck_head = load_head_ckpt(args.init_head_ckpt)
        state = strip_module_prefix(ck_head["head"])
        load_head_state_robust(
            head,
            state,
            init_head_registry_json=str(args.init_head_registry_json),
            global_registry_json=str(args.registry_json),
        )

    head.to(device)
    if use_ddp and str(device).startswith("cuda"):
        head = DDP(head, device_ids=[local_rank], output_device=local_rank, broadcast_buffers=False, find_unused_parameters=True)

    # Optional feature cache build/use.
    if str(args.feature_cache_dir).strip() and (int(args.feature_cache_build) == 1 or int(args.feature_cache_use) == 1):
        cache_dir = str(args.feature_cache_dir)
        save_dtype = resolve_amp_dtype(args.feature_cache_dtype)
        amp_dtype = torch.bfloat16 if (str(device).startswith("cuda") and torch.cuda.is_bf16_supported()) else torch.float16

        cache_tags: List[str] = []
        if need_heldin_loaders:
            cache_tags += ["heldin_train", "heldin_val", "heldin_test"]
        if need_heldout_loaders:
            cache_tags += ["heldout_train", "heldout_val", "heldout_test"]

        if int(args.feature_cache_build) == 1:
            force = bool(int(args.feature_cache_force))
            maxb = int(args.feature_cache_max_batches)
            if need_heldin_loaders:
                dump_feature_cache_from_loader("heldin_train", backbone, dl_tr_in, cache_dir, device, amp_dtype, save_dtype, force, maxb)
                dump_feature_cache_from_loader("heldin_val", backbone, dl_va_in, cache_dir, device, amp_dtype, save_dtype, force, maxb)
                dump_feature_cache_from_loader("heldin_test", backbone, dl_te_in, cache_dir, device, amp_dtype, save_dtype, force, maxb)
            if need_heldout_loaders:
                dump_feature_cache_from_loader("heldout_train", backbone, dl_tr_ho, cache_dir, device, amp_dtype, save_dtype, force, maxb)
                dump_feature_cache_from_loader("heldout_val", backbone, dl_va_ho, cache_dir, device, amp_dtype, save_dtype, force, maxb)
                dump_feature_cache_from_loader("heldout_test", backbone, dl_te_ho, cache_dir, device, amp_dtype, save_dtype, force, maxb)
            write_feature_cache_meta(cache_dir, cache_tags, args, save_dtype)
            if ddp_is_initialized():
                dist.barrier()

        if int(args.feature_cache_use) == 1:
            validate_feature_cache_meta_or_raise(
                cache_dir,
                cache_tags,
                args,
                save_dtype,
                allow_mismatch=bool(int(args.feature_cache_allow_mismatch)),
            )
            ddp_print("[FeatCache] switching to cached feature loaders")
            if need_heldin_loaders:
                dl_tr_in = make_feature_cache_loader(cache_dir, "heldin_train", True, args.seed, args.num_workers, allow_empty=False)
                dl_va_in = make_feature_cache_loader(cache_dir, "heldin_val", False, args.seed, args.num_workers, allow_empty=True)
                dl_te_in = make_feature_cache_loader(cache_dir, "heldin_test", False, args.seed, args.num_workers, allow_empty=True)
            if need_heldout_loaders:
                dl_tr_ho = make_feature_cache_loader(cache_dir, "heldout_train", True, args.seed, args.num_workers, allow_empty=False)
                dl_va_ho = make_feature_cache_loader(cache_dir, "heldout_val", False, args.seed, args.num_workers, allow_empty=True)
                dl_te_ho = make_feature_cache_loader(cache_dir, "heldout_test", False, args.seed, args.num_workers, allow_empty=True)
            try:
                cache.clear()
            except Exception:
                pass

    if int(args.eval_held_in) == 1 and dl_va_in is not None:
        ddp_print("\n=== EVAL INIT HELD-IN ===")
        _ = eval_per_session(backbone, head, dl_va_in, device, "INIT/HELDIN/VAL", meta["n_sessions"], behavior_names,
                             args.max_eval_batches, bool(args.print_each_session), args.print_limit_sessions)
        _ = eval_per_session(backbone, head, dl_te_in, device, "INIT/HELDIN/TEST", meta["n_sessions"], behavior_names,
                             args.max_eval_batches, bool(args.print_each_session), args.print_limit_sessions)
    if int(args.eval_held_out) == 1 and dl_va_ho is not None:
        ddp_print("\n=== EVAL INIT HELD-OUT ===")
        _ = eval_per_session(backbone, head, dl_va_ho, device, "INIT/HELDOUT/VAL", meta["n_sessions"], behavior_names,
                             args.max_eval_batches, bool(args.print_each_session), args.print_limit_sessions)
        _ = eval_per_session(backbone, head, dl_te_ho, device, "INIT/HELDOUT/TEST", meta["n_sessions"], behavior_names,
                             args.max_eval_batches, bool(args.print_each_session), args.print_limit_sessions)

    if int(args.do_train_base) == 1:
        ddp_print("\n=== TRAIN BASE HEAD ON HELD-IN ===")
        head = train_head_phase(
            "BASE", backbone, head, dl_tr_in, dl_va_in, dl_te_in, device,
            n_sessions=int(meta["n_sessions"]), behavior_names=behavior_names,
            lr=float(args.lr_base), min_lr=float(args.min_lr), weight_decay=float(args.wd_base),
            epochs=int(args.epochs_base), warmup_frac=float(args.warmup_frac), grad_clip=float(args.grad_clip),
            ft_mode="all", freeze_neuron_ids=None, save_dir=save_dir, args=args, meta=meta,
            eval_every_epochs=int(args.eval_every_epochs), do_test_during_train=int(args.do_test_during_train),
            max_eval_batches=int(args.max_eval_batches), print_each_session=bool(args.print_each_session),
            print_limit_sessions=int(args.print_limit_sessions),
        )

    if int(args.do_finetune_heldout) == 1 and dl_tr_ho is not None:
        ddp_print("\n=== FINETUNE HEAD ON HELD-OUT ===")
        freeze_ids = None
        if str(args.ft_mode) == "newrows":
            heldin_set = set(int(x) for x in heldin_sids)
            frozen = []
            for s in sessions:
                if int(s["session_id"]) in heldin_set:
                    off = int(s["neuron_offset"])
                    frozen.extend(range(off, off + int(s["n_neurons"])))
            freeze_ids = torch.tensor(frozen, dtype=torch.long)
            ddp_print(f"[FT] newrows: freeze held-in B rows = {len(frozen)}")
        head = train_head_phase(
            "HELDOUT", backbone, head, dl_tr_ho, dl_va_ho, dl_te_ho, device,
            n_sessions=int(meta["n_sessions"]), behavior_names=behavior_names,
            lr=float(args.lr_heldout), min_lr=float(args.min_lr), weight_decay=float(args.wd_heldout),
            epochs=int(args.epochs_heldout), warmup_frac=float(args.warmup_frac), grad_clip=float(args.grad_clip),
            ft_mode=str(args.ft_mode), freeze_neuron_ids=freeze_ids, save_dir=save_dir, args=args, meta=meta,
            eval_every_epochs=int(args.eval_every_epochs), do_test_during_train=int(args.do_test_during_train),
            max_eval_batches=int(args.max_eval_batches), print_each_session=bool(args.print_each_session),
            print_limit_sessions=int(args.print_limit_sessions),
        )

    ddp_print("\n=== FINAL EVAL ===")
    final_payload: Dict[str, Any] = {"behavior_names": behavior_names}
    if dl_va_in is not None:
        final_payload["heldin_val"] = eval_per_session(backbone, head, dl_va_in, device, "FINAL/HELDIN/VAL", meta["n_sessions"], behavior_names,
                                                        args.max_eval_batches, bool(args.print_each_session), args.print_limit_sessions)
        final_payload["heldin_test"] = eval_per_session(backbone, head, dl_te_in, device, "FINAL/HELDIN/TEST", meta["n_sessions"], behavior_names,
                                                         args.max_eval_batches, bool(args.print_each_session), args.print_limit_sessions)
    if dl_va_ho is not None:
        final_payload["heldout_val"] = eval_per_session(backbone, head, dl_va_ho, device, "FINAL/HELDOUT/VAL", meta["n_sessions"], behavior_names,
                                                         args.max_eval_batches, bool(args.print_each_session), args.print_limit_sessions)
        final_payload["heldout_test"] = eval_per_session(backbone, head, dl_te_ho, device, "FINAL/HELDOUT/TEST", meta["n_sessions"], behavior_names,
                                                          args.max_eval_batches, bool(args.print_each_session), args.print_limit_sessions)

    if is_main_process():
        save_head_checkpoint(os.path.join(save_dir, "final_head.pt"), head, -1, float("nan"), args, meta, extra=final_payload)
        with open(os.path.join(save_dir, "final_metrics.json"), "w", encoding="utf-8") as f:
            json.dump(final_payload, f, indent=2, ensure_ascii=False)
        print(f"\n[Done] saved final_head.pt and final_metrics.json to {save_dir}")

    if ddp_is_initialized():
        dist.barrier()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()

__all__ = [name for name in globals() if not name.startswith('__')]
