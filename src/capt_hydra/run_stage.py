#!/usr/bin/env python3
# -*- coding: utf-8 -*-
from __future__ import annotations

import os
from typing import Any, Dict, List

import hydra
from hydra.core.hydra_config import HydraConfig
from omegaconf import DictConfig, OmegaConf


def _as_plain_dict(x: Any) -> Dict[str, Any]:
    if x is None:
        return {}
    if isinstance(x, DictConfig):
        return dict(OmegaConf.to_container(x, resolve=True))
    if isinstance(x, dict):
        return dict(x)
    raise TypeError(f"Expected dict-like config, got {type(x)!r}")


def _is_empty(value: Any) -> bool:
    return value is None or str(value).strip() == ""


def _resolve_default_paths(stage_name: str, entry: str, args: Dict[str, Any]) -> Dict[str, Any]:
    out = dict(args)
    run_dir = HydraConfig.get().runtime.output_dir
    if entry == "forecasting":
        if _is_empty(out.get("out_dir", "")):
            out["out_dir"] = run_dir
        for key in ("heldout_root", "registry_json", "registry_json_heldout", "init_ckpt", "heldout_init_ckpt", "eval_ckpt"):
            if out.get(key, None) is None:
                out[key] = ""
    elif entry == "decoding":
        if _is_empty(out.get("save_dir", "")):
            out["save_dir"] = run_dir
        if _is_empty(out.get("run_name", "")):
            out["run_name"] = stage_name
        # Feature cache is intentionally enabled by config; empty means no cache.
        for key in ("data_root", "heldin_root", "heldout_root", "registry_json", "backbone_ckpt", "init_head_ckpt", "init_head_registry_json", "feature_cache_dir"):
            if out.get(key, None) is None:
                out[key] = ""
    else:
        raise ValueError(f"Unsupported entry={entry!r}")
    return out


def _extend_cli_arg(argv: List[str], key: str, value: Any) -> None:
    if value is None:
        return
    if key == "preload":
        argv.append("--preload" if bool(value) else "--no-preload")
        return
    if key == "pin_memory":
        if bool(value):
            argv.append("--pin_memory")
        return
    opt = "--" + str(key)
    if isinstance(value, bool):
        argv.extend([opt, "1" if value else "0"])
    elif isinstance(value, (list, tuple)):
        if value:
            argv.append(opt)
            argv.extend(str(v) for v in value)
    else:
        argv.extend([opt, str(value)])


def _args_to_argv(args: Dict[str, Any]) -> List[str]:
    argv: List[str] = []
    for key, value in args.items():
        _extend_cli_arg(argv, key, value)
    return argv


def run_stage(stage_name: str, entry: str, args: Dict[str, Any]) -> None:
    argv = _args_to_argv(args)
    print(f"[Hydra] stage={stage_name} entry={entry}")
    print(f"[Hydra] output_dir={HydraConfig.get().runtime.output_dir}")
    print("[Hydra] effective argv:")
    print(" ".join([f"capt_hydra.{entry}"] + argv))

    if entry == "forecasting":
        from capt_hydra.forecasting.entrypoint import main as forecast_main
        forecast_main(argv)
    elif entry == "decoding":
        from capt_hydra.decoding.entrypoint import main as decode_main
        decode_main(argv)
    else:
        raise ValueError(f"Unsupported stage.entry={entry!r}")


@hydra.main(version_base=None, config_path="../../configs", config_name="config")
def main(cfg: DictConfig) -> None:
    stage = cfg.stage
    stage_name = str(stage.name)
    entry = str(stage.entry)
    args = _as_plain_dict(stage.get("args", {}))
    args.update(_as_plain_dict(cfg.get("overrides", {})))
    args = _resolve_default_paths(stage_name, entry, args)
    run_stage(stage_name, entry, args)


if __name__ == "__main__":
    main()
