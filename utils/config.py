import copy
import os
from typing import Any, Dict, List, Optional

import yaml


class Config(dict):
    def __getattr__(self, name: str) -> Any:
        value = self.get(name)
        if isinstance(value, dict) and not isinstance(value, Config):
            value = Config(value)
            self[name] = value
        return value

    def __setattr__(self, name: str, value: Any) -> None:
        self[name] = value

    def to_dict(self) -> Dict[str, Any]:
        out = {}
        for k, v in self.items():
            if isinstance(v, Config):
                out[k] = v.to_dict()
            elif isinstance(v, dict):
                out[k] = Config(v).to_dict()
            else:
                out[k] = v
        return out


def load_yaml(path: str) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    return data or {}


def deep_merge(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
    result = copy.deepcopy(base)
    for k, v in override.items():
        if (
            k in result
            and isinstance(result[k], dict)
            and isinstance(v, dict)
        ):
            result[k] = deep_merge(result[k], v)
        else:
            result[k] = copy.deepcopy(v)
    return result


def load_config(
    base_path: str,
    extra_paths: Optional[List[str]] = None,
) -> Config:
    cfg = load_yaml(base_path)
    for path in extra_paths or []:
        cfg = deep_merge(cfg, load_yaml(path))
    return Config(cfg)


def ensure_output_dirs(cfg: Config) -> None:
    root = cfg.project.output_dir
    exp = cfg.project.experiment_name
    exp_dir = os.path.join(root, exp)

    cfg.project.exp_dir = exp_dir
    cfg.project.ckpt_dir = os.path.join(exp_dir, "checkpoints")
    cfg.project.log_dir = os.path.join(exp_dir, "logs")
    cfg.project.vis_dir = os.path.join(exp_dir, "visualizations")
    cfg.project.pred_dir = os.path.join(exp_dir, "predictions")
    cfg.project.embed_dir = os.path.join(exp_dir, "embeddings")

    for path in [
        cfg.project.exp_dir,
        cfg.project.ckpt_dir,
        cfg.project.log_dir,
        cfg.project.vis_dir,
        cfg.project.pred_dir,
        cfg.project.embed_dir,
    ]:
        os.makedirs(path, exist_ok=True)


def save_config(cfg: Config, save_path: str) -> None:
    with open(save_path, "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg.to_dict(), f, sort_keys=False)