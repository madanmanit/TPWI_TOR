import argparse
from pathlib import Path
from typing import Dict, Any, List

import torch


def get_model_state(ckpt: Dict[str, Any]) -> Dict[str, torch.Tensor]:
    if "model_state" in ckpt:
        return ckpt["model_state"]
    if "state_dict" in ckpt:
        return ckpt["state_dict"]
    return ckpt


def alpha_tag(alpha: float) -> str:
    return f"a{int(round(alpha * 100)):03d}"


def should_skip_key(key: str) -> bool:
    """
    Do not interpolate classifier weights because class counts can differ
    or classifier rows are dataset-specific.
    """
    skip_patterns = [
        "classifier.weight",
        "classifier.bias",
        "arcface",
        "subcenter",
    ]
    return any(p in key for p in skip_patterns)


def interpolate_states(
    hybrid_state: Dict[str, torch.Tensor],
    transfer_state: Dict[str, torch.Tensor],
    alpha: float,
) -> Dict[str, torch.Tensor]:
    """
    alpha = 1.0 -> pure hybrid checkpoint
    alpha = 0.0 -> rel_full_soft weights for overlapping keys,
                   but hybrid-only keys are kept from hybrid checkpoint
    """
    out_state = {}

    interpolated = 0
    kept_hybrid = 0
    skipped_shape = 0
    skipped_nonfloat = 0
    skipped_classifier = 0

    for key, h_value in hybrid_state.items():
        if key not in transfer_state:
            out_state[key] = h_value
            kept_hybrid += 1
            continue

        t_value = transfer_state[key]

        if h_value.shape != t_value.shape:
            out_state[key] = h_value
            skipped_shape += 1
            continue

        if should_skip_key(key):
            out_state[key] = h_value
            skipped_classifier += 1
            continue

        if not torch.is_floating_point(h_value):
            out_state[key] = h_value
            skipped_nonfloat += 1
            continue

        out_state[key] = alpha * h_value + (1.0 - alpha) * t_value
        interpolated += 1

    print(
        f"[alpha={alpha:.2f}] interpolated={interpolated}, "
        f"kept_hybrid_only={kept_hybrid}, "
        f"skipped_shape={skipped_shape}, "
        f"skipped_nonfloat={skipped_nonfloat}, "
        f"skipped_classifier={skipped_classifier}"
    )

    return out_state


def main():
    # Use only checkpoint files you trust. No checkpoints are distributed.
    parser = argparse.ArgumentParser(
        description="Interpolate Expert B (hybrid) and Expert A (reliability-preserved) checkpoints."
    )
    parser.add_argument(
        "--hybrid-ckpt",
        required=True,
        help="Path to Expert B checkpoint.",
    )
    parser.add_argument(
        "--transfer-ckpt",
        required=True,
        help="Path to Expert A checkpoint.",
    )
    parser.add_argument(
        "--out-dir",
        required=True,
        help="Output directory for interpolated checkpoints.",
    )
    parser.add_argument(
        "--alphas",
        nargs="+",
        type=float,
        default=[0.50],
        help="Interpolation alphas. 1.0 = hybrid, 0.0 = rel_full_soft for overlapping keys.",
    )
    args = parser.parse_args()

    hybrid_ckpt_path = Path(args.hybrid_ckpt)
    transfer_ckpt_path = Path(args.transfer_ckpt)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"[Load] hybrid checkpoint   : {hybrid_ckpt_path}")
    print(f"[Load] transfer checkpoint : {transfer_ckpt_path}")

    hybrid_ckpt = torch.load(hybrid_ckpt_path, map_location="cpu")
    transfer_ckpt = torch.load(transfer_ckpt_path, map_location="cpu")

    hybrid_state = get_model_state(hybrid_ckpt)
    transfer_state = get_model_state(transfer_ckpt)

    for alpha in args.alphas:
        out_state = interpolate_states(
            hybrid_state=hybrid_state,
            transfer_state=transfer_state,
            alpha=alpha,
        )

        out_ckpt = dict(hybrid_ckpt)
        out_ckpt["model_state"] = out_state
        out_ckpt["soup_info"] = {
            "hybrid_ckpt": str(hybrid_ckpt_path),
            "transfer_ckpt": str(transfer_ckpt_path),
            "alpha": alpha,
            "meaning": "alpha * hybrid + (1-alpha) * rel_full_soft for overlapping floating-point keys",
        }

        out_path = out_dir / f"soup_{alpha_tag(alpha)}.pth"
        torch.save(out_ckpt, out_path)
        print(f"[Saved] {out_path}")


if __name__ == "__main__":
    main()