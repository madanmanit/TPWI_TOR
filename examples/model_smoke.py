"""Optional full model inference smoke test with random weights."""
from pathlib import Path
import gc
from tempfile import TemporaryDirectory
from PIL import Image, ImageDraw
import torch
from utils.config import load_config
from models import build_model

ROOT = Path(__file__).resolve().parents[1]

def main():
    torch.manual_seed(42)
    torch.set_num_threads(2)
    # The hybrid generator scans its occluder bank during construction,
    # even in eval mode. Use one generated RGBA crop, never benchmark data.
    with TemporaryDirectory(prefix="tpwi_smoke_") as tmp:
        bank = Path(tmp)
        crops = bank / "coco_objects" / "backpack"
        crops.mkdir(parents=True)
        crop = Image.new("RGBA", (32, 32), (0, 0, 0, 0))
        ImageDraw.Draw(crop).rectangle((5, 5, 26, 26), fill=(100, 120, 140, 255))
        crop.save(crops / "synthetic.png")
        for expert in ("a", "b"):
            cfg = load_config(str(ROOT / f"configs/market1501_expert_{expert}.yaml"))
            cfg.model.pretrained = False
            cfg.model.self_occlusion.occluder_root = str(bank)
            cfg.model.realistic_oia.occluder_root = str(bank)
            cfg.evaluation.return_dict = True
            model = build_model(cfg, num_classes=2).eval()
            with torch.inference_mode():
                images = torch.randn(1, 3, 256, 128)
                camera = torch.zeros(1, dtype=torch.long) if cfg.model.camera_embed.enabled else None
                out = model(images, camids=camera)
                n = 32 if expert == "a" else 31
                assert out["patch_tokens"].shape == (1,n,1024)
                assert out["features"].shape == (1,1024)
                assert torch.isfinite(out["features"]).all()
            del model, out
            gc.collect()
    print("Full model synthetic inference checks passed.")

if __name__ == "__main__":
    main()
