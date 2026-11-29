"""Synthetic checks only; no datasets, weights, or result files."""
from pathlib import Path
import torch
import torch.nn.functional as F
from utils.config import load_config
from models.modules.occlusion_reliability_head import OcclusionReliabilityHead
from models.modules.occlusion_reasoning_block import OcclusionReasoningBlock
from models.modules.semantic_token_align import SemanticTokenAlign
from models.modules.reliable_token_pool import ReliableTokenPool
from models.modules.fusion_head import FusionHead
from models.modules.reliability_guided_completion import ReliabilityGuidedTokenCompletion
from models.modules.completion_feature_head import CompletionFeatureHead
from models.heads.bnneck import BNNeck
from losses.id_loss import CrossEntropyLabelSmooth
from losses.triplet_loss import TripletLoss
from metrics.distance import compute_distance_matrix
from metrics.query_guided_visible_token_distance import compute_query_guided_visible_token_distance
from tools.interpolate_hybrid_relfullsoft_ckpts import interpolate_states

ROOT = Path(__file__).resolve().parents[1]

def main():
    torch.manual_seed(42)
    torch.set_num_threads(2)
    cfg = load_config(str(ROOT / "configs/market1501_expert_b.yaml"))
    # Reduced width for the synthetic module test only; reference YAML unchanged.
    cfg.model.embed_dim = 64
    cfg.model.completed_feature.hidden_dim = 64
    b, n, d = 4, 32, 64
    tokens = torch.randn(b, n + 1, d)
    rel, logits, probs = OcclusionReliabilityHead(cfg)(tokens[:, 1:])
    assert rel.shape == (b, n) and logits.shape == (b, n, 4)
    assert torch.allclose(probs.sum(-1), torch.ones_like(rel), atol=1e-6)
    contextual = OcclusionReasoningBlock(cfg)(tokens, rel, None)
    _, membership = SemanticTokenAlign(cfg)(contextual)
    assert membership.shape == (b, n, 6)
    glob, part = ReliableTokenPool(cfg)(contextual, rel, membership)
    fused = FusionHead(cfg)(glob, part)
    z, id_logits = BNNeck(d, 2)(fused)
    visible = torch.ones(b, n); visible[:, -8:] = 0
    _, completed, _ = ReliabilityGuidedTokenCompletion(cfg)(contextual, rel, visible)
    assert completed.shape == (b, n, d)
    assert torch.equal(completed[:, :-8], contextual[:, 1:-8])
    assert CompletionFeatureHead(cfg, 2)(completed, rel)["completed_feat"].shape == (b,d)
    labels = torch.tensor([0, 0, 1, 1])
    loss = CrossEntropyLabelSmooth(epsilon=0.1)(id_logits, labels) + TripletLoss(margin=0.3)(fused, labels)
    assert torch.isfinite(loss)
    loss.backward()
    with torch.no_grad():
        global_dist = compute_distance_matrix(F.normalize(z[:2],dim=1), F.normalize(z[2:],dim=1))
        qg_dist = compute_query_guided_visible_token_distance(contextual[:2,1:], contextual[2:,1:], rel[:2], rel[2:], q_topk_ratio=.5, g_topk_ratio=.8, q_rel_thresh=0, g_rel_thresh=0, spatial_weight=0)
        assert global_dist.shape == qg_dist.shape == (2,2)
        assert torch.isfinite(.5 * global_dist + .5 * qg_dist).all()
        a = {"w": torch.tensor([2.]), "bn.running_mean": torch.tensor([4.]), "bn.num_batches_tracked":torch.tensor(9), "classifier.weight":torch.tensor([8.]), "a_only":torch.tensor([1.])}
        b = {"w": torch.tensor([6.]), "bn.running_mean": torch.tensor([8.]), "bn.num_batches_tracked":torch.tensor(3), "classifier.weight":torch.tensor([2.]), "b_only":torch.tensor([7.])}
        mix = interpolate_states(b, a, .5)
        assert torch.equal(mix["w"],torch.tensor([4.])) and torch.equal(mix["bn.running_mean"],torch.tensor([6.]))
        assert mix.keys() == b.keys() and mix["classifier.weight"].equal(b["classifier.weight"]) and mix["bn.num_batches_tracked"].equal(b["bn.num_batches_tracked"])
    print("Core synthetic checks passed.")

if __name__ == "__main__":
    main()
