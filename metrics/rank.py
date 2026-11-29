import numpy as np

from metrics.cmc import compute_cmc
from metrics.map import compute_map


def evaluate_rank(
    distmat,
    q_pids,
    g_pids,
    q_camids,
    g_camids,
    max_rank=50,
):
    if hasattr(distmat, "cpu"):
        distmat = distmat.cpu().numpy()
    if hasattr(q_pids, "cpu"):
        q_pids = q_pids.cpu().numpy()
    if hasattr(g_pids, "cpu"):
        g_pids = g_pids.cpu().numpy()
    if hasattr(q_camids, "cpu"):
        q_camids = q_camids.cpu().numpy()
    if hasattr(g_camids, "cpu"):
        g_camids = g_camids.cpu().numpy()

    cmc = compute_cmc(
        distmat=distmat,
        q_pids=q_pids,
        g_pids=g_pids,
        q_camids=q_camids,
        g_camids=g_camids,
        max_rank=max_rank,
    )
    mAP = compute_map(
        distmat=distmat,
        q_pids=q_pids,
        g_pids=g_pids,
        q_camids=q_camids,
        g_camids=g_camids,
    )

    return {
        "cmc": cmc,
        "mAP": float(mAP),
        "rank1": float(cmc[0]),
        "rank5": float(cmc[4]) if len(cmc) > 4 else float(cmc[-1]),
        "rank10": float(cmc[9]) if len(cmc) > 9 else float(cmc[-1]),
    }