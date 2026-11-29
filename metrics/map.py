import numpy as np


def compute_map(
    distmat,
    q_pids,
    g_pids,
    q_camids,
    g_camids,
):
    indices = np.argsort(distmat, axis=1)
    matches = (g_pids[indices] == q_pids[:, np.newaxis]).astype(np.int32)

    all_aps = []
    num_q = distmat.shape[0]

    for q_idx in range(num_q):
        q_pid = q_pids[q_idx]
        q_camid = q_camids[q_idx]

        order = indices[q_idx]
        remove = (g_pids[order] == q_pid) & (g_camids[order] == q_camid)
        keep = np.invert(remove)

        orig_cmc = matches[q_idx][keep]
        if not np.any(orig_cmc):
            continue

        tmp_cmc = orig_cmc.cumsum()
        precisions = tmp_cmc / (np.arange(len(tmp_cmc)) + 1.0)
        ap = (precisions * orig_cmc).sum() / orig_cmc.sum()
        all_aps.append(ap)

    if len(all_aps) == 0:
        raise RuntimeError("No valid query identities found for mAP computation.")

    return np.mean(all_aps)