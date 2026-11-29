import torch


def compute_distance_matrix(qf, gf, metric="euclidean"):
    if metric == "cosine":
        qf = torch.nn.functional.normalize(qf, p=2, dim=1)
        gf = torch.nn.functional.normalize(gf, p=2, dim=1)
        distmat = 1.0 - torch.mm(qf, gf.t())
        return distmat

    if metric == "euclidean":
        return torch.cdist(qf, gf, p=2)

    raise ValueError(f"Unsupported metric: {metric}")