# src/utils.py

import math
import random
import numpy as np
import torch


def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def haversine_distance(lat1, lon1, lat2, lon2):
    """
    lat, lon in degrees. Returns distance in kilometers.
    """
    R = 6371.0
    lat1 = torch.deg2rad(lat1)
    lon1 = torch.deg2rad(lon1)
    lat2 = torch.deg2rad(lat2)
    lon2 = torch.deg2rad(lon2)

    dlat = lat2 - lat1
    dlon = lon2 - lon1

    a = torch.sin(dlat / 2) ** 2 + torch.cos(lat1) * torch.cos(lat2) * torch.sin(dlon / 2) ** 2
    c = 2 * torch.atan2(torch.sqrt(a), torch.sqrt(1 - a))
    return R * c  # [B]


def classification_topk_score(logits, targets, ks=(1, 5)):
    """
    Return top-1 accuracy and mean 'weighted top-k' score approx on a batch.
    For validation we can approximate using the provided weights.
    """
    weights = {
        1: 1.0,
        2: 0.6,
        3: 0.4,
        4: 0.25,
        5: 0.15,
    }

    probs = torch.softmax(logits, dim=1)
    top5 = probs.topk(k=5, dim=1).indices  # [B, 5]

    B = targets.size(0)
    correct_top1 = (top5[:, 0] == targets).float().mean().item()

    batch_scores = []
    for i in range(B):
        t = targets[i].item()
        row = top5[i].tolist()
        pos = None
        for j, p in enumerate(row):
            if p == t:
                pos = j + 1
                break
        if pos is None:
            batch_scores.append(0.0)
        else:
            batch_scores.append(weights[pos])
    mean_weighted = float(np.mean(batch_scores))
    return correct_top1, mean_weighted
