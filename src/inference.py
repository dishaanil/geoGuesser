# src/inference.py

import argparse
import numpy as np
import pandas as pd
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from torch.amp import autocast

from .config import (
    SAMPLE_SUB,
    TEST_IMG_DIR,
    OUTPUT_DIR,
    DEVICE,
    NUM_WORKERS,
    AMP,
    NUM_STATES,
    BACKBONE,
    UNFREEZE_LAST_K,
    HIDDEN_DIM,
    DROPOUT,
    TTA_SCALES,
)
from .dataset import GeoDataset, build_transforms
from .model import MultiViewGeoModel


def make_test_loader(img_size: int, batch_size: int):
    sub_df = pd.read_csv(SAMPLE_SUB)
    tfm = build_transforms(train=False, img_size=img_size)
    ds = GeoDataset(sub_df, TEST_IMG_DIR, train=False, transform=tfm, img_size=img_size)
    loader = DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=True,
    )
    return loader, sub_df


@torch.no_grad()
def run_one_scale(model, img_size: int, batch_size: int):
    loader, sub_df = make_test_loader(img_size=img_size, batch_size=batch_size)

    all_probs = []
    all_gps = []

    for imgs, sample_ids in loader:
        imgs = imgs.to(DEVICE, non_blocking=True)
        with autocast("cuda", enabled=AMP):
            logits_state, gps_pred = model(imgs)
            probs = torch.softmax(logits_state, dim=1)

        all_probs.append(probs.float().cpu().numpy())
        all_gps.append(gps_pred.float().cpu().numpy())

    probs = np.concatenate(all_probs, axis=0)  # [N,50]
    gps = np.concatenate(all_gps, axis=0)      # [N,2]
    return probs, gps, sub_df


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", type=str, default=str(OUTPUT_DIR / "best_dinov2_vitl14_fold3.pt"))
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--out", type=str, default="submission_tta.csv")
    args = parser.parse_args()

    ckpt = torch.load(args.ckpt, map_location=DEVICE)

    model = MultiViewGeoModel(
        num_states=NUM_STATES,
        backbone_name=BACKBONE,
        unfreeze_last_k=UNFREEZE_LAST_K,
        hidden_dim=HIDDEN_DIM,
        dropout=DROPOUT,
    ).to(DEVICE)
    model.load_state_dict(ckpt["model_state"], strict=True)
    model.eval()

    probs_sum = None
    gps_sum = None
    sub_df_ref = None
    n = 0

    for s in TTA_SCALES:
        print(f"Running TTA scale={s}")
        probs, gps, sub_df = run_one_scale(model, img_size=s, batch_size=args.batch_size)

        if probs_sum is None:
            probs_sum = probs
            gps_sum = gps
            sub_df_ref = sub_df
        else:
            probs_sum += probs
            gps_sum += gps
        n += 1

    probs_avg = probs_sum / n
    gps_avg = gps_sum / n

    top5 = np.argsort(-probs_avg, axis=1)[:, :5]

    sub_df_ref["predicted_state_idx_1"] = top5[:, 0]
    sub_df_ref["predicted_state_idx_2"] = top5[:, 1]
    sub_df_ref["predicted_state_idx_3"] = top5[:, 2]
    sub_df_ref["predicted_state_idx_4"] = top5[:, 3]
    sub_df_ref["predicted_state_idx_5"] = top5[:, 4]
    sub_df_ref["predicted_latitude"] = gps_avg[:, 0]
    sub_df_ref["predicted_longitude"] = gps_avg[:, 1]

    out_path = OUTPUT_DIR / args.out
    sub_df_ref.to_csv(out_path, index=False)
    print(f"Saved submission to {out_path}")


if __name__ == "__main__":
    main()
