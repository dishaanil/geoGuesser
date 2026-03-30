# src/inference_ensemble_kfold.py

import argparse
from pathlib import Path
import numpy as np
import pandas as pd

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from .config import SAMPLE_SUB, TEST_IMG_DIR, NUM_WORKERS, DEVICE, NUM_STATES
from .dataset import GeoDataset
from .model import MultiViewGeoModel


@torch.no_grad()
def forward_multiscale_tta_logits(model, imgs, scales, amp: bool = True):
    logits_sum = None
    gps_sum = None
    n = 0

    B, V, C, H0, W0 = imgs.shape

    for s in scales:
        x = imgs.view(B * V, C, H0, W0)
        if (H0 != s) or (W0 != s):
            x = F.interpolate(x, size=(s, s), mode="bilinear", align_corners=False)
        x = x.view(B, V, C, s, s)

        with torch.amp.autocast("cuda", enabled=amp):
            logits, gps = model(x)

        logits_sum = logits if logits_sum is None else (logits_sum + logits)
        gps_sum = gps if gps_sum is None else (gps_sum + gps)
        n += 1

    logits_avg = logits_sum / float(n)
    gps_avg = gps_sum / float(n)
    return logits_avg, gps_avg


def build_test_loader(batch_size: int):
    sub_df = pd.read_csv(SAMPLE_SUB)
    ds = GeoDataset(sub_df, TEST_IMG_DIR, train=False)
    loader = DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=True,
        persistent_workers=(NUM_WORKERS > 0),
        prefetch_factor=2 if NUM_WORKERS > 0 else None,
    )
    return loader, sub_df


def load_model(ckpt_path: Path, backbone: str, unfreeze_last_k: int, attn_heads: int, attn_layers: int):
    ckpt = torch.load(ckpt_path, map_location="cpu")
    model = MultiViewGeoModel(
        num_states=NUM_STATES,
        backbone_name=backbone,
        unfreeze_last_k=unfreeze_last_k,
        attn_heads=attn_heads,
        attn_layers=attn_layers,
    ).to(DEVICE)
    model.load_state_dict(ckpt["model_state"], strict=True)
    model.eval()
    return model


def parse_list(s: str):
    return [x.strip() for x in s.split(",") if x.strip()]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpts", type=str, required=True,
                        help="Comma-separated list of checkpoint paths")
    parser.add_argument("--weights", type=str, default="",
                        help="Optional comma-separated weights, same length as ckpts (defaults to uniform)")
    parser.add_argument("--out_csv", type=str, default="outputs/submission_ensemble_kfold.csv")
    parser.add_argument("--batch_size", type=int, default=32)

    parser.add_argument("--backbone", type=str, default="dinov2_vitl14",
                        choices=["dinov2_vitl14", "dinov2_vitb14"])
    parser.add_argument("--unfreeze_last_k", type=int, default=8)
    parser.add_argument("--attn_heads", type=int, default=8)
    parser.add_argument("--attn_layers", type=int, default=1)

    parser.add_argument("--tta_scales", type=str, default="266,294")
    parser.add_argument("--no_amp", action="store_true")
    args = parser.parse_args()

    torch.backends.cudnn.benchmark = True

    scales = [int(x.strip()) for x in args.tta_scales.split(",") if x.strip()]
    for s in scales:
        if s % 14 != 0:
            raise ValueError(f"TTA scale {s} is not divisible by 14 (required for ViT-14).")

    ckpt_paths = [Path(p) for p in parse_list(args.ckpts)]
    if len(ckpt_paths) < 2:
        raise ValueError("Provide at least 2 checkpoints for an ensemble.")

    if args.weights.strip():
        w = np.array([float(x) for x in parse_list(args.weights)], dtype=np.float32)
        if len(w) != len(ckpt_paths):
            raise ValueError("weights length must match ckpts length")
        w = w / w.sum()
    else:
        w = np.ones(len(ckpt_paths), dtype=np.float32) / float(len(ckpt_paths))

    print("Ensembling checkpoints:")
    for i, p in enumerate(ckpt_paths):
        print(f"  [{i}] w={w[i]:.4f}  {p}")

    models = []
    for p in ckpt_paths:
        models.append(load_model(
            p,
            backbone=args.backbone,
            unfreeze_last_k=args.unfreeze_last_k,
            attn_heads=args.attn_heads,
            attn_layers=args.attn_layers,
        ))

    loader, sub_df = build_test_loader(args.batch_size)
    amp = (not args.no_amp)

    all_top5, all_lat, all_lon = [], [], []

    for imgs, _sample_ids in loader:
        imgs = imgs.to(DEVICE, non_blocking=True)

        logits_ens = None
        gps_ens = None

        for mi, model in enumerate(models):
            logits_i, gps_i = forward_multiscale_tta_logits(model, imgs, scales, amp=amp)
            wi = float(w[mi])

            logits_ens = logits_i * wi if logits_ens is None else (logits_ens + logits_i * wi)
            gps_ens = gps_i * wi if gps_ens is None else (gps_ens + gps_i * wi)

        probs = torch.softmax(logits_ens, dim=1)
        top5 = probs.topk(k=5, dim=1).indices.cpu().numpy()

        all_top5.append(top5)
        all_lat.append(gps_ens[:, 0].float().cpu().numpy())
        all_lon.append(gps_ens[:, 1].float().cpu().numpy())

    all_top5 = np.concatenate(all_top5, axis=0)
    all_lat = np.concatenate(all_lat, axis=0)
    all_lon = np.concatenate(all_lon, axis=0)

    sub_df["predicted_state_idx_1"] = all_top5[:, 0]
    sub_df["predicted_state_idx_2"] = all_top5[:, 1]
    sub_df["predicted_state_idx_3"] = all_top5[:, 2]
    sub_df["predicted_state_idx_4"] = all_top5[:, 3]
    sub_df["predicted_state_idx_5"] = all_top5[:, 4]
    sub_df["predicted_latitude"] = all_lat
    sub_df["predicted_longitude"] = all_lon

    out_path = Path(args.out_csv)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sub_df.to_csv(out_path, index=False)
    print(f"\nSaved submission to: {out_path.resolve()}")


if __name__ == "__main__":
    main()
