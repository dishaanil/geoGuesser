# src/inference_ensemble.py

import argparse
from pathlib import Path
import numpy as np
import pandas as pd

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from .config import (
    SAMPLE_SUB,
    TEST_IMG_DIR,
    TRAIN_CSV,
    TRAIN_IMG_DIR,
    NUM_WORKERS,
    DEVICE,
    NUM_STATES,
    SEED,
)
from .dataset import GeoDataset
from .model import MultiViewGeoModel
from .utils import haversine_distance, classification_topk_score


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


def build_val_loader_from_fold(batch_size: int, fold: int, n_splits: int = 5):
    from sklearn.model_selection import StratifiedKFold

    df = pd.read_csv(TRAIN_CSV)
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=SEED)

    for fold_idx, (_, val_idx) in enumerate(skf.split(df, df["state_idx"])):
        if fold_idx != fold:
            continue
        val_df = df.iloc[val_idx].reset_index(drop=True)
        break
    else:
        raise ValueError(f"Fold {fold} not found with n_splits={n_splits}")

    ds = GeoDataset(val_df, TRAIN_IMG_DIR, train=True)
    loader = DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=True,
        persistent_workers=(NUM_WORKERS > 0),
        prefetch_factor=2 if NUM_WORKERS > 0 else None,
    )
    return loader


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


def save_submission_from_logits_and_gps(sub_df, logits, gps, out_path: Path):
    probs = torch.softmax(logits, dim=1)
    top5 = probs.topk(k=5, dim=1).indices.cpu().numpy()

    out = sub_df.copy()
    out["predicted_state_idx_1"] = top5[:, 0]
    out["predicted_state_idx_2"] = top5[:, 1]
    out["predicted_state_idx_3"] = top5[:, 2]
    out["predicted_state_idx_4"] = top5[:, 3]
    out["predicted_state_idx_5"] = top5[:, 4]
    out["predicted_latitude"] = gps[:, 0].float().cpu().numpy()
    out["predicted_longitude"] = gps[:, 1].float().cpu().numpy()

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(out_path, index=False)


def evaluate_on_val(val_loader, logits, gps):
    all_states = []
    all_lat_true = []
    all_lon_true = []

    for _, tgt_state, tgt_gps in val_loader:
        all_states.append(tgt_state)
        all_lat_true.append(tgt_gps[:, 0])
        all_lon_true.append(tgt_gps[:, 1])

    states = torch.cat(all_states, dim=0)
    lat_true = torch.cat(all_lat_true, dim=0)
    lon_true = torch.cat(all_lon_true, dim=0)

    probs = torch.softmax(logits, dim=1).cpu()
    gps_cpu = gps.cpu()
    lat_pred = gps_cpu[:, 0]
    lon_pred = gps_cpu[:, 1]

    top1, w_topk = classification_topk_score(probs, states)
    top1, w_topk = classification_topk_score(logits.cpu(), states)

    dist = haversine_distance(lat_true, lon_true, lat_pred, lon_pred)
    mean_km = dist.mean().item()
    gps_score = max(0.0, 1.0 - (mean_km / 5000.0))
    final = 0.70 * w_topk + 0.30 * gps_score

    return {
        "top1": top1,
        "w_topk": w_topk,
        "mean_km": mean_km,
        "gps_score": gps_score,
        "final": final,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt_a", type=str, required=True)
    parser.add_argument("--ckpt_b", type=str, required=True)

    parser.add_argument("--out_dir", type=str, default="outputs/ensemble_sweep")
    parser.add_argument("--batch_size", type=int, default=32)

    parser.add_argument("--backbone", type=str, default="dinov2_vitl14",
                        choices=["dinov2_vitl14", "dinov2_vitb14"])

    parser.add_argument("--unfreeze_last_k", type=int, default=8)
    parser.add_argument("--attn_heads", type=int, default=8)
    parser.add_argument("--attn_layers", type=int, default=1)

    parser.add_argument("--tta_scales", type=str, default="266,294")
    parser.add_argument("--no_amp", action="store_true")

    parser.add_argument("--do_val", action="store_true")
    parser.add_argument("--val_fold", type=int, default=0)
    parser.add_argument("--val_batch_size", type=int, default=32)

    args = parser.parse_args()
    torch.backends.cudnn.benchmark = True

    amp = (not args.no_amp)

    scales = [int(x.strip()) for x in args.tta_scales.split(",") if x.strip()]
    if len(scales) == 0:
        raise ValueError("tta_scales parsed to empty list")
    for s in scales:
        if s % 14 != 0:
            raise ValueError(f"TTA scale {s} is not divisible by 14 (required for ViT-14).")

    WEIGHT_GRID = [
        (0.08, 0.03),
        (0.10, 0.05),
        (0.12, 0.05),
        (0.15, 0.07),
        (0.10, 0.10),
    ]

    ckpt_a = Path(args.ckpt_a)
    ckpt_b = Path(args.ckpt_b)

    print(f"Loading A: {ckpt_a}")
    model_a = load_model(ckpt_a, args.backbone, args.unfreeze_last_k, args.attn_heads, args.attn_layers)

    print(f"Loading B: {ckpt_b}")
    model_b = load_model(ckpt_b, args.backbone, args.unfreeze_last_k, args.attn_heads, args.attn_layers)

    loader, sub_df = build_test_loader(args.batch_size)

    all_logits_A, all_gps_A = [], []
    all_logits_B, all_gps_B = [], []

    print("\nRunning base forward passes (A and B) over test set ...")
    for imgs, _ in loader:
        imgs = imgs.to(DEVICE, non_blocking=True)

        logits_a, gps_a = forward_multiscale_tta_logits(model_a, imgs, scales, amp=amp)
        logits_b, gps_b = forward_multiscale_tta_logits(model_b, imgs, scales, amp=amp)

        all_logits_A.append(logits_a.float().cpu())
        all_gps_A.append(gps_a.float().cpu())
        all_logits_B.append(logits_b.float().cpu())
        all_gps_B.append(gps_b.float().cpu())

    logits_A = torch.cat(all_logits_A, dim=0)  
    gps_A = torch.cat(all_gps_A, dim=0)        
    logits_B = torch.cat(all_logits_B, dim=0)
    gps_B = torch.cat(all_gps_B, dim=0)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    val_metrics_table = []
    if args.do_val:
        val_loader = build_val_loader_from_fold(args.val_batch_size, fold=args.val_fold)

        all_vlogits_A, all_vgps_A = [], []
        all_vlogits_B, all_vgps_B = [], []

        print(f"\nRunning base forward passes (A and B) over VAL fold {args.val_fold} ...")
        for imgs, _, _ in val_loader:
            imgs = imgs.to(DEVICE, non_blocking=True)
            la, ga = forward_multiscale_tta_logits(model_a, imgs, scales, amp=amp)
            lb, gb = forward_multiscale_tta_logits(model_b, imgs, scales, amp=amp)
            all_vlogits_A.append(la.float().cpu())
            all_vgps_A.append(ga.float().cpu())
            all_vlogits_B.append(lb.float().cpu())
            all_vgps_B.append(gb.float().cpu())

        vlogits_A = torch.cat(all_vlogits_A, dim=0)
        vgps_A = torch.cat(all_vgps_A, dim=0)
        vlogits_B = torch.cat(all_vlogits_B, dim=0)
        vgps_B = torch.cat(all_vgps_B, dim=0)

    print("\nSweeping weights and writing submissions ...")
    for wA_state, wA_gps in WEIGHT_GRID:
        wB_state = 1.0 - wA_state
        wB_gps = 1.0 - wA_gps

        logits = wA_state * logits_A + wB_state * logits_B
        gps = wA_gps * gps_A + wB_gps * gps_B

        out_name = f"submission_Astate{wA_state:.2f}_Agps{wA_gps:.2f}.csv"
        out_path = out_dir / out_name
        save_submission_from_logits_and_gps(sub_df, logits, gps, out_path)
        print(f"Saved {out_name}")

        if args.do_val:
            vlogits = wA_state * vlogits_A + wB_state * vlogits_B
            vgps = wA_gps * vgps_A + wB_gps * vgps_B
            m = evaluate_on_val(val_loader, vlogits, vgps)
            val_metrics_table.append((wA_state, wA_gps, m["final"], m["w_topk"], m["mean_km"]))
            print(f"   VAL: final={m['final']:.4f} | w_topk={m['w_topk']:.4f} | km={m['mean_km']:.1f}")

    if args.do_val and val_metrics_table:
        val_metrics_table.sort(key=lambda x: x[2], reverse=True)
        print("\n=== VAL sweep ranking (best first) ===")
        for wA_state, wA_gps, final, w_topk, km in val_metrics_table:
            print(f"A_state={wA_state:.2f} A_gps={wA_gps:.2f} | final={final:.4f} | w_topk={w_topk:.4f} | km={km:.1f}")

    print(f"\nDone. Submissions in: {out_dir.resolve()}")


if __name__ == "__main__":
    main()
