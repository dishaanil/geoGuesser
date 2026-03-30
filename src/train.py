# src/train.py

import argparse
import pandas as pd
from sklearn.model_selection import StratifiedKFold
import math

import torch
import torch.nn as nn
from torch.amp import autocast, GradScaler

from .config import (
    TRAIN_CSV,
    OUTPUT_DIR,
    NUM_STATES,
    BATCH_SIZE,
    NUM_EPOCHS,
    WEIGHT_DECAY,
    NUM_WORKERS,
    DEVICE,
    LAMBDA_REG,
    SEED,
    AMP,
    LR_BACKBONE,
    LR_HEAD,
    WARMUP_EPOCHS,     # <-- added
    MIN_LR_SCALE,      # <-- added
)
from .dataset import create_dataloaders
from .model import MultiViewGeoModel
from .utils import set_seed, haversine_distance, classification_topk_score


def train_one_epoch(model, loader, optimizer, criterion_cls, criterion_reg, scaler: GradScaler):
    model.train()
    total_loss = 0.0

    for imgs, tgt_state, tgt_gps in loader:
        imgs = imgs.to(DEVICE, non_blocking=True)
        tgt_state = tgt_state.to(DEVICE, non_blocking=True)
        tgt_gps = tgt_gps.to(DEVICE, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)

        with autocast("cuda", enabled=AMP):
            logits_state, gps_pred = model(imgs)
            loss_cls = criterion_cls(logits_state, tgt_state)
            loss_reg = criterion_reg(gps_pred, tgt_gps)
            loss = loss_cls + LAMBDA_REG * loss_reg

        if AMP:
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            optimizer.step()

        total_loss += loss.item() * imgs.size(0)

    return total_loss / len(loader.dataset)


def evaluate(model, loader, criterion_cls, criterion_reg):
    # METRICS EXACTLY AS BEFORE
    model.eval()
    total_loss = 0.0
    all_logits = []
    all_states = []
    all_lat_true = []
    all_lon_true = []
    all_lat_pred = []
    all_lon_pred = []

    with torch.no_grad():
        for imgs, tgt_state, tgt_gps in loader:
            imgs = imgs.to(DEVICE, non_blocking=True)
            tgt_state = tgt_state.to(DEVICE, non_blocking=True)
            tgt_gps = tgt_gps.to(DEVICE, non_blocking=True)

            with autocast("cuda", enabled=AMP):
                logits_state, gps_pred = model(imgs)
                loss_cls = criterion_cls(logits_state, tgt_state)
                loss_reg = criterion_reg(gps_pred, tgt_gps)
                loss = loss_cls + LAMBDA_REG * loss_reg

            total_loss += loss.item() * imgs.size(0)

            all_logits.append(logits_state.cpu())
            all_states.append(tgt_state.cpu())
            all_lat_true.append(tgt_gps[:, 0].cpu())
            all_lon_true.append(tgt_gps[:, 1].cpu())
            all_lat_pred.append(gps_pred[:, 0].cpu())
            all_lon_pred.append(gps_pred[:, 1].cpu())

    import torch as T

    logits = T.cat(all_logits, dim=0)
    states = T.cat(all_states, dim=0)
    lat_true = T.cat(all_lat_true, dim=0)
    lon_true = T.cat(all_lon_true, dim=0)
    lat_pred = T.cat(all_lat_pred, dim=0)
    lon_pred = T.cat(all_lon_pred, dim=0)

    top1, weighted_topk = classification_topk_score(logits, states)

    dist = haversine_distance(lat_true, lon_true, lat_pred, lon_pred)
    mean_dist_km = dist.mean().item()
    gps_score = max(0.0, 1.0 - (mean_dist_km / 5000.0))

    val_loss = total_loss / len(loader.dataset)
    final_score = 0.70 * weighted_topk + 0.30 * gps_score

    metrics = {
        "val_loss": val_loss,
        "top1_acc": top1,
        "weighted_topk": weighted_topk,
        "mean_dist_km": mean_dist_km,
        "gps_score": gps_score,
        "final_score": final_score,
    }
    return metrics


def build_optimizer(model: nn.Module, lr_backbone: float, lr_head: float, weight_decay: float):
    backbone_params, head_params = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if name.startswith("backbone."):
            backbone_params.append(p)
        else:
            head_params.append(p)

    return torch.optim.AdamW(
        [
            {"params": backbone_params, "lr": lr_backbone},
            {"params": head_params, "lr": lr_head},
        ],
        weight_decay=weight_decay,
    )


def make_warmup_cosine_scheduler(optimizer, total_epochs: int):
    """
    Epoch-based LR schedule:
      - warmup: linear ramp 0 -> 1 over WARMUP_EPOCHS
      - cosine decay: 1 -> MIN_LR_SCALE over remaining epochs
    Works with multiple param groups (backbone/head) automatically.
    """

    def lr_lambda(epoch_idx: int):
        # epoch_idx starts at 0 (before first scheduler.step()) in PyTorch
        if WARMUP_EPOCHS > 0 and epoch_idx < WARMUP_EPOCHS:
            return float(epoch_idx + 1) / float(WARMUP_EPOCHS)

        # cosine phase
        if total_epochs <= WARMUP_EPOCHS:
            return 1.0

        t = (epoch_idx - WARMUP_EPOCHS) / float(total_epochs - WARMUP_EPOCHS)
        t = max(0.0, min(1.0, t))
        cos = 0.5 * (1.0 + math.cos(math.pi * t))  # 1 -> 0
        return MIN_LR_SCALE + (1.0 - MIN_LR_SCALE) * cos

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--backbone", type=str, default="dinov2_vitl14",
                        choices=["dinov2_vitl14", "dinov2_vitb14"])
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=NUM_EPOCHS)
    parser.add_argument("--batch_size", type=int, default=BATCH_SIZE)
    parser.add_argument("--unfreeze_last_k", type=int, default=8)
    parser.add_argument("--lr_backbone", type=float, default=LR_BACKBONE)
    parser.add_argument("--lr_head", type=float, default=LR_HEAD)
    parser.add_argument("--label_smoothing", type=float, default=0.1)
    args = parser.parse_args()

    set_seed(SEED)
    df = pd.read_csv(TRAIN_CSV)

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)

    for fold_idx, (train_idx, val_idx) in enumerate(skf.split(df, df["state_idx"])):
        if fold_idx != args.fold:
            continue

        print(f"=== Backbone {args.backbone} | Fold {fold_idx} ===")
        train_df = df.iloc[train_idx].reset_index(drop=True)
        val_df = df.iloc[val_idx].reset_index(drop=True)

        train_loader, val_loader = create_dataloaders(
            train_df, val_df, args.batch_size, NUM_WORKERS
        )

        model = MultiViewGeoModel(
            num_states=NUM_STATES,
            backbone_name=args.backbone,
            unfreeze_last_k=args.unfreeze_last_k,
        ).to(DEVICE)

        criterion_cls = nn.CrossEntropyLoss(label_smoothing=args.label_smoothing)
        criterion_reg = nn.MSELoss()

        optimizer = build_optimizer(model, args.lr_backbone, args.lr_head, WEIGHT_DECAY)

        # ✅ Warmup + cosine scheduler (fix #5)
        scheduler = make_warmup_cosine_scheduler(optimizer, total_epochs=args.epochs)

        scaler = GradScaler(enabled=AMP)

        best_score = -1.0
        best_path = OUTPUT_DIR / f"best_{args.backbone}_fold{fold_idx}.pt"

        for epoch in range(1, args.epochs + 1):
            print(f"\nEpoch {epoch}/{args.epochs}")
            train_loss = train_one_epoch(model, train_loader, optimizer, criterion_cls, criterion_reg, scaler)
            metrics = evaluate(model, val_loader, criterion_cls, criterion_reg)

            # step scheduler once per epoch (after evaluation is fine)
            scheduler.step()

            # Optional: print LRs so you can verify warmup works
            lrs = [pg["lr"] for pg in optimizer.param_groups]
            print(f"LRs: backbone={lrs[0]:.2e} head={lrs[1]:.2e}")

            print(
                f"train_loss={train_loss:.4f} | "
                f"val_loss={metrics['val_loss']:.4f} | "
                f"top1={metrics['top1_acc']:.4f} | "
                f"w_topk={metrics['weighted_topk']:.4f} | "
                f"gps_km={metrics['mean_dist_km']:.1f} | "
                f"final={metrics['final_score']:.4f}"
            )

            if metrics["final_score"] > best_score:
                best_score = metrics["final_score"]
                torch.save({"model_state": model.state_dict(), "metrics": metrics}, best_path)
                print(f" >> Saved new best model to {best_path}")

        break


if __name__ == "__main__":
    main()
