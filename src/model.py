# src/model.py

import torch
import torch.nn as nn


def freeze_all(module: nn.Module):
    for p in module.parameters():
        p.requires_grad = False


def unfreeze_last_k_blocks_dinov2(backbone: nn.Module, k: int):
    if not hasattr(backbone, "blocks"):
        for p in backbone.parameters():
            p.requires_grad = True
        return

    blocks = backbone.blocks
    k = max(0, min(k, len(blocks)))

    for blk in blocks[-k:]:
        for p in blk.parameters():
            p.requires_grad = True

    if hasattr(backbone, "norm"):
        for p in backbone.norm.parameters():
            p.requires_grad = True


class MultiViewGeoModel(nn.Module):
    """
    Input: x [B, 4, 3, H, W]
    Output:
      logits_state [B, num_states]
      gps_pred     [B, 2]
    """

    def __init__(
        self,
        num_states: int,
        backbone_name: str = "dinov2_vitl14",
        unfreeze_last_k: int = 8,
        hidden_dim: int = 512,
        dropout: float = 0.3,
        attn_heads: int = 8,
        attn_layers: int = 1,
    ):
        super().__init__()

        if backbone_name not in ("dinov2_vitl14", "dinov2_vitb14"):
            raise ValueError(f"Unsupported backbone_name={backbone_name}")

        self.backbone_name = backbone_name
        self.backbone = torch.hub.load("facebookresearch/dinov2", backbone_name)

        freeze_all(self.backbone)
        unfreeze_last_k_blocks_dinov2(self.backbone, unfreeze_last_k)

        feat_dim = int(getattr(self.backbone, "embed_dim", 1024))

        # Direction embeddings: 4 directions
        self.dir_embed = nn.Parameter(torch.zeros(4, feat_dim))
        nn.init.trunc_normal_(self.dir_embed, std=0.02)

        # Small attention stack over 4 tokens
        self.attn_blocks = nn.ModuleList()
        for _ in range(attn_layers):
            self.attn_blocks.append(
                nn.TransformerEncoderLayer(
                    d_model=feat_dim,
                    nhead=attn_heads,
                    dim_feedforward=feat_dim * 4,
                    dropout=dropout,
                    activation="gelu",
                    batch_first=True,
                    norm_first=True,
                )
            )

        self.fusion = nn.Sequential(
            nn.Linear(feat_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
        )

        self.head_state = nn.Linear(hidden_dim, num_states)
        self.head_gps = nn.Linear(hidden_dim, 2)

    def forward(self, x: torch.Tensor):
        B, V, C, H, W = x.shape
        x = x.view(B * V, C, H, W)

        feats = self.backbone(x)          # [B*V, D]
        feats = feats.view(B, V, -1)      # [B, 4, D]

        feats = feats + self.dir_embed.unsqueeze(0)  # [B,4,D]

        for blk in self.attn_blocks:
            feats = blk(feats)  # [B,4,D]

        pooled = feats.mean(dim=1)  # [B,D]

        fused = self.fusion(pooled)  # [B, hidden]
        logits_state = self.head_state(fused)
        gps_pred = self.head_gps(fused)
        return logits_state, gps_pred
