"""Direct visual semantic prediction heads (Phase 3B Algorithm A).

Three controlled, mutually exclusive visual feature-reading strategies over
image-only visual representations Z_v = E_v(I):

  A1  GlobalLinearVisualHead   mean-pool over patches -> linear classifier
  A2  GlobalMLPVisualHead      mean-pool over patches -> 2-layer GELU MLP
  A3  MedicalConceptQueryHead  K learnable concept queries attending over spatial
                               visual tokens Z_v via multi-head cross-attention,
                               followed by per-concept linear readouts

Contract:
  * strictly image-only: never accepts report text, prompts, or answer tokens;
  * outputs K = 14 logits in canonical `factroute.constants.CONDITIONS` order
    in float32 for numerical stability under bf16 backbones;
  * A3 requires 3D patch token tensors (B, N_v, D_v) and optionally exposes
    attention weights (B, K, N_v) for spatial interpretability & diversity audits.
"""
import math

import torch
import torch.nn as nn

from ..constants import CONDITIONS

NUM_CONCEPTS = len(CONDITIONS)
HEAD_TYPES = ("linear", "mlp", "concept_query")


def _pool_tokens(visual_features, token_mask=None):
    """Pool (B, N, D) -> (B, D) or pass through (B, D)."""
    if visual_features.ndim == 2:
        return visual_features.float()
    if visual_features.ndim != 3:
        raise ValueError(
            f"expected 2D (B, D) or 3D (B, N, D) visual features, got {tuple(visual_features.shape)}"
        )
    x = visual_features.float()
    if token_mask is None:
        return x.mean(dim=1)
    m = token_mask.to(device=x.device, dtype=torch.float32).unsqueeze(-1)
    return (x * m).sum(dim=1) / m.sum(dim=1).clamp_min(1.0)


class GlobalLinearVisualHead(nn.Module):
    """A1: Global mean pooling followed by a linear multi-label classifier."""

    head_type = "linear"

    def __init__(self, in_dim, num_classes=NUM_CONCEPTS, use_layernorm=False):
        super().__init__()
        self.in_dim = int(in_dim)
        self.num_classes = int(num_classes)
        self.use_layernorm = bool(use_layernorm)
        self.norm = nn.LayerNorm(self.in_dim) if self.use_layernorm else nn.Identity()
        self.classifier = nn.Linear(self.in_dim, self.num_classes)

    def forward(self, visual_features, token_mask=None, return_attention=False):
        pooled = self.norm(_pool_tokens(visual_features, token_mask))
        logits = self.classifier(pooled)
        if return_attention:
            return logits, None
        return logits


class GlobalMLPVisualHead(nn.Module):
    """A2: Global mean pooling followed by a compact 2-layer MLP."""

    head_type = "mlp"

    def __init__(self, in_dim, num_classes=NUM_CONCEPTS, hidden_dim=512, dropout=0.1):
        super().__init__()
        self.in_dim = int(in_dim)
        self.num_classes = int(num_classes)
        self.hidden_dim = int(hidden_dim)
        self.dropout_p = float(dropout)
        self.net = nn.Sequential(
            nn.LayerNorm(self.in_dim),
            nn.Linear(self.in_dim, self.hidden_dim),
            nn.LayerNorm(self.hidden_dim),
            nn.GELU(),
            nn.Dropout(self.dropout_p),
            nn.Linear(self.hidden_dim, self.num_classes),
        )

    def forward(self, visual_features, token_mask=None, return_attention=False):
        pooled = _pool_tokens(visual_features, token_mask)
        logits = self.net(pooled)
        if return_attention:
            return logits, None
        return logits


class MedicalConceptQueryHead(nn.Module):
    """A3: Learnable per-observation queries with cross-attention over Z_v.

    For observation k in 0..K-1:
        z_k = CrossAttention(q_k, K_proj(LN(Z_v)), V_proj(LN(Z_v)))
        logit_k = W_k^T LN(q_k + z_k) + b_k
        p_k = sigmoid(logit_k)
    """

    head_type = "concept_query"

    def __init__(self, in_dim, num_classes=NUM_CONCEPTS, query_dim=256,
                 num_heads=8, dropout=0.1):
        super().__init__()
        self.in_dim = int(in_dim)
        self.num_classes = int(num_classes)
        self.query_dim = int(query_dim)
        self.num_heads = int(num_heads)
        self.dropout_p = float(dropout)
        if self.query_dim % self.num_heads != 0:
            raise ValueError(
                f"query_dim ({self.query_dim}) must be divisible by num_heads ({self.num_heads})"
            )

        self.vision_norm = nn.LayerNorm(self.in_dim)
        self.k_proj = nn.Linear(self.in_dim, self.query_dim)
        self.v_proj = nn.Linear(self.in_dim, self.query_dim)
        self.concept_queries = nn.Parameter(
            torch.empty(self.num_classes, self.query_dim)
        )
        self.query_norm = nn.LayerNorm(self.query_dim)
        self.cross_attn = nn.MultiheadAttention(
            embed_dim=self.query_dim,
            num_heads=self.num_heads,
            dropout=self.dropout_p,
            batch_first=True,
        )
        self.out_norm = nn.LayerNorm(self.query_dim)
        self.out_drop = nn.Dropout(self.dropout_p)
        self.class_weight = nn.Parameter(torch.empty(self.num_classes, self.query_dim))
        self.class_bias = nn.Parameter(torch.zeros(self.num_classes))
        self._reset_parameters()

    def _reset_parameters(self):
        nn.init.normal_(self.concept_queries, mean=0.0, std=0.02)
        nn.init.normal_(self.class_weight, mean=0.0, std=1.0 / math.sqrt(self.query_dim))
        nn.init.zeros_(self.class_bias)

    def forward(self, visual_features, token_mask=None, return_attention=False):
        if visual_features.ndim != 3:
            raise ValueError(
                "MedicalConceptQueryHead requires 3D patch tokens (B, N_v, D_v), "
                f"got shape {tuple(visual_features.shape)}"
            )
        bsz = visual_features.shape[0]
        zv = self.vision_norm(visual_features.float())
        k = self.k_proj(zv)
        v = self.v_proj(zv)
        q = self.query_norm(self.concept_queries).unsqueeze(0).expand(bsz, -1, -1)
        key_padding_mask = None
        if token_mask is not None:
            key_padding_mask = ~token_mask.to(device=zv.device, dtype=torch.bool)
        attn_out, attn_weights = self.cross_attn(
            query=q,
            key=k,
            value=v,
            key_padding_mask=key_padding_mask,
            need_weights=bool(return_attention),
            average_attn_weights=True,
        )
        h = self.out_norm(q + self.out_drop(attn_out))
        logits = (h * self.class_weight.unsqueeze(0)).sum(dim=-1) + self.class_bias.unsqueeze(0)
        if return_attention:
            return logits, attn_weights
        return logits


def build_visual_head(head_type, in_dim, num_classes=NUM_CONCEPTS, **kwargs):
    """Factory constructing A1 (linear), A2 (mlp), or A3 (concept_query)."""
    ht = str(head_type).lower()
    if ht == "linear":
        return GlobalLinearVisualHead(
            in_dim=in_dim,
            num_classes=num_classes,
            use_layernorm=kwargs.get("use_layernorm", False),
        )
    if ht == "mlp":
        return GlobalMLPVisualHead(
            in_dim=in_dim,
            num_classes=num_classes,
            hidden_dim=kwargs.get("hidden_dim", 512),
            dropout=kwargs.get("dropout", 0.1),
        )
    if ht == "concept_query":
        return MedicalConceptQueryHead(
            in_dim=in_dim,
            num_classes=num_classes,
            query_dim=kwargs.get("query_dim", 256),
            num_heads=kwargs.get("num_heads", 8),
            dropout=kwargs.get("dropout", 0.1),
        )
    raise ValueError(f"unknown visual head_type {head_type!r}; choose from {HEAD_TYPES}")


def visual_head_summary(head):
    """Inventory metadata for provenance logging."""
    trainable = [n for n, p in head.named_parameters() if p.requires_grad]
    n_train = sum(p.numel() for p in head.parameters() if p.requires_grad)
    n_total = sum(p.numel() for p in head.parameters())
    return {
        "head_type": getattr(head, "head_type", type(head).__name__),
        "class_name": type(head).__name__,
        "in_dim": getattr(head, "in_dim", None),
        "num_classes": getattr(head, "num_classes", None),
        "trainable_parameters": int(n_train),
        "total_parameters": int(n_total),
        "trainable_parameter_names": trainable,
    }


__all__ = [
    "NUM_CONCEPTS",
    "HEAD_TYPES",
    "GlobalLinearVisualHead",
    "GlobalMLPVisualHead",
    "MedicalConceptQueryHead",
    "build_visual_head",
    "visual_head_summary",
]
