from dataclasses import dataclass
from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class EventSegment:
    """
    Representation of a video event node.

    Attributes:
        start: start frame index (can be estimated from attention argmax if needed).
        end: end frame index (same as start/end estimation comment above).
        embedding: event-level feature vector.
    """
    start: int
    end: int
    embedding: torch.Tensor


class VideoEventExtractor(nn.Module):
    """
    Learnable event extractor from video features via cross-attention.

    Given [B, T, d_model] video features, it learns num_events queries and
    attends over the temporal dimension to produce event-level embeddings.
    """

    def __init__(self, d_model: int = 512, num_events: int = 6, n_heads: int = 8, dropout: float = 0.1):
        super().__init__()
        self.d_model = d_model
        self.num_events = num_events
        self.n_heads = n_heads

        # Learnable event queries [E, d]
        self.event_queries = nn.Parameter(torch.randn(num_events, d_model))
        nn.init.normal_(self.event_queries, mean=0.0, std=0.02)

        # Multi-head attention for event extraction
        try:
            self.attn = nn.MultiheadAttention(
                embed_dim=d_model,
                num_heads=n_heads,
                dropout=dropout,
                batch_first=True,
            )
            self.attn_batch_first = True
        except TypeError:
            self.attn = nn.MultiheadAttention(
                embed_dim=d_model,
                num_heads=n_heads,
                dropout=dropout,
            )
            self.attn_batch_first = False
        self.norm = nn.LayerNorm(d_model)

    def forward(
        self, video_feat: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Args:
            video_feat: [B, T, d_model] video feature sequence.

        Returns:
            event_emb:  [B, E, d_model] event embeddings.
            event_mask: [B, E] mask (currently all ones for fixed E).
            attn:       [B, E, T] attention weights for interpretability.
        """
        B, T, _ = video_feat.shape
        device = video_feat.device
        E = self.num_events

        # Expand queries to batch size
        queries = self.event_queries.unsqueeze(0).expand(B, E, self.d_model)
        
        # Cross-attention: queries attend to video features. PyTorch 1.7
        # requires [sequence, batch, channel], while newer versions support
        # [batch, sequence, channel].
        if self.attn_batch_first:
            attn_query = queries
            attn_key = video_feat
            attn_value = video_feat
        else:
            attn_query = queries.transpose(0, 1)
            attn_key = video_feat.transpose(0, 1)
            attn_value = attn_key

        try:
            event_emb, attn_weights = self.attn(
                attn_query, attn_key, attn_value,
                need_weights=True, average_attn_weights=False
            )
        except TypeError:
            event_emb, attn_weights = self.attn(
                attn_query, attn_key, attn_value,
                need_weights=True
            )
        if not self.attn_batch_first:
            event_emb = event_emb.transpose(0, 1)
        
        # If need_weights=True and average_attn_weights=False, attn_weights is [B, E, n_heads, T]
        # We average over heads to get [B, E, T]
        if isinstance(attn_weights, tuple):
            attn_weights = attn_weights[0]
        if attn_weights.dim() == 4:
            # Newer PyTorch releases use [B, H, E, T], while some versions
            # expose [B, E, H, T]. Normalize both to [B, E, T].
            if attn_weights.shape[1] == self.n_heads and attn_weights.shape[2] == E:
                attn_weights = attn_weights.mean(dim=1)
            elif attn_weights.shape[1] == E and attn_weights.shape[2] == self.n_heads:
                attn_weights = attn_weights.mean(dim=2)
            else:
                raise RuntimeError(
                    "unexpected event attention shape: {}".format(tuple(attn_weights.shape))
                )
        
        event_emb = self.norm(event_emb)
        
        # Fixed event count -> full mask
        event_mask = torch.ones(B, E, dtype=torch.bool, device=device)

        return event_emb, event_mask, attn_weights
