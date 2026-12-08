from dataclasses import dataclass
from typing import List

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class CausalEdge:
    """
    Directed causal edge between events.

    Attributes:
        cause_idx: index of the cause event.
        effect_idx: index of the effect event.
        relation: type of relation, default "causal".
    """
    cause_idx: int
    effect_idx: int
    relation: str = "causal"


class CausalGraphPredictor(nn.Module):
    """
    Predict a directed causal graph over event embeddings.

    Given event_emb [B, E, d], it outputs adjacency logits [B, E, E],
    where adj_logits[:, i, j] is the logit for edge i->j.
    """

    def __init__(
        self,
        d_model: int = 512,
        hidden_dim: int = 256,
        num_message_passing_layers: int = 1,
        graph_type: str = "learned",
    ):
        super().__init__()
        self.d_model = d_model
        self.hidden_dim = hidden_dim
        self.num_message_passing_layers = max(1, int(num_message_passing_layers))
        valid_graph_types = {"learned", "fixed_temporal", "random", "reverse", "fully_connected"}
        if graph_type not in valid_graph_types:
            raise ValueError(f"Unknown causal graph type: {graph_type}")
        self.graph_type = graph_type

        # Edge prediction MLP
        self.mlp = nn.Sequential(
            nn.Linear(3 * d_model, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )

        # Linear layers for multi-layer causal message passing
        self.msg_linears = nn.ModuleList([
            nn.Linear(d_model, d_model) for _ in range(self.num_message_passing_layers)
        ])
        # Backward compatibility alias (keeps old code references safe)
        self.msg_linear = self.msg_linears[0]
        
        # Ablation control flags
        self.disable_message_passing = False

    def forward(self, event_emb: torch.Tensor, event_mask: torch.Tensor = None):
        """
        Args:
            event_emb: [B, E, d_model] event embeddings.
            event_mask: [B, E] valid mask (1=valid, 0=padding). Optional.

        Returns:
            adj_logits: [B, E, E] directed adjacency logits.
            event_updated: [B, E, d_model] causally updated events (if mask provided, else None).
            event_order: [B, E] a simple ordering (currently identity 0..E-1).
        """
        B, E, _ = event_emb.shape

        if self.graph_type == "learned":
            h_i = event_emb.unsqueeze(2).expand(B, E, E, -1)  # [B, E, E, d]
            h_j = event_emb.unsqueeze(1).expand(B, E, E, -1)  # [B, E, E, d]

            pair = torch.cat([h_i, h_j, torch.abs(h_i - h_j)], dim=-1)  # [B, E, E, 3d]
            adj_logits = self.mlp(pair).squeeze(-1)  # [B, E, E]
        else:
            adj_logits = self._fixed_structure_logits(B, E, event_emb.device)

        event_updated = None
        if event_mask is not None:
            if self.disable_message_passing:
                # Ablation: predict causal graph but don't use it for message passing
                event_updated = event_emb
            else:
                event_updated = self.propagate_causal_messages(event_emb, adj_logits, event_mask)

        # Simple ordering: out_deg - in_deg score
        probs = torch.sigmoid(adj_logits)
        diag_mask = 1.0 - torch.eye(E, device=event_emb.device).unsqueeze(0)
        probs = probs * diag_mask
        if event_mask is not None:
            valid_mask = event_mask.unsqueeze(1) * event_mask.unsqueeze(2)
            probs = probs * valid_mask
        
        out_deg = probs.sum(dim=2)  # [B, E]
        in_deg = probs.sum(dim=1)   # [B, E]
        score = out_deg - in_deg
        if event_mask is not None:
            score = score.masked_fill(event_mask == 0, float("-inf"))
        event_order = torch.argsort(score, dim=1, descending=True)  # [B, E]

        return adj_logits, event_updated, event_order

    def _fixed_structure_logits(self, batch_size: int, event_num: int, device: torch.device) -> torch.Tensor:
        """Build non-learned graph logits for graph-structure ablation."""
        idx = torch.arange(event_num, device=device)
        src = idx.view(event_num, 1)
        dst = idx.view(1, event_num)

        if self.graph_type == "fixed_temporal":
            edges = src < dst
        elif self.graph_type == "reverse":
            edges = src > dst
        elif self.graph_type == "fully_connected":
            edges = src != dst
        elif self.graph_type == "random":
            # Deterministic pseudo-random structure from node indices.
            scores = torch.sin((src.float() + 1.0) * 12.9898 + (dst.float() + 1.0) * 78.233)
            scores = torch.remainder(scores * 43758.5453, 1.0)
            edges = (scores > 0.5) & (src != dst)
        else:
            raise ValueError(f"Unknown causal graph type: {self.graph_type}")

        logits = torch.full((event_num, event_num), -4.0, device=device)
        logits = logits.masked_fill(edges, 4.0)
        logits = logits.masked_fill(torch.eye(event_num, dtype=torch.bool, device=device), -4.0)
        return logits.unsqueeze(0).expand(batch_size, event_num, event_num)

    def propagate_causal_messages(
        self,
        event_emb: torch.Tensor,
        adjacency: torch.Tensor,
        event_mask: torch.Tensor,
        adjacency_is_probability: bool = False,
    ) -> torch.Tensor:
        """
        Perform multi-layer causal message passing over events.

        Args:
            event_emb: [B, E, d_model] raw event embeddings.
            adj_logits: [B, E, E] logits where adj_logits[:, i, j] is i->j.
            event_mask: [B, E] mask, 0 entries are ignored during aggregation.

        Returns:
            event_updated: [B, E, d_model] causally enhanced events.
        """
        B, E, _ = event_emb.shape

        # Edge probabilities and masking
        probs = adjacency if adjacency_is_probability else torch.sigmoid(adjacency)

        # Remove self loops
        diag_mask = 1.0 - torch.eye(E, device=event_emb.device).unsqueeze(0)  # [1, E, E]
        probs = probs * diag_mask

        # Mask out invalid events as sources/targets
        valid_mask = event_mask.unsqueeze(1) * event_mask.unsqueeze(2)  # [B, E, E]
        probs = probs * valid_mask

        # Multi-layer message passing.
        # Each layer uses the same adjacency probabilities, while node features are updated layer by layer.
        event_updated = event_emb
        for msg_linear in self.msg_linears:
            # Aggregate incoming messages: event_causal[:, j] = sum_i p(i->j) * event_updated[i]
            event_causal = torch.bmm(probs.transpose(1, 2), event_updated)  # [B, E, d]
            # Linear transform then residual update
            event_updated = event_updated + msg_linear(event_causal)
        return event_updated


def build_fully_connected_adjacency(event_mask: torch.Tensor, dtype=None) -> torch.Tensor:
    """Build a fixed, loop-free adjacency normalized over valid incoming edges."""
    if event_mask is None or event_mask.dim() != 2:
        raise ValueError('event_mask with shape [B, E] is required')
    dtype = dtype or torch.float32
    valid = event_mask.to(dtype=dtype)
    batch_size, event_num = valid.shape
    adjacency = valid.unsqueeze(2) * valid.unsqueeze(1)
    eye = torch.eye(event_num, device=event_mask.device, dtype=dtype).unsqueeze(0)
    adjacency = adjacency * (1.0 - eye)
    # A[i, j] is i -> j; normalize each target j by its number of valid sources.
    incoming = adjacency.sum(dim=1, keepdim=True).clamp_min(1.0)
    return (adjacency / incoming).detach()
