"""Non-LLM prompt conditioning for the WTS caption decoder.

The module implements the P-A/P-B/P-C prompt equivalences as continuous
conditioning vectors.  It deliberately does not accept captions, timestamps,
attributes, or ground-truth phase labels in its forward path.  P-C phase
prototypes are updated only by the training-side helper in the ECSR model and
are then selected from predicted phase probabilities during decoding.
"""

from __future__ import annotations

from typing import Dict, Optional

import torch
import torch.nn as nn


def _slot_codes(num_slots: int, hidden_dim: int) -> torch.Tensor:
    """Create deterministic, non-trainable role codes for P-B/P-C slots."""
    position = torch.arange(num_slots, dtype=torch.float32).unsqueeze(1)
    div_term = torch.exp(
        torch.arange(0, hidden_dim, 2, dtype=torch.float32)
        * (-torch.log(torch.tensor(10000.0)) / hidden_dim)
    )
    codes = torch.zeros(num_slots, hidden_dim, dtype=torch.float32)
    codes[:, 0::2] = torch.sin(position * div_term)
    if hidden_dim > 1:
        codes[:, 1::2] = torch.cos(position * div_term[: codes[:, 1::2].shape[1]])
    return codes


class PromptConditioner(nn.Module):
    """Fuse a fixed-size continuous prompt into an event context.

    ``event_context`` has shape ``[B, K, H]`` and the returned tensor keeps the
    same shape.  The LSTM decoder therefore keeps its original input size and
    layer structure.  P-A and P-B both use four learnable tokens; P-B/P-C also
    add deterministic slot-role codes so that pooling does not erase the
    location/attention/behavior/context slot distinction.
    """

    VALID_TYPES = {"none", "pa", "pb", "pc"}

    def __init__(self, opt):
        super().__init__()
        prompt_type = str(getattr(opt, "prompt_type", "none")).lower()
        if prompt_type not in self.VALID_TYPES:
            raise ValueError(
                "prompt_type must be one of none, pa, pb, pc; got {}".format(
                    prompt_type
                )
            )

        self.prompt_type = prompt_type
        self.hidden_dim = int(getattr(opt, "hidden_dim", 512))
        self.prompt_token_num = int(getattr(opt, "prompt_token_num", 4))
        self.num_phase_classes = int(getattr(opt, "num_phase_classes", 5))
        if self.prompt_token_num <= 0:
            raise ValueError("prompt_token_num must be positive")
        if self.hidden_dim <= 0:
            raise ValueError("hidden_dim must be positive")

        if self.prompt_type == "none":
            self.prompt_tokens = None
            self.prompt_fusion = None
            self.register_buffer("prompt_role_codes", torch.empty(0), persistent=False)
            self.register_buffer(
                "phase_prototypes",
                torch.empty(0),
                persistent=False,
            )
            self.register_buffer(
                "phase_prototype_counts",
                torch.empty(0),
                persistent=False,
            )
            return

        self.prompt_tokens = nn.Parameter(
            torch.empty(self.prompt_token_num, self.hidden_dim)
        )
        nn.init.normal_(self.prompt_tokens, mean=0.0, std=0.02)

        if self.prompt_type in {"pb", "pc"}:
            self.register_buffer(
                "prompt_role_codes",
                _slot_codes(self.prompt_token_num, self.hidden_dim),
            )
        else:
            self.register_buffer(
                "prompt_role_codes",
                torch.zeros(self.prompt_token_num, self.hidden_dim),
            )

        self.prompt_fusion = nn.Sequential(
            nn.LayerNorm(self.hidden_dim * 2),
            nn.Linear(self.hidden_dim * 2, self.hidden_dim),
        )

        if self.prompt_type == "pc":
            self.register_buffer(
                "phase_prototypes",
                torch.zeros(self.num_phase_classes, self.hidden_dim),
            )
            self.register_buffer(
                "phase_prototype_counts",
                torch.zeros(self.num_phase_classes),
            )
        else:
            self.register_buffer("phase_prototypes", torch.empty(0), persistent=False)
            self.register_buffer(
                "phase_prototype_counts", torch.empty(0), persistent=False
            )

    @property
    def enabled(self) -> bool:
        return self.prompt_type != "none"

    @property
    def uses_phase_prototypes(self) -> bool:
        return self.prompt_type == "pc"

    @property
    def trainable_parameter_count(self) -> int:
        return sum(parameter.numel() for parameter in self.parameters())

    def _pooled_prompt(self, batch_size: int, query_count: int, device, dtype):
        tokens = self.prompt_tokens.to(device=device, dtype=dtype)
        role_codes = self.prompt_role_codes.to(device=device, dtype=dtype)
        pooled = (tokens + role_codes).mean(dim=0)
        return pooled.view(1, 1, self.hidden_dim).expand(
            batch_size, query_count, self.hidden_dim
        )

    def forward(
        self,
        event_context: torch.Tensor,
        phase_logits: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Fuse prompt conditioning without any ground-truth input."""
        if not self.enabled:
            return event_context
        if event_context.dim() != 3 or event_context.shape[-1] != self.hidden_dim:
            raise ValueError(
                "event_context must be [B, K, {}], got {}".format(
                    self.hidden_dim, tuple(event_context.shape)
                )
            )

        batch_size, query_count, _ = event_context.shape
        prompt = self._pooled_prompt(
            batch_size, query_count, event_context.device, event_context.dtype
        )

        if self.uses_phase_prototypes:
            if phase_logits is None:
                raise RuntimeError(
                    "P-C requires predicted phase logits; GT phase is not accepted"
                )
            if phase_logits.shape[:2] != event_context.shape[:2]:
                raise ValueError(
                    "phase logits shape {} does not match event context {}".format(
                        tuple(phase_logits.shape), tuple(event_context.shape)
                    )
                )
            if phase_logits.shape[-1] != self.num_phase_classes:
                raise ValueError(
                    "phase logits have {} classes, expected {}".format(
                        phase_logits.shape[-1], self.num_phase_classes
                    )
                )
            phase_probs = torch.softmax(phase_logits, dim=-1)
            prototypes = self.phase_prototypes.to(
                device=event_context.device, dtype=event_context.dtype
            )
            prompt = prompt + phase_probs.matmul(prototypes)

        return self.prompt_fusion(
            torch.cat((event_context, prompt), dim=-1)
        )

    @torch.no_grad()
    def update_phase_prototypes(
        self, matched_features: torch.Tensor, phase_labels: torch.Tensor
    ) -> None:
        """Update P-C prototypes from matched *training* representations.

        The caller is responsible for invoking this method only on training
        matches.  It is intentionally separate from ``forward`` so inference
        has no path that can consume ground-truth phase labels.
        """
        if not self.uses_phase_prototypes:
            return
        if matched_features.numel() == 0:
            return
        features = matched_features.detach().reshape(-1, self.hidden_dim)
        labels = phase_labels.detach().long().reshape(-1)
        if features.shape[0] != labels.shape[0]:
            raise ValueError(
                "prototype feature/label count mismatch: {} vs {}".format(
                    features.shape[0], labels.shape[0]
                )
            )
        finite = torch.isfinite(features).all(dim=1)
        features = features[finite]
        labels = labels[finite]
        for phase_id in range(self.num_phase_classes):
            selected = features[labels == phase_id]
            if selected.numel() == 0:
                continue
            count = float(selected.shape[0])
            old_count = self.phase_prototype_counts[phase_id].item()
            new_count = old_count + count
            batch_mean = selected.mean(dim=0).to(self.phase_prototypes.dtype)
            if old_count <= 0.0:
                self.phase_prototypes[phase_id].copy_(batch_mean)
            else:
                old_mean = self.phase_prototypes[phase_id]
                updated = (old_mean * old_count + batch_mean * count) / new_count
                old_mean.copy_(updated)
            self.phase_prototype_counts[phase_id] = new_count

    def prototype_status(self) -> Dict[str, object]:
        if not self.uses_phase_prototypes:
            return {"enabled": False, "counts": []}
        return {
            "enabled": True,
            "counts": [
                float(value) for value in self.phase_prototype_counts.detach().cpu()
            ],
            "num_phases_with_samples": int(
                (self.phase_prototype_counts > 0).sum().item()
            ),
        }
