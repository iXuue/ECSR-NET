"""WTS phase supervision utilities.

The WTS phase labels are training targets only.  They are applied after the
existing Hungarian proposal/ground-truth matching, so no phase label or phase
timestamp is passed to the decoder during inference.
"""

from __future__ import annotations

from typing import Dict, List, Sequence, Tuple

import torch
import torch.nn.functional as F


def _normalise_indices(indices):
    """Accept the matcher pair or the full ``(pair, many2one)`` result."""
    if isinstance(indices, tuple) and len(indices) == 2:
        first = indices[0]
        if isinstance(first, list):
            return first
    return indices


def _matched_phase_data(phase_logits: torch.Tensor, targets: Sequence[dict], indices):
    """Collect matched logits and phase ids in deterministic batch order."""
    pairs = _normalise_indices(indices)
    logits: List[torch.Tensor] = []
    phases: List[torch.Tensor] = []
    if len(pairs) != len(targets):
        raise ValueError(
            "phase matching batch mismatch: {} pairs for {} targets".format(
                len(pairs), len(targets)))
    for batch_id, (src_ids, tgt_ids) in enumerate(pairs):
        phase_labels = targets[batch_id].get('phase_labels')
        if phase_labels is None:
            raise KeyError(
                'phase_labels is required for phase supervision; '
                'inference must not call this training-only branch')
        if src_ids.numel() == 0:
            continue
        logits.append(phase_logits[batch_id, src_ids])
        phases.append(phase_labels[tgt_ids].long())
    if logits:
        return torch.cat(logits, dim=0), torch.cat(phases, dim=0)
    empty_logits = phase_logits.reshape(-1, phase_logits.shape[-1])[:0]
    empty_phases = torch.empty(0, dtype=torch.long, device=phase_logits.device)
    return empty_logits, empty_phases


def phase_classification_loss(
    phase_logits: torch.Tensor,
    targets: Sequence[dict],
    indices,
    num_classes: int,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Cross-entropy and accuracy on matched proposal/event representations."""
    matched_logits, phase_labels = _matched_phase_data(phase_logits, targets, indices)
    if matched_logits.shape[-1] != int(num_classes):
        raise ValueError(
            'phase head dimension {} != num_classes {}'.format(
                matched_logits.shape[-1], num_classes))
    if matched_logits.shape[0] == 0:
        loss = phase_logits.sum() * 0.0
        return loss, {'phase_accuracy': 0.0, 'phase_samples': 0.0}
    loss = F.cross_entropy(matched_logits, phase_labels, reduction='mean')
    accuracy = (matched_logits.argmax(dim=-1) == phase_labels).float().mean()
    return loss, {
        'phase_accuracy': float(accuracy.detach().cpu()),
        'phase_samples': float(phase_labels.numel()),
    }


def phase_direction_ranking_loss(
    phase_logits: torch.Tensor,
    targets: Sequence[dict],
    indices,
    margin: float = 0.5,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Rank matched event representations by their WTS phase ids.

    For every matched pair with phase ``a < b``, the expected phase score of
    event ``b`` is required to exceed that of event ``a`` by ``margin``.  Pairs
    with equal labels are ignored.  This is intentionally independent of
    proposal timestamps and only uses the already computed matching.
    """
    pairs = _normalise_indices(indices)
    pair_losses: List[torch.Tensor] = []
    pair_correct: List[torch.Tensor] = []
    phase_values = torch.arange(
        phase_logits.shape[-1], device=phase_logits.device, dtype=phase_logits.dtype
    )
    for batch_id, (src_ids, tgt_ids) in enumerate(pairs):
        phase_labels = targets[batch_id].get('phase_labels')
        if phase_labels is None:
            raise KeyError('phase_labels is required for phase direction supervision')
        if src_ids.numel() < 2:
            continue
        scores = torch.softmax(phase_logits[batch_id, src_ids], dim=-1).matmul(phase_values)
        labels = phase_labels[tgt_ids].long()
        for left in range(int(labels.numel())):
            for right in range(left + 1, int(labels.numel())):
                left_phase = int(labels[left].item())
                right_phase = int(labels[right].item())
                if left_phase == right_phase:
                    continue
                if left_phase < right_phase:
                    earlier, later = scores[left], scores[right]
                else:
                    earlier, later = scores[right], scores[left]
                pair_losses.append(F.relu(float(margin) - (later - earlier)))
                pair_correct.append((later > earlier).float())

    if not pair_losses:
        loss = phase_logits.sum() * 0.0
        return loss, {'phase_direction_accuracy': 0.0, 'phase_direction_pairs': 0.0}
    loss = torch.stack(pair_losses).mean()
    accuracy = torch.stack(pair_correct).mean()
    return loss, {
        'phase_direction_accuracy': float(accuracy.detach().cpu()),
        'phase_direction_pairs': float(len(pair_losses)),
    }

