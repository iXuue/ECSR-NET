"""
事件相关损失函数：
1. event_diversity_loss: 鼓励事件表示多样性
2. causal_sparsity_loss: 鼓励因果图稀疏性
3. causal_direction_loss: 鼓励因果方向一致性
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


def event_diversity_loss(event_emb: torch.Tensor, event_mask: torch.Tensor = None, temperature: float = 0.1):
    """
    事件多样性损失：鼓励不同事件表示之间的差异性
    
    Args:
        event_emb: [B, E, d] 事件嵌入
        event_mask: [B, E] 事件 mask (1=valid, 0=padding)
        temperature: 温度参数，控制 softmax 的锐度
    
    Returns:
        loss: 标量损失值
    """
    B, E, d = event_emb.shape
    
    # 计算事件之间的相似度矩阵
    # 归一化事件嵌入
    event_emb_norm = F.normalize(event_emb, p=2, dim=-1)  # [B, E, d]
    
    # 计算相似度矩阵 [B, E, E]
    similarity = torch.bmm(event_emb_norm, event_emb_norm.transpose(1, 2))  # [B, E, E]
    
    # 移除对角线（自相似度）
    eye_mask = torch.eye(E, device=event_emb.device).unsqueeze(0)  # [1, E, E]
    similarity = similarity * (1 - eye_mask)
    
    # 如果提供了 mask，mask 掉无效事件
    if event_mask is not None:
        valid_mask = event_mask.unsqueeze(1) * event_mask.unsqueeze(2)  # [B, E, E]
        similarity = similarity * valid_mask
        # 归一化：除以有效对的数量
        num_valid_pairs = valid_mask.sum(dim=(1, 2), keepdim=True) - valid_mask.sum(dim=1, keepdim=True).sum(dim=2, keepdim=True)  # 减去对角线
        num_valid_pairs = torch.clamp(num_valid_pairs, min=1.0)
        similarity = similarity / num_valid_pairs
    
    # 多样性损失：最小化事件之间的相似度
    # 使用 L2 损失鼓励相似度接近 0
    loss = (similarity ** 2).mean()
    
    return loss


def causal_sparsity_loss(adj_logits: torch.Tensor, event_mask: torch.Tensor = None, sparsity_target: float = 0.1):
    """
    因果图稀疏性损失：鼓励因果图稀疏（只有少数边）
    
    Args:
        adj_logits: [B, E, E] 因果邻接矩阵 logits
        event_mask: [B, E] 事件 mask
        sparsity_target: 目标稀疏度（期望的边比例）
    
    Returns:
        loss: 标量损失值
    """
    B, E, _ = adj_logits.shape
    
    # 转换为概率
    adj_probs = torch.sigmoid(adj_logits)  # [B, E, E]
    
    # 移除自环
    eye_mask = 1.0 - torch.eye(E, device=adj_logits.device).unsqueeze(0)  # [1, E, E]
    adj_probs = adj_probs * eye_mask
    
    # 如果提供了 mask，mask 掉无效事件
    if event_mask is not None:
        valid_mask = event_mask.unsqueeze(1) * event_mask.unsqueeze(2)  # [B, E, E]
        adj_probs = adj_probs * valid_mask
        # 计算有效边的数量
        num_valid_edges = (valid_mask * eye_mask).sum(dim=(1, 2), keepdim=True)
    else:
        num_valid_edges = (E * (E - 1))  # 总边数（排除自环）
    
    # 计算平均边概率
    edge_prob_mean = adj_probs.sum(dim=(1, 2), keepdim=True) / num_valid_edges
    
    # 稀疏性损失：鼓励平均边概率接近目标稀疏度
    loss = F.mse_loss(edge_prob_mean, torch.full_like(edge_prob_mean, sparsity_target))
    
    return loss


def causal_direction_loss(adj_logits: torch.Tensor, event_mask: torch.Tensor = None):
    """
    因果方向损失：鼓励因果图的方向性（不对称性）
    通过惩罚对称边来鼓励有向图
    
    Args:
        adj_logits: [B, E, E] 因果邻接矩阵 logits
        event_mask: [B, E] 事件 mask
    
    Returns:
        loss: 标量损失值
    """
    B, E, _ = adj_logits.shape
    
    # 转换为概率
    adj_probs = torch.sigmoid(adj_logits)  # [B, E, E]
    
    # 移除自环
    eye_mask = 1.0 - torch.eye(E, device=adj_logits.device).unsqueeze(0)  # [1, E, E]
    adj_probs = adj_probs * eye_mask
    
    # 如果提供了 mask，mask 掉无效事件
    if event_mask is not None:
        valid_mask = event_mask.unsqueeze(1) * event_mask.unsqueeze(2)  # [B, E, E]
        adj_probs = adj_probs * valid_mask
    
    # 计算对称性：如果 i->j 和 j->i 都存在，则是对称的
    adj_probs_T = adj_probs.transpose(1, 2)  # [B, E, E]
    symmetry = adj_probs * adj_probs_T  # [B, E, E]，对称边的概率
    
    # 方向损失：最小化对称边的概率
    loss = symmetry.mean()
    
    return loss


def compute_event_losses(event_aux: dict, 
                        diversity_weight: float = 0.1,
                        sparsity_weight: float = 0.1,
                        direction_weight: float = 0.1,
                        sparsity_target: float = 0.1):
    """
    计算所有事件相关损失
    
    Args:
        event_aux: 包含事件相关信息的字典
            - adj_logits: [B, E, E]
            - event_emb: [B, E, d]
            - event_updated: [B, E, d]
            - event_mask: [B, E]
        diversity_weight: 多样性损失权重
        sparsity_weight: 稀疏性损失权重
        direction_weight: 方向损失权重
        sparsity_target: 目标稀疏度
    
    Returns:
        losses: 字典，包含各项损失
    """
    losses = {}
    
    if event_aux is None:
        return losses
    
    graph_mode = event_aux.get('event_graph_mode', 'learned')
    adj_logits = event_aux.get('adj_logits')
    event_emb = event_aux.get('event_emb')
    event_updated = event_aux.get('event_updated')
    event_mask = event_aux.get('event_mask')
    
    # 使用更新后的事件嵌入计算多样性损失
    if event_updated is not None and diversity_weight > 0:
        losses['event_diversity_loss'] = diversity_weight * event_diversity_loss(
            event_updated, event_mask
        )
    
    # 因果稀疏性损失
    if graph_mode == 'learned' and adj_logits is not None and sparsity_weight > 0:
        losses['causal_sparsity_loss'] = sparsity_weight * causal_sparsity_loss(
            adj_logits, event_mask, sparsity_target
        )
    
    # 因果方向损失
    if graph_mode == 'learned' and adj_logits is not None and direction_weight > 0:
        losses['causal_direction_loss'] = direction_weight * causal_direction_loss(
            adj_logits, event_mask
        )
    
    return losses
