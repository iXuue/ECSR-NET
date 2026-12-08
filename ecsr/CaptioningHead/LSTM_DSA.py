# This file contains ShowAttendTell and AllImg model

# ShowAttendTell(Soft attention) is from Show, Attend and Tell: Neural Image Caption Generation with Visual Attention
# https://arxiv.org/abs/1502.03044

from __future__ import absolute_import
from __future__ import division
from __future__ import print_function

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.autograd import *

from ecsr.ops.modules import MSDeformAttnCap
from ecsr.prompt_conditioning import PromptConditioner

class Captioner(nn.Module):
    def __init__(self, opt):
        super(Captioner, self).__init__()
        self.opt = opt

        self.vocab_size = opt.vocab_size
        self.input_encoding_size = opt.input_encoding_size
        self.rnn_size = opt.rnn_size
        self.num_layers = opt.num_layers
        self.drop_prob_lm = opt.drop_prob
        self.max_caption_len = opt.max_caption_len

        self.scheduled_sampling_mode = str(
            getattr(opt, 'scheduled_sampling_mode', 'multinomial')
        ).lower()
        if self.scheduled_sampling_mode not in {'multinomial', 'greedy'}:
            raise ValueError(
                'scheduled_sampling_mode must be multinomial or greedy, got {}'.format(
                    self.scheduled_sampling_mode))

        self.pad_idx = int(getattr(opt, 'pad_idx', 0))
        self.bos_idx = int(getattr(opt, 'bos_idx', 0))
        self.eos_idx = int(getattr(opt, 'eos_idx', 0))
        self.caption_label_smoothing = float(
            getattr(opt, 'caption_label_smoothing', 0.0))
        if not 0.0 <= self.caption_label_smoothing < 1.0:
            raise ValueError(
                'caption_label_smoothing must be in [0, 1), got {}'.format(
                    self.caption_label_smoothing))
        self.caption_eos_loss_weight = float(
            getattr(opt, 'caption_eos_loss_weight', 1.0))
        if self.caption_eos_loss_weight <= 0.0:
            raise ValueError(
                'caption_eos_loss_weight must be positive, got {}'.format(
                    self.caption_eos_loss_weight))
        # Optional decoder-only auxiliary objective.  At a ground-truth EOS
        # position, require EOS to outrank every other vocabulary item by a
        # configurable margin.  The default weight is zero, so the original
        # decoder objective is unchanged unless a diagnostic config enables it.
        self.caption_eos_margin_weight = float(
            getattr(opt, 'caption_eos_margin_weight', 0.0))
        self.caption_eos_margin = float(
            getattr(opt, 'caption_eos_margin', 1.0))
        # Optional balanced EOS-boundary objective.  Unlike a plain EOS loss
        # weight, this objective also suppresses EOS at non-EOS positions and
        # therefore avoids turning EOS weighting into premature termination.
        self.caption_eos_boundary_weight = float(
            getattr(opt, 'caption_eos_boundary_weight', 0.0))
        if self.caption_eos_boundary_weight < 0.0:
            raise ValueError(
                'caption_eos_boundary_weight must be non-negative, got {}'.format(
                    self.caption_eos_boundary_weight))
        # Optional decoder-only EOS-vs-rest calibration objective.  It uses
        # the log-probability difference between EOS and the aggregate of all
        # non-EOS tokens, so non-EOS positions explicitly suppress EOS while
        # the single ground-truth EOS position promotes it.  The default is
        # zero to preserve the original objective exactly.
        self.caption_eos_binary_weight = float(
            getattr(opt, 'caption_eos_binary_weight', 0.0))
        if self.caption_eos_binary_weight < 0.0:
            raise ValueError(
                'caption_eos_binary_weight must be non-negative, got {}'.format(
                    self.caption_eos_binary_weight))
        self.caption_eos_binary_balanced = bool(
            getattr(opt, 'caption_eos_binary_balanced', False))
        if self.caption_eos_margin_weight < 0.0:
            raise ValueError(
                'caption_eos_margin_weight must be non-negative, got {}'.format(
                    self.caption_eos_margin_weight))
        if self.caption_eos_margin < 0.0:
            raise ValueError(
                'caption_eos_margin must be non-negative, got {}'.format(
                    self.caption_eos_margin))
        if len({self.pad_idx, self.bos_idx, self.eos_idx}) != 3:
            raise ValueError('PAD/BOS/EOS ids must be pairwise distinct')

        self.ss_prob = 0.0 # Schedule sampling probability
        self.embed = nn.Embedding(self.vocab_size + 1, self.input_encoding_size)

        self.logit = nn.Linear(self.rnn_size, self.vocab_size + 1)
        self.dropout = nn.Dropout(self.drop_prob_lm)

        self.init_weights()

    def init_weights(self):
        initrange = 0.1
        self.embed.weight.data.uniform_(-initrange, initrange)
        self.logit.bias.data.fill_(0)
        self.logit.weight.data.uniform_(-initrange, initrange)

    def init_hidden(self, batch_size):
        weight = next(self.parameters()).data
        return (weight.new(self.num_layers, batch_size, self.rnn_size).zero_(),
                weight.new(self.num_layers, batch_size, self.rnn_size).zero_())  # (h0, c0)

    def build_loss(self, input, target, mask):
        max_len = input.shape[1]
        target = target[:, :max_len].long()
        valid_mask = mask[:, :max_len].bool() & target.ne(self.pad_idx)
        if self.caption_label_smoothing > 0.0:
            # ``input`` already contains log-probabilities.  Apply uniform
            # label smoothing without changing the PAD masking or the EOS
            # target semantics.  Keeping the zero-smoothing branch identical
            # to the legacy NLL path preserves the formal baseline exactly.
            target_flat = target.reshape(-1)
            log_probs = input.reshape(-1, input.shape[-1])
            nll = -log_probs.gather(1, target_flat.unsqueeze(1)).squeeze(1)
            smooth = -log_probs.mean(dim=1)
            token_loss = ((1.0 - self.caption_label_smoothing) * nll +
                          self.caption_label_smoothing * smooth).reshape(target.shape)
        else:
            token_loss = F.nll_loss(
                input.reshape(-1, input.shape[-1]),
                target.reshape(-1),
                ignore_index=self.pad_idx,
                reduction='none'
            ).reshape(target.shape)
        if self.caption_eos_loss_weight != 1.0:
            eos_weight = torch.ones_like(token_loss)
            eos_weight = eos_weight.masked_fill(
                target.eq(self.eos_idx), self.caption_eos_loss_weight)
            token_loss = token_loss * eos_weight
        eos_margin_weight = float(getattr(self, 'caption_eos_margin_weight', 0.0))
        eos_boundary_weight = float(getattr(self, 'caption_eos_boundary_weight', 0.0))
        eos_binary_weight = float(getattr(self, 'caption_eos_binary_weight', 0.0))
        eos_binary_loss = None
        if eos_binary_weight > 0.0:
            # ``input`` is log-softmax output.  The difference between the
            # EOS log-probability and logsumexp of all non-EOS probabilities
            # is exactly the EOS-vs-rest logit difference.
            eos_logprob = input[..., self.eos_idx]
            eos_only = F.one_hot(
                torch.tensor(self.eos_idx, device=input.device),
                num_classes=input.shape[-1]
            ).bool().view(1, 1, -1)
            non_eos_logprob = input.masked_fill(eos_only, float('-inf'))
            non_eos_logsumprob = torch.logsumexp(non_eos_logprob, dim=-1)
            eos_vs_rest = eos_logprob - non_eos_logsumprob
            eos_target = target.eq(self.eos_idx).float()
            eos_binary = F.binary_cross_entropy_with_logits(
                eos_vs_rest, eos_target, reduction='none')
            if self.caption_eos_binary_balanced:
                eos_mask = valid_mask & target.eq(self.eos_idx)
                non_eos_mask = valid_mask & ~eos_mask
                positive = (
                    eos_binary * eos_mask.float()
                ).sum(1) / (eos_mask.sum(1).float() + 1e-6)
                negative = (
                    eos_binary * non_eos_mask.float()
                ).sum(1) / (non_eos_mask.sum(1).float() + 1e-6)
                eos_binary_loss = 0.5 * (positive + negative)
            else:
                eos_binary_loss = (
                    eos_binary * valid_mask.float()
                ).sum(1) / (valid_mask.sum(1).float() + 1e-6)
        if eos_margin_weight > 0.0 or eos_boundary_weight > 0.0:
            # ``input`` contains log-probabilities.  At EOS targets, compare
            # EOS against the strongest competing token.  Applying the mask
            # before reduction keeps PAD and non-EOS positions unchanged.
            eos_logprob = input[..., self.eos_idx]
            competitor_logprob = input.masked_fill(
                F.one_hot(
                    torch.tensor(self.eos_idx, device=input.device),
                    num_classes=input.shape[-1]
                ).bool().view(1, 1, -1),
                float('-inf')
            ).max(dim=-1).values
            eos_margin_loss = F.relu(
                self.caption_eos_margin + competitor_logprob - eos_logprob
            )
            eos_mask = target.eq(self.eos_idx) & valid_mask
            if eos_margin_weight > 0.0:
                token_loss = token_loss + (
                    eos_margin_weight *
                    eos_margin_loss * eos_mask.float()
                )
            if eos_boundary_weight > 0.0:
                # Balance the single positive EOS position against the many
                # non-EOS positions independently for each caption.  This
                # preserves the original CE objective while explicitly
                # teaching the decoder where EOS is and is not allowed.
                non_eos_mask = valid_mask & ~eos_mask
                positive_boundary = (
                    eos_margin_loss * eos_mask.float()
                ).sum(1) / (eos_mask.sum(1).float() + 1e-6)
                negative_boundary = F.relu(
                    self.caption_eos_margin + eos_logprob - competitor_logprob
                )
                negative_boundary = (
                    negative_boundary * non_eos_mask.float()
                ).sum(1) / (non_eos_mask.sum(1).float() + 1e-6)
                boundary_loss = 0.5 * (positive_boundary + negative_boundary)
            else:
                boundary_loss = None
        else:
            boundary_loss = None
        loss = (token_loss * valid_mask.float()).sum(1) / (valid_mask.sum(1).float() + 1e-6)
        if boundary_loss is not None:
            loss = loss + eos_boundary_weight * boundary_loss
        if eos_binary_loss is not None:
            loss = loss + eos_binary_weight * eos_binary_loss
        return loss


    def forward(self,hs, reference, others, cap_tensor):

        seq = cap_tensor
        vid_num, query_num, _ = hs.shape
        assert vid_num == 1

        reference_points = reference
        input_flatten = others['memory']
        input_spatial_shapes = others['spatial_shapes']
        input_level_start_index = others['level_start_index']
        input_padding_mask = others['mask_flatten']
        if reference_points.shape[-1] == 2:
            reference_points = reference_points[:, :, None] \
                                     * torch.stack([others['valid_ratios']]*2, -1)[:, None]
        elif reference_points.shape[-1] == 1:
            reference_points = reference_points[:, :, None] * others['valid_ratios'][:, None, :, None]

        query = hs
        batch_size = query.shape[1]
        state = self.init_hidden(batch_size)
        outputs = []
        seq = seq.long()

        n_levels = self.core.n_levels
        if n_levels < self.core.opt.num_feature_levels:
            input_spatial_shapes = input_spatial_shapes[:n_levels]
            input_level_start_index = input_level_start_index[:n_levels]
            total_input_len = torch.prod(input_spatial_shapes, dim=1).sum()
            input_flatten = input_flatten[:, :total_input_len]
            input_padding_mask = input_padding_mask[:, :total_input_len]
            reference_points = reference_points[:, :, :n_levels]
            pass

        for i in range(seq.size(1) - 1):
            if self.training and i >= 1 and self.ss_prob > 0.0: # otherwiste no need to sample
                sample_prob = hs.new_zeros(batch_size).uniform_(0, 1)
                sample_mask = sample_prob < self.ss_prob
                if sample_mask.sum() == 0:
                    it = seq[:, i].clone()
                else:
                    sample_ind = sample_mask.nonzero().view(-1)
                    it = seq[:, i].data.clone()
                    prev_logprobs = outputs[-1].detach()
                    if self.scheduled_sampling_mode == 'greedy':
                        # Greedy feedback removes the extra sampling noise
                        # while preserving the same scheduled-sampling
                        # probability and teacher-forcing schedule.
                        sampled_tokens = prev_logprobs.argmax(dim=1)
                    else:
                        # Preserve the original stochastic behavior as the
                        # default for backward-compatible experiments.
                        prob_prev = torch.exp(prev_logprobs)
                        sampled_tokens = torch.multinomial(prob_prev, 1).view(-1)
                    it.index_copy_(
                        0,
                        sample_ind,
                        sampled_tokens.index_select(0, sample_ind)
                    )
                    it = Variable(it, requires_grad=False)
            else:
                it = seq[:, i].clone()
                # break if all the sequences end
            if i >= 1 and not torch.ne(seq[:, i].data, self.pad_idx).any():
                break

            output, state = self.get_logprobs_state(it, state, query, reference_points, input_flatten, input_spatial_shapes, input_level_start_index, input_padding_mask, others)
            outputs.append(output)

        return torch.cat([_.unsqueeze(1) for _ in outputs], 1)


    def get_logprobs_state(self, it, state, query, reference_points, input_flatten, input_spatial_shapes, input_level_start_index, mask, others=None):
        xt = self.embed(it)
        output, state = self.core(xt, state, query, reference_points, input_flatten, input_spatial_shapes, input_level_start_index, mask, others)
        logprobs = F.log_softmax(self.logit(self.dropout(output)), dim=1)
        return logprobs, state

    def _apply_decode_constraints(self, logprobs, history, no_repeat_ngram_size=0,
                                  eos_bias=0.0):
        """Apply inference-only constraints without changing the training loss.

        ``history`` contains only tokens already emitted for each row.  The
        default values leave the original greedy decoder unchanged.  This is
        intentionally a small decoding hook rather than a change to the
        ECSR-Net architecture or its caption-training objective.
        """
        constrained = logprobs
        if eos_bias:
            constrained = constrained.clone()
            constrained[:, self.eos_idx] += float(eos_bias)

        ngram_size = int(no_repeat_ngram_size)
        if ngram_size <= 0 or history is None or history.numel() == 0:
            return constrained

        if constrained is logprobs:
            constrained = constrained.clone()
        vocab_size = constrained.shape[1]
        for row_index in range(history.shape[0]):
            tokens = [int(token) for token in history[row_index].tolist()]
            banned = set()
            if ngram_size == 1:
                banned.update(tokens)
            elif len(tokens) >= ngram_size - 1:
                prefix = tokens[-(ngram_size - 1):]
                for start in range(len(tokens) - ngram_size + 1):
                    if tokens[start:start + ngram_size - 1] == prefix:
                        banned.add(tokens[start + ngram_size - 1])
            banned = [token for token in banned if 0 <= token < vocab_size]
            if banned:
                constrained[row_index, banned] = float('-inf')
        return constrained

    def sample(self,hs, reference, others, opt={}):

        vid_num, query_num, _ = hs.shape
        assert vid_num == 1
        batch_size = vid_num * query_num
        sample_max = opt.get('sample_max', 1)
        beam_size = opt.get('beam_size', 1)
        temperature = opt.get('temperature', 1.0)
        decoder_opt = getattr(self, 'opt', None)
        no_repeat_ngram_size = int(opt.get(
            'no_repeat_ngram_size',
            getattr(decoder_opt, 'no_repeat_ngram_size', 0)))
        decode_eos_bias = float(opt.get(
            'decode_eos_bias', getattr(decoder_opt, 'decode_eos_bias', 0.0)))

        reference_points = reference
        input_flatten = others['memory']
        input_spatial_shapes = others['spatial_shapes']
        input_level_start_index = others['level_start_index']
        input_padding_mask = others['mask_flatten']
        if reference_points.shape[-1] == 2:
            reference_points = reference_points[:, :, None] \
                                     * torch.stack([others['valid_ratios']]*2, -1)[:, None]
        elif reference_points.shape[-1] == 1:
            reference_points = reference_points[:, :, None] * others['valid_ratios'][:, None,:, None]
        query = hs

        n_levels = self.core.n_levels
        if n_levels < self.core.opt.num_feature_levels:
            input_spatial_shapes = input_spatial_shapes[:n_levels]
            input_level_start_index = input_level_start_index[:n_levels]
            total_input_len = torch.prod(input_spatial_shapes, dim=1).sum()
            input_flatten = input_flatten[:, :total_input_len]
            input_padding_mask = input_padding_mask[:, :total_input_len]
            reference_points = reference_points[:, :, :n_levels]
            pass

        state = self.init_hidden(batch_size)

        seq = []
        seqLogprobs = []

        for t in range(self.max_caption_len + 1):
            if t == 0: # input <bos>
                it = hs.data.new_full((batch_size,), self.bos_idx).long()
            elif sample_max:
                history = torch.stack(seq, dim=1) if seq else None
                decode_logprobs = self._apply_decode_constraints(
                    logprobs, history, no_repeat_ngram_size, decode_eos_bias)
                sampleLogprobs, it = torch.max(decode_logprobs.data, 1)
                it = it.view(-1).long()
            else:
                history = torch.stack(seq, dim=1) if seq else None
                decode_logprobs = self._apply_decode_constraints(
                    logprobs, history, no_repeat_ngram_size, decode_eos_bias)
                if temperature == 1.0:
                    prob_prev = torch.exp(decode_logprobs.data) # fetch prev distribution: shape Nx(M+1)
                else:
                    # scale logprobs by temperature
                    prob_prev = torch.exp(torch.div(decode_logprobs.data, temperature))
                it = torch.multinomial(prob_prev, 1)
                sampleLogprobs = decode_logprobs.gather(1, it) # gather the constrained logprobs
                it = it.view(-1).long() # and flatten indices for downstream processing

            logprobs, state = self.get_logprobs_state(it, state, query, reference_points, input_flatten, input_spatial_shapes, input_level_start_index, input_padding_mask, others)

            if t >= 1:
                # Keep the emitted EOS in the sequence, then feed PAD to
                # rows that have already terminated.  The old implementation
                # multiplied finished rows by zero before appending, which
                # erased the EOS signal and made diagnostics indistinguishable
                # from the legacy PAD/BOS/EOS=0 protocol.
                stop_now = (it == self.eos_idx) | (it == self.pad_idx)
                if t == 1:
                    was_unfinished = torch.ones_like(stop_now, dtype=torch.bool)
                    unfinished = ~stop_now
                else:
                    was_unfinished = unfinished.clone()
                    unfinished = unfinished & ~stop_now

                emitted = it.clone()
                emitted[~was_unfinished] = self.pad_idx
                seq.append(emitted) # seq[t] is the emitted token
                seqLogprobs.append(sampleLogprobs.view(-1))
                if unfinished.sum() == 0:
                    break
                it = emitted

        if seq==[] or len(seq)==0:
            return [],[]
        return torch.cat([_.unsqueeze(1) for _ in seq], 1), torch.cat([_.unsqueeze(1) for _ in seqLogprobs], 1)


class ShowAttendTellCore(nn.Module):

    def __init__(self, opt):
        super(ShowAttendTellCore, self).__init__()
        self.input_encoding_size = opt.input_encoding_size

        self.rnn_size = opt.rnn_size
        self.num_layers = opt.num_layers
        self.drop_prob_lm = opt.drop_prob
        #self.fc_feat_size = opt.fc_feat_size
        self.att_feat_size = int(opt.clip_context_dim / opt.cap_nheads)
        self.att_hid_size = opt.att_hid_size

        self.opt = opt
        self.wordRNN_input_feats_type = opt.wordRNN_input_feats_type

        # Continuous P-A/P-B/P-C conditioning is inserted after the existing
        # event cross-attention and is projected back to the unchanged event
        # context dimension before the original LSTM input concatenation.
        self.prompt_conditioner = PromptConditioner(opt)
        
        # 事件 cross-attention 模块
        self.enable_event_attn = getattr(opt, 'enable_event_modeling', True)
        
        # input_dim = clip_context + event_ctx + query
        # 无论是否启用事件建模，都保持相同维度（使用零向量填充）
        # 这样baseline和完整模型的LSTM参数量完全相同，只是输入不同
        self.input_dim = opt.hidden_dim * 3  # clip_context + event_ctx + query (always 3x)

        self.rnn = nn.LSTM(self.input_encoding_size + self.input_dim ,
                                                      self.rnn_size, self.num_layers, bias=False, dropout=self.drop_prob_lm)
        self.att_drop = nn.Dropout(0.5)
        if self.enable_event_attn:
            self.event_attn_dim = opt.hidden_dim
            # PyTorch 1.7 (the ECSR environment) does not expose
            # ``batch_first`` or ``average_attn_weights``.  Keep the same
            # semantics through explicit sequence/batch transposes so the
            # event branch also works on newer PyTorch versions.
            try:
                self.event_attn = nn.MultiheadAttention(
                    embed_dim=self.event_attn_dim,
                    num_heads=getattr(opt, 'event_attn_heads', 8),
                    dropout=0.1,
                    batch_first=True
                )
                self.event_attn_batch_first = True
            except TypeError:
                self.event_attn = nn.MultiheadAttention(
                    embed_dim=self.event_attn_dim,
                    num_heads=getattr(opt, 'event_attn_heads', 8),
                    dropout=0.1
                )
                self.event_attn_batch_first = False
            self.event_attn_norm = nn.LayerNorm(self.event_attn_dim)

        d_model = opt.hidden_dim
        self.n_levels = opt.cap_num_feature_levels
        self.n_heads = opt.cap_nheads
        self.n_points = opt.cap_dec_n_points

        self.deformable_att = MSDeformAttnCap(d_model, self.n_levels, self.n_heads, self.n_points)

        if self.att_hid_size > 0:
            self.ctx2att = nn.Linear(self.att_feat_size, self.att_hid_size)
            self.h2att = nn.Linear(self.rnn_size, self.att_hid_size)
            self.alpha_net = nn.Linear(self.att_hid_size, 1)

    def get_input_feats(self, event, att_clip):
        input_feats = []
        if 'E' in self.wordRNN_input_feats_type:
            input_feats.append(event)
        if 'C' in self.wordRNN_input_feats_type:
            input_feats.append(att_clip)
        input_feats = torch.cat(input_feats,1)
        return input_feats

    def forward(self,xt, state, query, reference_points, input_flatten, input_spatial_shapes, input_level_start_index, input_padding_mask, others=None):

        joint_query = torch.cat((state[0][-1].unsqueeze(0), query), 2)
        # (N_, N_q, C)

        N_, Lq_, L_, _ = reference_points.shape

        # (N_ * M_, D_, Lq_, L_* P_)
        clip = self.deformable_att(joint_query, reference_points, input_flatten, input_spatial_shapes,
                                       input_level_start_index, input_padding_mask)
        clip = clip.reshape(N_, self.n_heads, -1, Lq_, self.n_levels * self.n_points).permute(0, 3, 1, 4, 2)
        clip = clip.reshape(N_ * Lq_, self.n_heads, self.n_levels * self.n_points, self.att_feat_size)
        att_size = self.n_levels * self.n_points

        att = self.ctx2att(clip)                             # (batch * att_size) * att_hid_size
        att = att.view(-1, self.n_heads, att_size, self.att_hid_size)     # batch * att_size * att_hid_size
        att_h = self.h2att(state[0][-1])                    # batch * att_hid_size
        att_h = att_h.unsqueeze(1).unsqueeze(1).expand_as(att)           # batch * att_size * att_hid_size
        dot = att + att_h                                   # batch * att_size * att_hid_size
        dot = torch.tanh(dot)  # batch * att_size * att_hid_size
        dot = dot.view(-1, self.att_hid_size)               # (batch * att_size) * att_hid_size
        dot = self.alpha_net(dot)                           # (batch * att_size) * 1
        dot = dot.view(-1, att_size)                        # batch * att_size

        weight = F.softmax(dot, dim=1)
        att_feats_ = clip.reshape(-1, att_size, self.att_feat_size) # batch * att_size * att_feat_size
        att_res = torch.bmm(weight.unsqueeze(1), att_feats_).squeeze(1) # batch * att_feat_size
        att_res = att_res.reshape(N_ * Lq_, self.n_heads, self.att_feat_size).flatten(1)
        clip_context = att_res.unsqueeze(0)  # [1, N_*Lq_, hidden_dim]
        
        # =========================
        # 事件 cross-attention
        # =========================
        event_ctx = None
        event_step_attn_weights = None
        if self.enable_event_attn and others is not None and others.get('event_tokens') is not None:
            event_tokens = others['event_tokens']  # [B, E, d]
            event_mask = others.get('event_mask')  # [B, E]
            
            # h_t: [N_*Lq_, hidden_dim] -> [1, N_*Lq_, hidden_dim]
            h_t = state[0][-1].unsqueeze(0)  # [1, N_*Lq_, hidden_dim]
            
            # 准备 event mask (需要反转，因为 MultiheadAttention 使用 True 表示需要 mask)
            if event_mask is not None:
                event_attn_mask = ~event_mask  # [B, E], True 表示需要 mask
            else:
                event_attn_mask = None
            
            # Cross-attention: h_t attends to event_tokens.  Old PyTorch
            # expects [sequence, batch, channel], whereas newer versions can
            # consume [batch, sequence, channel] directly.
            if self.event_attn_batch_first:
                attn_query = h_t
                attn_key = event_tokens
                attn_value = event_tokens
            else:
                attn_query = h_t.transpose(0, 1)
                attn_key = event_tokens.transpose(0, 1)
                attn_value = attn_key

            try:
                event_ctx, event_step_attn_weights = self.event_attn(
                    attn_query, attn_key, attn_value,
                    key_padding_mask=event_attn_mask,
                    need_weights=True,
                    average_attn_weights=False
                )
            except TypeError:
                event_ctx, event_step_attn_weights = self.event_attn(
                    attn_query, attn_key, attn_value,
                    key_padding_mask=event_attn_mask,
                    need_weights=True
                )
            if not self.event_attn_batch_first:
                event_ctx = event_ctx.transpose(0, 1)
            event_ctx = self.event_attn_norm(event_ctx)  # [1, N_*Lq_, hidden_dim]
            
            # 保存 attention weights 到 others 中（用于后续 loss 计算）
            if event_step_attn_weights is not None:
                if not self.event_attn_batch_first and event_step_attn_weights.dim() == 3:
                    # PyTorch 1.7 returns [N_*Lq_, 1, E] after averaging heads.
                    event_step_attn_weights = event_step_attn_weights.transpose(0, 1)
                # event_step_attn_weights: [1, n_heads, N_*Lq_, E] or [1, N_*Lq_, E]
                if event_step_attn_weights.dim() == 4:
                    event_step_attn_weights = event_step_attn_weights.mean(dim=1)  # [1, N_*Lq_, E]
                # 确保 others['event_step_attn'] 存在
                if 'event_step_attn' not in others:
                    others['event_step_attn'] = []
                others['event_step_attn'].append(event_step_attn_weights.squeeze(0))  # [N_*Lq_, E]
        
        # 无论是否启用事件建模，都拼接三个特征，保持维度一致
        # Baseline: event_ctx是零向量，相当于只使用clip_context和query
        # 完整模型: event_ctx是真实的事件上下文
        if event_ctx is None:
            event_ctx = torch.zeros_like(clip_context)  # 零向量填充

        phase_logits = None
        if others is not None:
            phase_logits = others.get('phase_logits_for_caption')
        event_ctx = self.prompt_conditioner(event_ctx, phase_logits)

        input_feats = torch.cat((clip_context, event_ctx, query), 2)
        # print(xt.shape, input_feats.shape, query.shape, reference_points.shape)
        output, state = self.rnn(torch.cat([xt.unsqueeze(0), input_feats], 2), state)

        return output.squeeze(0), state


class LSTMDSACaptioner(Captioner):
    def __init__(self, opt):
        super(LSTMDSACaptioner, self).__init__(opt)
        self.core = ShowAttendTellCore(opt)

    def update_phase_prototypes(self, matched_features, phase_labels):
        self.core.prompt_conditioner.update_phase_prototypes(
            matched_features, phase_labels
        )

    def prompt_status(self):
        conditioner = self.core.prompt_conditioner
        return {
            'prompt_type': conditioner.prompt_type,
            'prompt_parameter_count': conditioner.trainable_parameter_count,
            'uses_phase_prototypes': conditioner.uses_phase_prototypes,
            'prototype_status': conditioner.prototype_status(),
        }
