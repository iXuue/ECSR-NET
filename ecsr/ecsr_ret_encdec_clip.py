
# ------------------------------------------------------------------------
# Modified from Deformable DETR(https://github.com/fundamentalvision/Deformable-DETR)
# Copyright (c) 2020 SenseTime. All Rights Reserved.
# ------------------------------------------------------------------------
# Modified from DETR (https://github.com/facebookresearch/detr)
# Copyright (c) Facebook, Inc. and its affiliates. All Rights Reserved
# ------------------------------------------------------------------------
from misc.detr_utils.misc import NestedTensor
from torch.nn.functional import cosine_similarity
import torch
import torch.nn.functional as F
from torch import nn
import math
import time
import numpy
import numpy as np
# clip模块只在检索启用时使用，在build函数中动态导入
# import clip
from misc.detr_utils import box_ops
from misc.detr_utils.misc import (inverse_sigmoid)

from .matcher import build_matcher_cl

from .deformable_transformer import build_deforamble_transformer
from ecsr.CaptioningHead import build_captioner
import copy
from .criterion import SetCriterion_cl, ContrastiveCriterion
from .phase_supervision import phase_classification_loss, phase_direction_ranking_loss
from misc.utils import decide_two_stage
from .base_encoder import build_base_encoder
from .position_encoding import RetPositionEmbeddingSine
from itertools import chain
from .video_events import VideoEventExtractor
from .causal_graph import CausalGraphPredictor, build_fully_connected_adjacency


def _get_clones(module, N):
    return nn.ModuleList([copy.deepcopy(module) for i in range(N)])


class ECSR(nn.Module):
    """This is the ECSR module that performs dense video captioning."""

    def __init__(self, base_encoder,clip, transformer, captioner, num_classes, num_queries, num_feature_levels,
                 aux_loss=True, with_box_refine=False, opt=None, translator=None):

        super().__init__()
        self.opt = opt
        self.base_encoder = base_encoder
        self.transformer = transformer
        self.caption_head = captioner
        self.clip_model = clip
        self.enable_contrastive = opt.enable_contrastive
        ### CL loss
        if opt.enable_e2t_cl:
            self.background_embed = nn.Parameter(torch.randn(1, opt.contrastive_hidden_size), requires_grad=True)
        else:
            self.background_embed = None
        
        num_pred_text = 0
        

        ###
        # 如果clip_model为None，则禁用检索
        self.retrieval = opt.able_ret and (clip is not None)
        self.proj_use = opt.proj_use
        self.nvec_proj_use = opt.nvec_proj_use
        self.sim_attention = opt.sim_attention
        # 延迟创建ret_mask，避免在模型初始化时就占用显存
        self.ret_mask = None
        
        self.featdim=opt.feature_dim
        
        self.pos_embed = RetPositionEmbeddingSine(512, normalize=True) #512 is for DETR size
        if self.retrieval: 
            text_num_head = 8
            text_num_layers = 3
            self.text_positional_encoding = PositionalEncoding(768)
            self.text_transformer_layers = nn.ModuleList([
                nn.TransformerEncoderLayer(d_model=768, nhead=text_num_head)
                for _ in range(text_num_layers)
            ])
            self.cls_token = nn.Parameter(torch.randn(1,1, 768))  # 'CLS' token for sentence embedding
            
            
            if opt.down_proj == "deep":
                n_input_proj=2
                txt_dim=768 #t5-large
                hidden_dim=512 #(For detr encoder size)
                input_dropout=0.5
                self.n_input_proj = n_input_proj 
                self.query_embed = nn.Embedding(num_queries, hidden_dim)
                relu_args = [True] * 3
                relu_args[n_input_proj-1] = False
                self.down_proj = nn.Sequential(*[
                    LinearLayer(txt_dim, hidden_dim, layer_norm=True, dropout=input_dropout, relu=relu_args[0]),
                    LinearLayer(hidden_dim, hidden_dim, layer_norm=True, dropout=input_dropout, relu=relu_args[1]),
                    LinearLayer(hidden_dim, hidden_dim, layer_norm=True, dropout=input_dropout, relu=relu_args[2])
                ][:n_input_proj])
            elif opt.down_proj == "simple":   
                self.down_proj = nn.Linear(768, self.featdim)
            
            if opt.ret_token_encoder == "on":
                text_num_head = 8
                text_num_layers = 3
                self.token_positional_encoding = PositionalEncoding(768)
                self.token_transformer_layers = nn.ModuleList([
                    nn.TransformerEncoderLayer(d_model=768, nhead=text_num_head)
                    for _ in range(text_num_layers)
                ])
            if not self.opt.combined_encoder and not self.opt.text_crossAttn:
                self.text_feat_proj = nn.Linear(1024, 512)
        
        ###
        
        
        hidden_dim = transformer.d_model
        self.query_embed = nn.Embedding(num_queries, hidden_dim * 2)
        self.class_head = nn.Linear(hidden_dim, num_classes)
        self.count_head = nn.Linear(hidden_dim, opt.max_eseq_length + 1)
        self.bbox_head = MLP(hidden_dim, hidden_dim, 2, 3)
        self.enable_phase_supervision = getattr(opt, 'enable_phase_supervision', False)
        self.num_phase_classes = int(getattr(opt, 'num_phase_classes', 5))
        if self.enable_phase_supervision:
            # Both Base and ECSR use the same phase head on the matched
            # decoder/event representation.  The ECSR graph branch affects
            # that representation through the existing model path, while
            # phase labels never enter the inference input.
            self.phase_head = nn.Sequential(
                nn.LayerNorm(hidden_dim),
                nn.Linear(hidden_dim, self.num_phase_classes),
            )
        else:
            self.phase_head = None

        self.prompt_type = str(getattr(opt, 'prompt_type', 'none')).lower()
        if self.prompt_type == 'pc' and self.phase_head is None:
            raise ValueError('P-C requires enable_phase_supervision=True')

        self.num_feature_levels = num_feature_levels
        self.aux_loss = aux_loss
        self.with_box_refine = with_box_refine
        self.share_caption_head = opt.share_caption_head

        # initialization
        prior_prob = 0.01
        bias_value = -math.log((1 - prior_prob) / prior_prob)
        self.class_head.bias.data = torch.ones(num_classes) * bias_value
        nn.init.constant_(self.bbox_head.layers[-1].weight.data, 0)
        nn.init.constant_(self.bbox_head.layers[-1].bias.data, 0)

        num_pred = transformer.decoder.num_layers
        if self.share_caption_head:
            print('all decoder layers share the same caption head')
            self.caption_head = nn.ModuleList([self.caption_head for _ in range(num_pred)])
            
            # self.caption_head = nn.ModuleList([self.caption_head for _ in range(num_pred)])
        else:
            print('do NOT share the caption head')
            self.caption_head = _get_clones(self.caption_head, num_pred)

        if with_box_refine:
            self.class_head = _get_clones(self.class_head, num_pred)
            self.count_head = _get_clones(self.count_head, num_pred)
            self.bbox_head = _get_clones(self.bbox_head, num_pred)
            nn.init.constant_(self.bbox_head[0].layers[-1].bias.data[1:], -2)
            # hack implementation for iterative bounding box refinement
            self.transformer.decoder.bbox_head = self.bbox_head
        else:
            nn.init.constant_(self.bbox_head.layers[-1].bias.data[1:], -2)
            self.class_head = nn.ModuleList([self.class_head for _ in range(num_pred)])
            self.count_head = nn.ModuleList([self.count_head for _ in range(num_pred)])
            self.bbox_head = nn.ModuleList([self.bbox_head for _ in range(num_pred)])
            self.transformer.decoder.bbox_head = None

        self.translator = translator

        self.disable_mid_caption_heads = opt.disable_mid_caption_heads
        if self.disable_mid_caption_heads:
            print('only calculate caption loss in the last decoding layer')

        # =========================
        # 事件抽取 + 因果图模块
        # =========================
        self.enable_event_modeling = getattr(opt, 'enable_event_modeling', True)
        self.event_graph_mode = getattr(opt, 'event_graph_mode', None)
        if self.event_graph_mode is None:
            self.event_graph_mode = 'none' if getattr(opt, 'disable_causal_prediction', False) else 'learned'
        if self.enable_event_modeling:
            num_events = getattr(opt, 'num_events', 6)
            self.event_extractor = VideoEventExtractor(
                d_model=hidden_dim,
                num_events=num_events,
                n_heads=getattr(opt, 'event_n_heads', 8),
                dropout=getattr(opt, 'event_dropout', 0.1)
            )
            self.causal_graph = CausalGraphPredictor(
                d_model=hidden_dim,
                hidden_dim=getattr(opt, 'causal_hidden_dim', 256),
                num_message_passing_layers=getattr(opt, 'causal_message_passing_layers', 1),
                graph_type=getattr(opt, 'causal_graph_type', 'learned')
            )
            # Set ablation flags
            if getattr(opt, 'disable_causal_message_passing', False):
                self.causal_graph.disable_message_passing = True
            self.disable_causal_prediction = self.event_graph_mode == 'none'
            # 投影层：将事件 tokens 投影到 decoder 维度
            self.event_proj = nn.Linear(hidden_dim, hidden_dim)
            # 如果 feature_dim != hidden_dim，需要投影 frame features
            if opt.feature_dim != hidden_dim:
                self.frame_feat_proj = nn.Linear(opt.feature_dim, hidden_dim)
            else:
                self.frame_feat_proj = None
        else:
            self.event_extractor = None
            self.causal_graph = None
            self.event_proj = None
            self.frame_feat_proj = None

    def get_filter_rule_for_encoder(self):
        filter_rule = lambda x: 'input_proj' in x \
                                or 'transformer.encoder' in x \
                                or 'transformer.level_embed' in x \
                                or 'base_encoder' in x
        return filter_rule

    def encoder_decoder_parameters(self):
        filter_rule = self.get_filter_rule_for_encoder()
        enc_paras = []
        dec_paras = []
        for name, para in self.named_parameters():
            if filter_rule(name):
                print('enc: {}'.format(name))
                enc_paras.append(para)
            else:
                print('dec: {}'.format(name))
                dec_paras.append(para)
        return enc_paras, dec_paras

    def softattention_select(self,pair_bank, feature,eval_mode,dt,text_embed,gt_bank=None):
        soft_k = self.opt.soft_k ## in here, soft_k means memory pool size
        
        # Calculate similarity scores
        if self.opt.ideal_test:
            gt_cap_idxs=numpy.where(dt['video_key'] == gt_bank['video_id'])[0].tolist()
            first_flag=True
            for caption_idx in gt_cap_idxs:
                gt_embed=torch.unsqueeze(gt_bank['vid_sent_embeds'][caption_idx],dim=0)
                sim_score = cosine_similarity(gt_embed,pair_bank['vid_sent_embeds'])
                if first_flag:
                    similarity_score=sim_score
                else:
                    similarity_score+=sim_score
                first_flag=False
        elif self.opt.sim_match=="window_cos":
            if self.opt.retrieval_ablation == "ideal":
                top_k=1600//text_embed.shape[0]
                total_indices=[]
                memory_features = pair_bank['vid_sent_embeds'].squeeze(1)
                for i in range(text_embed.shape[0]):
                    target_feature = text_embed[i:i+1]
                    similarity_score = cosine_similarity(target_feature,memory_features)
                    topk_indices = torch.topk(similarity_score, top_k, dim=0).indices
                    total_indices+=topk_indices.cpu()
                
                total_indices_set = set(total_indices)
                total_indices = list(total_indices_set)
                total_window_embeds=memory_features[total_indices]
                total_window_sents=pair_bank['vid_sentences'][total_indices]
            
                return None,total_window_embeds,total_window_sents
            
            window_size = self.opt.window_size
            frame_length = feature.shape[1]
            segment_length = frame_length // window_size  # 각 구간의 길이는 frame_length의 절반
            memory_features = pair_bank['vid_sent_embeds'].squeeze(1)
            topk_window_embeds=[]
            topk_window_sents=[]
            total_indices=[]
            segments = []
            if self.opt.ret_encoder=='avg':
                for i in range(window_size):
                    start = i * segment_length
                    end = start + segment_length
                    segment = [start, end]
                    
                    target_feature = torch.mean(feature[:,start:end],dim=1)
                    # target_feature = torch.zeros_like(target_feature)
                    similarity_score = cosine_similarity(target_feature,memory_features)
                    if not eval_mode:
                        max_sim_index = torch.argmax(similarity_score)
                        similarity_score[max_sim_index] = -1
                    topk_indices = torch.topk(similarity_score.detach().cpu(), soft_k, dim=0).indices
                    topk_embeds = torch.mean(memory_features[topk_indices],dim=0).unsqueeze(0)
                    topk_window_embeds.append(topk_embeds)                    
                
                topk_window_embeds=torch.cat(topk_window_embeds,dim=0).unsqueeze(0).float() #b,window,h_dim
                total_window_sents='no'
                return None,topk_window_embeds,total_window_sents
        
            elif self.opt.ret_encoder=='miniTE':
                for i in range(window_size):
                    start = i * segment_length
                    end = start + segment_length
                    segment = [start, end]
                    
                    target_feature = torch.mean(feature[:,start:end],dim=1)
                    similarity_score = cosine_similarity(target_feature,memory_features)
                    if not eval_mode:
                        max_sim_index = torch.argmax(similarity_score)
                        similarity_score[max_sim_index] = -1
                    topk_indices = torch.topk(similarity_score.detach().cpu(), soft_k, dim=0).indices
                    topk_embeds = memory_features[topk_indices].unsqueeze(0)
                    
                    cls_token = self.cls_token  # Change to (batch,100, 1, output_size)
                    value_vector = torch.cat([cls_token,topk_embeds], dim=1) # b, sel_k + window_size, 768
                    value_vector = self.text_positional_encoding(value_vector)  # b, sel_k + window_size, 768
                    for layer in self.text_transformer_layers:
                            value_vector = layer(value_vector)  #batch*100 , 27+1 , 768
                    value_vector = value_vector[:,0] #batch, 100 , 768
                    topk_window_embeds.append(value_vector)
                topk_window_embeds=torch.cat(topk_window_embeds,dim=0).unsqueeze(0).float()    
                total_window_sents='no'
                return None,topk_window_embeds,total_window_sents
            else:
                for i in range(window_size):
                    start = i * segment_length
                    end = start + segment_length
                    segment = [start, end]
                    
                    target_feature = torch.mean(feature[:,start:end],dim=1)
                    # target_feature = torch.zeros_like(target_feature)
                    similarity_score = cosine_similarity(target_feature,memory_features)
                    if not eval_mode:
                        max_sim_index = torch.argmax(similarity_score)
                        similarity_score[max_sim_index] = -1
                    topk_indices = torch.topk(similarity_score.detach().cpu(), soft_k, dim=0).indices
                    total_indices+=topk_indices
                    
                total_indices_set = set(total_indices)
                total_indices = list(total_indices_set)
                total_window_embeds=memory_features[total_indices]
                total_window_sents=pair_bank['vid_sentences'][total_indices]
            
                return None,total_window_embeds,total_window_sents
            
        
        
        else:    
            target_feature = torch.mean(feature,dim=1)
            memory_features = torch.mean(pair_bank['vid_feature'],dim=1)
            similarity_score = cosine_similarity(target_feature,memory_features)
        

        # Exclude captions from the same video_id
        if not eval_mode:
            max_sim_index = torch.argmax(similarity_score)
            similarity_score[max_sim_index] = -1

        # Get the indices of the top-k captions with the highest similarity scores
        topk_indices = torch.topk(similarity_score.detach().cpu(), soft_k, dim=0).indices

        
        topk_embeds =pair_bank['vid_sent_embeds'][topk_indices]
        topk_feature = pair_bank['vid_feature'][topk_indices]
        topk_sents = pair_bank['vid_sentences'][topk_indices]
        return topk_feature,topk_embeds,topk_sents
    
    def window_ret(self,dt,memory_bank,eval_mode,sent_embedder,text_embed,gt_bank=None):
        #######
            if self.retrieval:
                topk_features,topk_embeds,topk_sents = self.softattention_select(memory_bank,dt['video_tensor'],eval_mode,dt,text_embed,gt_bank=gt_bank)
                
                if len(topk_embeds)==0:
                    return None,None,None,None
                
                window_size = self.opt.window_size
                if self.opt.retrieval_ablation == "ideal":
                    window_size = self.opt.window_size
                    
                value_vectors=topk_embeds
                
                if len(value_vectors.shape) != 3 :
                    value_vectors=torch.unsqueeze(value_vectors,dim=0)
                b=value_vectors.shape[0] #batch_size
                s=value_vectors.shape[1] #selected k
                t=1 
                h=value_vectors.shape[2] #hidden dimension 768
                value_vectors=value_vectors.view(b,s,h) # 1 window hid_dim
                
                if self.opt.ret_encoder=="avg":
                    value_vectors=topk_embeds
                elif self.opt.ret_encoder=="miniTE":
                    value_vectors=topk_embeds
                else:
                    cls_token = self.cls_token.expand(b,window_size, h)  # Change to (batch,100, 1, output_size)
                    # print(cls_token.flatten()[:50])
                    value_vectors = torch.cat([cls_token,value_vectors], dim=1) # b, sel_k + window_size, 768
                    value_vectors = self.text_positional_encoding(value_vectors)  # b, sel_k + window_size, 768
                    for layer in self.text_transformer_layers:
                            value_vectors = layer(value_vectors)  #batch*100 , 27+1 , 768
                    value_vectors = value_vectors[:,:window_size,:] #batch, 100 , 768
             
                if self.opt.retrieval_ablation == "ideal":
                    value_vectors=value_vectors.unsqueeze(0).float()
                
                ret = self.down_proj(value_vectors)  #encoder_hidden_size -> decoder_hidden_size
                
                if self.opt.retrieval_ablation == "no_ret":
                    ret=torch.zeros_like(ret)
                
                ret = ret.transpose(1,2)
                ret_mask=self.ret_mask.repeat(1,ret.shape[2])
                
                ret_nt = NestedTensor(ret, ret_mask)
                
                ret_pos=self.pos_embed(ret_nt) #1,512,10
                ret_src, ret_mask = ret_nt.decompose() # 1,512,10 / 1,10,512
                return ret_src,ret_mask,ret_pos,value_vectors
            else:
                # 当检索被禁用时，返回None
                return None, None, None, None
            #######
    
    def forward(self, dt, criterion,  contrastive_criterion,transformer_input_type, memory_bank, eval_mode=False,save_mode=False,sent_embedder=None,gt_bank=None):

        # N is batch , L is sequence length ( 100 fixed? for specific exam? ), C is hidden dim
        # Memory is encoded-feature vector ( b, 188, 512 ) --> Is the 188 same with infer time?
        vf = dt['video_tensor']  # (N, L, C) 
        mask = ~ dt['video_mask']  # (N, L)
        duration = dt['video_length'][:, 1]
        N, L, C = vf.shape
        # assert N == 1, "batch size must be 1."

        ret_loss=None
        ret_src, ret_mask, ret_pos, retrieved_embed = None, None, None, None
        text_embed = None
        
        # 只在检索启用时使用clip编码文本
        if self.retrieval and self.opt.sim_match=="window_cos" and self.clip_model is not None:
            try:
                import clip  # 动态导入clip模块
                gt_text=dt['cap_raw'][0]
                # for text in gt_text:
                gt_text_token=clip.tokenize(gt_text,truncate=True).to('cuda')
                text_embed=self.clip_model.encode_text(gt_text_token)
                ret_src,ret_mask,ret_pos,retrieved_embed = self.window_ret(dt,memory_bank,eval_mode,sent_embedder,text_embed,gt_bank=gt_bank)
            except (ImportError, AttributeError):
                # 如果CLIP模块不可用，禁用检索
                self.retrieval = False
                ret_src, ret_mask, ret_pos, retrieved_embed = None, None, None, None
                text_embed = None
        
        srcs, masks, pos = self.base_encoder(vf, mask, duration)
        
        # =========================
        # 事件抽取 + 因果图推理
        # =========================
        event_emb = None
        event_mask = None
        event_attn = None
        adj_logits = None
        event_updated = None
        event_order = None
        event_tokens = None
        event_step_attn = None  # 将在 decoder 中填充
        
        if self.enable_event_modeling:
            # 从原始 frame-level features 中提取事件
            # vf: [B, T, C], 需要投影到 hidden_dim
            if self.frame_feat_proj is not None:
                frame_feat = self.frame_feat_proj(vf)  # [B, T, hidden_dim]
            else:
                frame_feat = vf  # [B, T, hidden_dim]
            
            # 事件抽取
            event_emb, event_mask, event_attn = self.event_extractor(frame_feat)  # [B, E, d], [B, E], [B, E, T]
            
            # 因果图推理
            if self.event_graph_mode == 'none':
                # Event-only ablation: no adjacency construction or message passing.
                event_updated = event_emb
                adj_logits = None
                event_order = torch.arange(event_emb.shape[1], device=event_emb.device).unsqueeze(0).expand(event_emb.shape[0], -1)
            elif self.event_graph_mode == 'fully_connected':
                # Fixed graph: bypass the learned edge MLP and reuse the same propagation layers.
                adj_logits = build_fully_connected_adjacency(event_mask, dtype=event_emb.dtype)
                event_updated = self.causal_graph.propagate_causal_messages(
                    event_emb, adj_logits, event_mask, adjacency_is_probability=True
                )
                event_order = torch.arange(event_emb.shape[1], device=event_emb.device).unsqueeze(0).expand(event_emb.shape[0], -1)
            else:
                adj_logits, event_updated, event_order = self.causal_graph(event_emb, event_mask)  # [B, E, E], [B, E, d], [B, E]
            
            # 按因果顺序排序事件
            B, E, d = event_updated.shape
            order_expanded = event_order.unsqueeze(-1).expand(B, E, d)
            ordered_events = torch.gather(event_updated, dim=1, index=order_expanded)  # [B, E, d]
            
            # 投影到 decoder 维度
            event_tokens = self.event_proj(ordered_events)  # [B, E, d]
        
        if self.opt.combined_encoder:
            if ret_src is not None:
                srcs.append(ret_src)
                masks.append(ret_mask)
                pos.append(ret_pos)
            
            src_flatten, temporal_shapes, level_start_index, valid_ratios, lvl_pos_embed_flatten, mask_flatten = self.transformer.prepare_encoder_inputs(
                srcs, masks, pos)
            memory = self.transformer.forward_encoder(src_flatten, temporal_shapes, level_start_index, valid_ratios,
                                                    lvl_pos_embed_flatten, mask_flatten)
            
            
            if self.opt.text_crossAttn and ret_src is not None:
                text_feat=torch.transpose(ret_src,1,2)
        else:
            #visual encoder
            src_flatten, temporal_shapes, level_start_index, valid_ratios, lvl_pos_embed_flatten, mask_flatten = self.transformer.prepare_encoder_inputs(
                srcs, masks, pos)
            memory = self.transformer.forward_encoder(src_flatten, temporal_shapes, level_start_index, valid_ratios,
                                                    lvl_pos_embed_flatten, mask_flatten)
            
            # if self.opt.text_crossAttn:
            if ret_src is not None:
                text_srcs=[]
                text_masks=[]
                text_pos=[]
                text_feat_len = ret_src.shape[2]
                for i in range(self.opt.num_feature_levels):
                    text_srcs.append(ret_src)
                    text_masks.append(ret_mask)
                    text_pos.append(ret_pos)

                #text encoder
                txt_src_flatten, txt_temporal_shapes, txt_level_start_index, txt_valid_ratios, txt_lvl_pos_embed_flatten, txt_mask_flatten = self.transformer.prepare_encoder_inputs(
                    text_srcs,text_masks,text_pos)
                text_feat = self.transformer.forward_encoder(txt_src_flatten, txt_temporal_shapes, txt_level_start_index, txt_valid_ratios,
                                                        txt_lvl_pos_embed_flatten, txt_mask_flatten)
                text_feat = text_feat[:,:text_feat_len]
                
                if not self.opt.text_crossAttn:
                    result_feat=text_feat.repeat(1,memory.shape[1]//text_feat.shape[1],1)
                    if memory.shape[1]//text_feat.shape[1] != 0:
                        result_feat= torch.cat((result_feat,text_feat[:,:memory.shape[1]%text_feat.shape[1]]),dim=1)
                        result_feat = torch.cat((result_feat,memory),dim=2)                  
                        memory=self.text_feat_proj(result_feat)
        if not save_mode:
            two_stage, disable_iterative_refine, proposals, proposals_mask = decide_two_stage(transformer_input_type,
                                                                                                    dt, criterion)

            if two_stage:
                init_reference, tgt, reference_points, query_embed = self.transformer.prepare_decoder_input_proposal(
                    proposals)
            else:
                query_embed = self.query_embed.weight
                proposals_mask = torch.ones(N, query_embed.shape[0], device=query_embed.device).bool()
                init_reference, tgt, reference_points, query_embed = self.transformer.prepare_decoder_input_query(memory,
                                                                                                                query_embed)
            if self.opt.text_crossAttn and ret_src is not None:
                hs, inter_references = self.transformer.forward_decoder(tgt, reference_points, memory, temporal_shapes,
                                                                    level_start_index, valid_ratios, query_embed,
                                                                    mask_flatten, proposals_mask, disable_iterative_refine,text_feat)
            else:
                hs, inter_references = self.transformer.forward_decoder(tgt, reference_points, memory, temporal_shapes,
                                                                        level_start_index, valid_ratios, query_embed,
                                                                        mask_flatten, proposals_mask, disable_iterative_refine)
            # 只在检索启用时处理text_embed
            if text_embed is not None:
                text_embed=[[text_embed],[text_embed]]
            else:
                # 当检索被禁用时，创建一个空的占位符（如果启用contrastive loss，这里需要实际的特征）
                # 由于enable_contrastive通常是False，这里使用空列表即可
                text_embed = [[], []]
            
            if retrieved_embed is not None:
                retrieved_embed=retrieved_embed.unsqueeze(0).repeat(2,1,1,1)
            else:
                # 当检索被禁用时，设为None（不创建占位符）
                retrieved_embed = None
            
            # 🔧 修复消融实验：当事件建模禁用时，event_embed应该是None而不是零张量
            if self.enable_event_modeling and event_tokens is not None:
                # event_tokens: [B, E, d] -> 扩展为 [2, B, E, d] 以匹配格式
                event_embed_for_decoder = event_tokens.unsqueeze(0).repeat(2, 1, 1, 1)
            else:
                # 完全禁用事件输入通道，而不是传入零张量
                event_embed_for_decoder = None
            
            others = {'memory': memory,
                    'mask_flatten': mask_flatten,
                    'spatial_shapes': temporal_shapes,
                    'level_start_index': level_start_index,
                    'valid_ratios': valid_ratios,
                    'proposals_mask': proposals_mask,
                    'text_embed':text_embed,
                    'event_embed':event_embed_for_decoder,
                    # 事件相关信息
                    'event_tokens': event_tokens,
                    'event_mask': event_mask,
                    'event_attn': event_attn,
                    'event_step_attn': []}  # 将在 decoder 中填充
            if eval_mode or self.opt.caption_loss_coef == 0:
                out, loss = self.parallel_prediction_full(dt, criterion, contrastive_criterion, hs, query_embed,
                                                        init_reference, inter_references, others,
                                                        disable_iterative_refine, self.opt.eval_disable_captioning)
            else:
                if self.opt.set_cost_caption > 0:
                    out, loss = self.parallel_prediction_full_train(dt, criterion, contrastive_criterion, hs, query_embed,
                                                                init_reference, inter_references, others,
                                                                disable_iterative_refine)
                else:
                    out, loss = self.parallel_prediction_matched(dt, criterion, contrastive_criterion, hs, query_embed, init_reference, inter_references, others,
                                                            disable_iterative_refine)

            # 添加事件相关的 aux 信息到输出
            if self.enable_event_modeling:
                # 收集所有 decoder 步骤的 event_step_attn
                event_step_attn_collected = others.get('event_step_attn', [])
                if len(event_step_attn_collected) > 0:
                    # 堆叠所有步骤的 attention: [num_steps, N_*Lq_, E]
                    # matched-caption validation can legitimately use a different
                    # number of decoder queries at different steps.  This field is
                    # diagnostic-only; do not let its optional aggregation abort
                    # caption-loss validation or training.
                    collected_shapes = {tuple(item.shape) for item in event_step_attn_collected}
                    if len(collected_shapes) == 1:
                        event_step_attn = torch.stack(event_step_attn_collected, dim=0)
                    else:
                        event_step_attn = None
                else:
                    event_step_attn = None
                
                out['event_aux'] = {
                    'event_graph_mode': self.event_graph_mode,
                    'adj_logits': adj_logits,
                    'event_emb': event_emb,
                    'event_updated': event_updated,
                    'event_mask': event_mask,
                    'event_attn': event_attn,
                    'event_order': event_order,
                    'event_step_attn': event_step_attn,
                }

            return out, loss
        else:
            return memory
    def predict_event_num(self, counter, hs_lid):
        hs_lid_pool = torch.max(hs_lid, dim=1, keepdim=False)[0]  # [bs, feat_dim]
        outputs_class0 = counter(hs_lid_pool)
        return outputs_class0

    def predict_phase(self, hs_lid):
        """Predict WTS phase logits from proposal/event representations."""
        if self.phase_head is None:
            return None
        return self.phase_head(hs_lid)

    def attach_phase_supervision(self, out, loss, targets, matching_indices):
        """Attach training-only phase losses and detached diagnostics.

        ``matching_indices`` is produced by the existing Hungarian matcher.
        The branch is intentionally guarded by ``self.training`` so eval-time
        inference remains valid even if phase labels are removed from targets.
        """
        if self.phase_head is None or 'phase_logits' not in out:
            return

        phase_aux = {}
        if self.training:
            phase_loss, phase_metrics = phase_classification_loss(
                out['phase_logits'], targets, matching_indices,
                self.num_phase_classes,
            )
            loss['loss_phase'] = phase_loss
            phase_aux.update(phase_metrics)

            direction_coef = float(getattr(self.opt, 'phase_direction_loss_coef', 0.0))
            if direction_coef > 0.0:
                direction_loss, direction_metrics = phase_direction_ranking_loss(
                    out['phase_logits'], targets, matching_indices,
                    margin=float(getattr(self.opt, 'phase_direction_margin', 0.5)),
                )
                loss['loss_phase_direction'] = direction_loss
                phase_aux.update(direction_metrics)
        out['phase_aux'] = phase_aux

    def update_prompt_prototypes(self, hs_lid, targets, matching_indices):
        """Update P-C prototypes from matched training representations only."""
        if not self.training or self.prompt_type != 'pc':
            return
        caption_head = self.caption_head[-1]
        if not hasattr(caption_head, 'update_phase_prototypes'):
            raise AttributeError('P-C requires a caption head with phase prototypes')

        matched_features = []
        matched_labels = []
        for batch_id, (src_ids, tgt_ids) in enumerate(matching_indices):
            if src_ids.numel() == 0:
                continue
            phase_labels = targets[batch_id].get('phase_labels')
            if phase_labels is None:
                raise KeyError('P-C prototype update requires training phase_labels')
            matched_features.append(hs_lid[batch_id, src_ids])
            matched_labels.append(phase_labels[tgt_ids].long())
        if matched_features:
            caption_head.update_phase_prototypes(
                torch.cat(matched_features, dim=0).detach(),
                torch.cat(matched_labels, dim=0).detach(),
            )

    def prompt_status(self):
        """Return auditable prompt metadata without exposing GT inputs."""
        caption_head = self.caption_head[-1]
        if hasattr(caption_head, 'prompt_status'):
            return caption_head.prompt_status()
        return {
            'prompt_type': self.prompt_type,
            'prompt_parameter_count': 0,
            'uses_phase_prototypes': False,
            'prototype_status': {'enabled': False, 'counts': []},
        }

    def parallel_prediction_full_train(self, dt, criterion, contrastive_criterion, hs, init_reference, inter_references, others,
                                 disable_iterative_refine):
        outputs_classes = []
        outputs_classes0 = []
        outputs_coords = []
        outputs_cap_losses = []
        outputs_cap_probs = []
        outputs_cap_seqs = []
        cl_match_mats = []
        outputs_phase_logits = []
        

        num_pred = hs.shape[0]
        for l_id in range(hs.shape[0]):
            if l_id == 0:
                reference = init_reference
            else:
                reference = inter_references[l_id - 1]  # [decoder_layer, batch, query_num, ...]
            hs_lid = hs[l_id]
            outputs_class = self.class_head[l_id](hs_lid)  # [bs, num_query, N_class]
            output_count = self.predict_event_num(self.count_head[l_id], hs_lid)
            phase_logits = self.predict_phase(hs_lid)
            others['phase_logits_for_caption'] = phase_logits
            tmp = self.bbox_head[l_id](hs_lid)  # [bs, num_query, 4]

            # if self.opt.disable_mid_caption_heads and (l_id != hs.shape[0] - 1):
            if self.enable_contrastive:
                if len(others['text_embed']) < num_pred:
                    if len(others['text_embed']) > 0:
                        raw_text_emd, context_text_embed = others['text_embed']
                        text_embed_new = [raw_text_emd] * (num_pred-1) + [context_text_embed]
                        others['text_embed'] = text_embed_new
                    else:
                        # 如果text_embed为空，创建占位符
                        others['text_embed'] = [torch.zeros(1, 768, device=hs_lid.device)] * num_pred
                assert len(others['text_embed']) == num_pred, \
                    'visual features have {} levels, but text have {}'.format(num_pred, len(others['text_embed']))

                if len(others['text_embed'][l_id]) > 0:
                    text_embed = torch.cat(others['text_embed'][l_id], dim=0)
                else:
                    # 如果text_embed为空，创建占位符
                    text_embed = torch.zeros(1, 768, device=hs_lid.device)
                # 🔧 检查event_embed是否为None（当enable_event_modeling=False时）
                if others['event_embed'] is not None:
                    event_embed = others['event_embed'][l_id]
                    event_embed = event_embed.reshape(-1, event_embed.shape[-1])
                    # pdb.set_trace()
                    cl_match_mat = contrastive_criterion.forward_logits(text_embed, event_embed, self.background_embed).t()
                else:
                    cl_match_mat = torch.zeros(text_embed.shape[0], 1, device=text_embed.device)
                cl_match_mats.append(cl_match_mat)
            else:
                cl_match_mats.append(0)
 
            if l_id != hs.shape[0] - 1:
                cap_probs, seq = self.caption_prediction_eval(
                    self.caption_head[l_id], dt, hs_lid, reference, others, 'none')
            else:
                cap_probs, seq = self.caption_prediction_eval(
                    self.caption_head[l_id], dt, hs_lid, reference, others, self.opt.caption_decoder_type)

            if disable_iterative_refine:
                outputs_coord = reference
            else:
                reference = inverse_sigmoid(reference)
                if reference.shape[-1] == 2:
                    tmp += reference
                else:
                    assert reference.shape[-1] == 1
                    tmp[..., :2] += reference
                outputs_coord = tmp.sigmoid()  # [bs, num_query, 4]

            outputs_classes.append(outputs_class)
            outputs_classes0.append(output_count)
            outputs_coords.append(outputs_coord)
            if phase_logits is not None:
                outputs_phase_logits.append(phase_logits)
            outputs_cap_probs.append(cap_probs)
            outputs_cap_seqs.append(seq)
        outputs_class = torch.stack(outputs_classes)  # [decoder_layer, bs, num_query, N_class]
        output_count = torch.stack(outputs_classes0)
        outputs_coord = torch.stack(outputs_coords)  # [decoder_layer, bs, num_query, 4]

        all_out = {'pred_logits': outputs_class,
                   'pred_count': output_count,
                   'pred_boxes': outputs_coord,
                   'caption_probs': outputs_cap_probs,
                   'seq': outputs_cap_seqs,
                   'cl_match_mats': cl_match_mats}
        if outputs_phase_logits:
            all_out['phase_logits'] = outputs_phase_logits
        if others['event_embed'] is not None:
            all_out['event_embed'] = others['event_embed']
        if others['text_embed'] is not None:
            all_out['text_embed'] = others['text_embed']

        out = {k: v[-1] for k, v in all_out.items()}

        if self.aux_loss:
            ks, vs = list(zip(*(all_out.items())))
            out['aux_outputs'] = [{ks[i]: vs[i][j] for i in range(len(ks))} for j in range(num_pred - 1)]

        loss, last_indices, aux_indices = criterion(out, dt['video_target'])
        self.attach_phase_supervision(out, loss, dt['video_target'], last_indices[0])
        self.update_prompt_prototypes(hs[-1], dt['video_target'], last_indices[0])
        if self.enable_contrastive:
            for l_id in range(hs.shape[0]):
                if not self.aux_loss and l_id == 0:
                    continue
                indices = last_indices[0] if l_id == hs.shape[0] - 1 else aux_indices[l_id][0]
                # 🔧 检查event_embed是否为None
                event_embed_l = others['event_embed'][l_id] if others['event_embed'] is not None else None
                contrastive_loss, logits = contrastive_criterion(
                    text_embed=others['text_embed'][l_id],
                    event_embed=event_embed_l,
                    matching_indices=indices,
                    return_logits=True,
                    bg_embed = self.background_embed,
                )
                out['cl_logits'] = logits
                l_dict = {'contrastive_loss': contrastive_loss}
                if l_id != hs.shape[0] - 1:
                    l_dict = {k + f'_{l_id}': v for k, v in l_dict.items()}
                loss.update(l_dict)
        return out, loss
    def parallel_prediction_full(self, dt, criterion, contrastive_criterion, hs, query_embed, init_reference,
                                 inter_references, others,
                                 disable_iterative_refine, disable_captioning=False):
        
        outputs_classes = []
        outputs_classes0 = []
        outputs_coords = []
        outputs_cap_losses = []
        outputs_cap_probs = []
        outputs_cap_seqs = []
        cl_match_mats = []
        outputs_phase_logits = []
        

        num_pred = hs.shape[0]
        for l_id in range(hs.shape[0]):
            if l_id == 0:
                reference = init_reference
            else:
                reference = inter_references[l_id - 1]  # [decoder_layer, batch, query_num, ...]
            hs_lid = hs[l_id]
            outputs_class = self.class_head[l_id](hs_lid)  # [bs, num_query, N_class]
            output_count = self.predict_event_num(self.count_head[l_id], hs_lid)
            phase_logits = self.predict_phase(hs_lid)
            others['phase_logits_for_caption'] = phase_logits
            tmp = self.bbox_head[l_id](hs_lid)  # [bs, num_query, 4]

            # if self.opt.disable_mid_caption_heads and (l_id != hs.shape[0] - 1):
            if l_id != hs.shape[0] - 1:
                cap_probs, seq = self.caption_prediction_eval(
                    self.caption_head[l_id], dt, hs_lid, reference, others, 'none')
            else:
                cap_probs, seq = self.caption_prediction_eval(
                    self.caption_head[l_id], dt, hs_lid, reference, others, self.opt.caption_decoder_type)

            if disable_iterative_refine:
                outputs_coord = reference
            else:
                reference = inverse_sigmoid(reference)
                if reference.shape[-1] == 2:
                    tmp += reference
                else:
                    assert reference.shape[-1] == 1
                    tmp[..., :2] += reference
                outputs_coord = tmp.sigmoid()  # [bs, num_query, 4]

            if self.enable_contrastive:
                if len(others['text_embed']) < num_pred:
                    if len(others['text_embed']) > 0:
                        raw_text_emd, context_text_embed = others['text_embed']
                        text_embed_new = [raw_text_emd] * (num_pred - 1) + [context_text_embed]
                        others['text_embed'] = text_embed_new
                    else:
                        # 如果text_embed为空，创建占位符
                        others['text_embed'] = [torch.zeros(1, 768, device=hs_lid.device)] * num_pred
                assert len(others['text_embed']) == num_pred, \
                    'visual features have {} levels, but text have {}'.format(num_pred, len(others['text_embed']))

                if len(others['text_embed'][l_id]) > 0:
                    text_embed = torch.cat(others['text_embed'][l_id], dim=0)
                else:
                    # 如果text_embed为空，创建占位符
                    text_embed = torch.zeros(1, 768, device=hs_lid.device)
                # 🔧 检查event_embed是否为None
                if others['event_embed'] is not None:
                    event_embed = others['event_embed'][l_id]
                    event_embed = event_embed.reshape(-1, event_embed.shape[-1])
                    cl_match_mat = contrastive_criterion.forward_logits(text_embed, event_embed, self.background_embed).t()
                    cl_match_mats.append(cl_match_mat)
                else:
                    cl_match_mats.append(0)
            else:
                cl_match_mats.append(0)


            outputs_classes.append(outputs_class)
            outputs_classes0.append(output_count)
            outputs_coords.append(outputs_coord)
            if phase_logits is not None:
                outputs_phase_logits.append(phase_logits)
            outputs_cap_probs.append(cap_probs)
            outputs_cap_seqs.append(seq)
        outputs_class = torch.stack(outputs_classes)  # [decoder_layer, bs, num_query, N_class]
        output_count = torch.stack(outputs_classes0)
        outputs_coord = torch.stack(outputs_coords)  # [decoder_layer, bs, num_query, 4]
        all_out = {'pred_logits': outputs_class,
                   'pred_count': output_count,
                   'pred_boxes': outputs_coord,
                   'caption_probs': outputs_cap_probs,
                   'seq': outputs_cap_seqs,
                   'cl_match_mats': cl_match_mats}
        if outputs_phase_logits:
            all_out['phase_logits'] = outputs_phase_logits
        if others['text_embed'] is not None:
            all_out['text_embed'] = others['text_embed']
        if others['event_embed'] is not None:
            all_out['event_embed'] = others['event_embed']

        out = {k: v[-1] for k, v in all_out.items()}
        if self.aux_loss:
            ks, vs = list(zip(*(all_out.items())))
            out['aux_outputs'] = [{ks[i]: vs[i][j] for i in range(len(ks))} for j in range(num_pred - 1)]

        loss, last_indices, aux_indices = criterion(out, dt['video_target'])
        
        if self.enable_contrastive:
            for l_id in range(hs.shape[0]):
                if not self.aux_loss and l_id == 0:
                    continue
                indices = last_indices[0] if l_id == hs.shape[0] - 1 else aux_indices[l_id][0]
                # 🔧 检查event_embed是否为None
                event_embed_l = others['event_embed'][l_id] if others['event_embed'] is not None else None
                contrastive_loss, logits = contrastive_criterion(
                    text_embed=others['text_embed'][l_id],
                    event_embed=event_embed_l,
                    matching_indices=indices,
                    return_logits=True,
                    bg_embed = self.background_embed,
                )
                out['cl_logits'] = logits
                l_dict = {'contrastive_loss': contrastive_loss}
                if l_id != hs.shape[0] - 1:
                    l_dict = {k + f'_{l_id}': v for k, v in l_dict.items()}
                loss.update(l_dict)

        return out, loss

    def parallel_prediction_matched(self, dt, criterion, contrastive_criterion, hs,query_embed, init_reference, inter_references, others,
                                    disable_iterative_refine):
        outputs_classes = []
        outputs_counts = []
        outputs_coords = []
        outputs_cap_costs = []
        outputs_cap_losses = []
        outputs_cap_probs = []
        outputs_cap_seqs = []
        cl_match_mats = []
        outputs_phase_logits = []

        num_pred = hs.shape[0]
        for l_id in range(num_pred):
            hs_lid = hs[l_id]
            reference = init_reference if l_id == 0 else inter_references[
                l_id - 1]  # [decoder_layer, batch, query_num, ...]
            outputs_class = self.class_head[l_id](hs_lid)  # [bs, num_query, N_class]
            outputs_count = self.predict_event_num(self.count_head[l_id], hs_lid)
            phase_logits = self.predict_phase(hs_lid)
            others['phase_logits_for_caption'] = phase_logits
            tmp = self.bbox_head[l_id](hs_lid)  # [bs, num_query, 4]

            cost_caption, loss_caption, cap_probs, seq = self.caption_prediction(self.caption_head[l_id], dt, hs_lid,
                                                                                 reference, others, 'none')
            if disable_iterative_refine:
                outputs_coord = reference
            else:
                reference = inverse_sigmoid(reference)
                if reference.shape[-1] == 2:
                    tmp += reference
                else:
                    assert reference.shape[-1] == 1
                    tmp[..., :1] += reference
                outputs_coord = tmp.sigmoid()  # [bs, num_query, 4]
            if self.enable_contrastive and self.opt.set_cost_cl > 0:
                if len(others['text_embed']) < num_pred:
                    if len(others['text_embed']) > 0:
                        raw_text_emd, context_text_embed = others['text_embed']
                        text_embed_new = [raw_text_emd] * (num_pred - 1) + [context_text_embed]
                        others['text_embed'] = text_embed_new
                    else:
                        # 如果text_embed为空，创建占位符
                        others['text_embed'] = [torch.zeros(1, 768, device=hs_lid.device)] * num_pred
                assert len(others['text_embed']) == num_pred, \
                    'visual features have {} levels, but text have {}'.format(num_pred, len(others['text_embed']))
                if len(others['text_embed'][l_id]) > 0:
                    text_embed = torch.cat(others['text_embed'][l_id], dim=0)
                else:
                    # 如果text_embed为空，创建占位符
                    text_embed = torch.zeros(1, 768, device=hs_lid.device)
                # 🔧 检查event_embed是否为None
                if others['event_embed'] is not None:
                    event_embed = others['event_embed'][l_id]
                    event_embed = event_embed.reshape(-1, event_embed.shape[-1])
                    cl_match_mat = contrastive_criterion.forward_logits(text_embed, event_embed, self.background_embed).t()
                else:
                    cl_match_mat = torch.zeros(1, 1, device=hs_lid.device)
                cl_match_mats.append(cl_match_mat)
            else:
                cl_match_mats.append(0)

            outputs_classes.append(outputs_class)
            outputs_counts.append(outputs_count)
            outputs_coords.append(outputs_coord)
            if phase_logits is not None:
                outputs_phase_logits.append(phase_logits)
            # outputs_cap_losses.append(cap_loss)
            outputs_cap_probs.append(cap_probs)
            outputs_cap_seqs.append(seq)

        outputs_class = torch.stack(outputs_classes)  # [decoder_layer, bs, num_query, N_class]
        outputs_count = torch.stack(outputs_counts)
        outputs_coord = torch.stack(outputs_coords)  # [decoder_layer, bs, num_query, 4]
        # outputs_cap_loss = torch.stack(outputs_cap_losses)

        all_out = {
            'pred_logits': outputs_class,
            'pred_count': outputs_count,
            'pred_boxes': outputs_coord,
            # 'caption_losses': outputs_cap_loss,
            'caption_probs': outputs_cap_probs,
            'seq': outputs_cap_seqs,
            'cl_match_mats': cl_match_mats}
        if outputs_phase_logits:
            all_out['phase_logits'] = outputs_phase_logits
        out = {k: v[-1] for k, v in all_out.items()}

        if self.aux_loss:
            ks, vs = list(zip(*(all_out.items())))
            out['aux_outputs'] = [{ks[i]: vs[i][j] for i in range(len(ks))} for j in range(num_pred - 1)]
            loss, last_indices, aux_indices = criterion(out, dt['video_target'])
            self.attach_phase_supervision(out, loss, dt['video_target'], last_indices[0])
            self.update_prompt_prototypes(hs[-1], dt['video_target'], last_indices[0])
            for l_id in range(hs.shape[0]):
                hs_lid = hs[l_id]
                reference = init_reference if l_id == 0 else inter_references[l_id - 1]
                indices = last_indices[0] if l_id == hs.shape[0] - 1 else aux_indices[l_id][0]
                others['phase_logits_for_caption'] = self.predict_phase(hs_lid)
                cap_loss, cap_probs, seq = self.caption_prediction(self.caption_head[l_id], dt, hs_lid, reference,
                                                                   others, self.opt.caption_decoder_type, indices)

                l_dict = {'loss_caption': cap_loss}
                if self.enable_contrastive:
                    # 🔧 只有event_embed不为None时才计算对比损失
                    if others['event_embed'] is not None:
                        contrastive_loss = contrastive_criterion(
                            text_embed = others['text_embed'][l_id],
                            event_embed = others['event_embed'][l_id],
                            matching_indices = indices,
                            bg_embed = self.background_embed,
                        )
                        l_dict.update({'contrastive_loss': contrastive_loss})
                if l_id != hs.shape[0] - 1:
                    l_dict = {k + f'_{l_id}': v for k, v in l_dict.items()}
                loss.update(l_dict)

            out.update({'caption_probs': cap_probs, 'seq': seq})
        else:
            loss, last_indices = criterion(out, dt['video_target'])
            self.attach_phase_supervision(out, loss, dt['video_target'], last_indices[0])
            self.update_prompt_prototypes(hs[-1], dt['video_target'], last_indices[0])

            l_id = hs.shape[0] - 1
            reference = inter_references[l_id - 1]  # [decoder_layer, batch, query_num, ...]
            hs_lid = hs[l_id]
            indices = last_indices[0]
            others['phase_logits_for_caption'] = self.predict_phase(hs_lid)
            cap_loss, cap_probs, seq = self.caption_prediction(self.caption_head[l_id], dt, hs_lid, reference,
                                                               others, self.opt.caption_decoder_type, indices)
            l_dict = {'loss_caption': cap_loss}
            if self.enable_contrastive:
                # 🔧 只有event_embed不为None时才计算对比损失
                if others['event_embed'] is not None:
                    contrastive_loss = contrastive_criterion(
                        text_embed = others['text_embed'][l_id],
                        event_embed = others['event_embed'][l_id],
                        matching_indices = indices
                    )
                    l_dict.update({'contrastive_loss': contrastive_loss})
            loss.update(l_dict)

            out.pop('caption_losses')
            out.pop('caption_costs')
            out.update({'caption_probs': cap_probs, 'seq': seq})

        return out, loss

    def caption_prediction(self, cap_head, dt, hs, reference, others, captioner_type, indices=None):
        N_, N_q, C = hs.shape
        all_cap_num = len(dt['cap_tensor'])
        query_mask = others['proposals_mask']
        gt_mask = dt['gt_boxes_mask']
        mix_mask = torch.zeros(query_mask.sum().item(), gt_mask.sum().item())
        query_nums, gt_nums = query_mask.sum(1).cpu(), gt_mask.sum(1).cpu()

        hs_r = torch.masked_select(hs, query_mask.unsqueeze(-1)).reshape(-1, C)

        if indices == None:
            row_idx, col_idx = 0, 0
            for i in range(N_):
                mix_mask[row_idx: (row_idx + query_nums[i]), col_idx: (col_idx + gt_nums[i])] = 1
                row_idx=row_idx + query_nums[i]
                col_idx= col_idx + gt_nums[i]

            bigids = mix_mask.nonzero(as_tuple=False)
            feat_bigids, cap_bigids = bigids[:, 0], bigids[:, 1]

        else:
            feat_bigids = torch.zeros(sum([len(_[0]) for _ in indices])).long()
            cap_bigids = torch.zeros_like(feat_bigids)
            total_query_ids = 0
            total_cap_ids = 0
            total_ids = 0
            max_pair_num = max([len(_[0]) for _ in indices])

            new_hr_for_dsa = torch.zeros(N_, max_pair_num, C)  # only for lstm-dsa
            cap_seq = dt['cap_tensor']
            new_seq_for_dsa = torch.zeros(N_, max_pair_num, cap_seq.shape[-1], dtype=cap_seq.dtype)  # only for lstm-dsa
            for i, index in enumerate(indices):
                feat_ids, cap_ids = index
                feat_bigids[total_ids: total_ids + len(feat_ids)] = total_query_ids + feat_ids
                cap_bigids[total_ids: total_ids + len(feat_ids)] = total_cap_ids + cap_ids
                new_hr_for_dsa[i, :len(feat_ids)] = hs[i, feat_ids]
                new_seq_for_dsa[i, :len(feat_ids)] = cap_seq[total_cap_ids + cap_ids]
                total_query_ids += query_nums[i]
                total_cap_ids += gt_nums[i]
                total_ids += len(feat_ids)
        cap_probs = {}
        flag = True

        caption_others = dict(others)
        phase_logits = others.get('phase_logits_for_caption')
        if phase_logits is not None:
            if phase_logits.shape[0] != N_:
                raise ValueError(
                    'caption phase batch {} != caption batch {}'.format(
                        phase_logits.shape[0], N_))
            phase_query_ids = feat_bigids.to(device=phase_logits.device)
            if phase_query_ids.numel() and int(phase_query_ids.max()) >= phase_logits.shape[1]:
                raise ValueError(
                    'caption phase query id {} exceeds phase logits query count {}'.format(
                        int(phase_query_ids.max()), phase_logits.shape[1]))
            caption_others['phase_logits_for_caption'] = phase_logits.index_select(
                1, phase_query_ids
            )

        if captioner_type == 'none':
            cost_caption = torch.zeros(N_, N_q, all_cap_num,
                                       device=hs.device)  # batch_size * num_queries * all_caption_num
            loss_caption = torch.zeros(N_, N_q, all_cap_num, device=hs.device)
            cap_probs['cap_prob_train'] = torch.zeros(1, device=hs.device)
            cap_probs['cap_prob_eval'] = torch.zeros(N_, N_q, 3, device=hs.device)
            seq = torch.zeros(N_, N_q, 3, device=hs.device)
            return cost_caption, loss_caption, cap_probs, seq

        elif captioner_type in ['light']:
            clip = hs_r.unsqueeze(1)
            clip_mask = clip.new_ones(clip.shape[:2])
            event = None

        elif self.opt.caption_decoder_type == 'standard':
            # assert N_ == 1, 'only support batchsize = 1'
            if self.training:
                seq = dt['cap_tensor'][cap_bigids]
                if self.opt.caption_cost_type != 'rl':
                    cap_prob = cap_head(hs[:, feat_bigids], reference[:, feat_bigids], caption_others, seq)
                    cap_probs['cap_prob_train'] = cap_prob
            else:
                with torch.no_grad():
                    cap_prob = cap_head(hs[:, feat_bigids], reference[:, feat_bigids], caption_others,
                                        dt['cap_tensor'][cap_bigids])
                    seq, cap_prob_eval = cap_head.sample(hs, reference, others)
                    if len(seq):
                        seq = seq.reshape(-1, N_q, seq.shape[-1])
                        cap_prob_eval = cap_prob_eval.reshape(-1, N_q, cap_prob_eval.shape[-1])
                    cap_probs['cap_prob_eval'] = cap_prob_eval

            flag = False
            pass

        if flag:
            clip_ext = clip[feat_bigids]
            clip_mask_ext = clip_mask[feat_bigids]

            if self.training:
                seq = dt['cap_tensor'][cap_bigids]
                if self.opt.caption_cost_type != 'rl':
                    cap_prob = cap_head(event, clip_ext, clip_mask_ext, seq)
                    cap_probs['cap_prob_train'] = cap_prob
            else:
                with torch.no_grad():
                    seq_gt = dt['cap_tensor'][cap_bigids]
                    cap_prob = cap_head(event, clip_ext, clip_mask_ext, seq_gt)
                    seq, cap_prob_eval = cap_head.sample(event, clip, clip_mask)

                    if len(seq):
                        # re_seq = torch.zeros(N_, N_q, seq.shape[-1])
                        # re_cap_prob_eval = torch.zeros(N_, N_q, cap_prob_eval.shape[-1])
                        seq = seq.reshape(-1, N_q, seq.shape[-1])
                        cap_prob_eval = cap_prob_eval.reshape(-1, N_q, cap_prob_eval.shape[-1])
                    cap_probs['cap_prob_eval'] = cap_prob_eval

        if self.opt.caption_cost_type == 'loss':
            cap_prob = cap_prob.reshape(-1, cap_prob.shape[-2], cap_prob.shape[-1])
            caption_tensor = dt['cap_tensor'][:, 1:][cap_bigids]
            caption_mask = dt['cap_mask'][:, 1:][cap_bigids]
            cap_loss = cap_head.build_loss(cap_prob, caption_tensor, caption_mask)
            cap_cost = cap_loss

        else:
            raise AssertionError('caption cost type error')

        if indices:
            return cap_loss.mean(), cap_probs, seq

        cap_id, query_id = cap_bigids, feat_bigids
        cost_caption = hs_r.new_zeros((max(query_id) + 1, max(cap_id) + 1))
        cost_caption[query_id, cap_id] = cap_cost
        loss_caption = hs_r.new_zeros((max(query_id) + 1, max(cap_id) + 1))
        loss_caption[query_id, cap_id] = cap_loss
        cost_caption = cost_caption.reshape(-1, N_q,
                                            max(cap_id) + 1)  # batch_size * num_queries * all_caption_num
        loss_caption = loss_caption.reshape(-1, N_q, max(cap_id) + 1)
        return cost_caption, loss_caption, cap_probs, seq
    
    def caption_prediction_eval(self, cap_head, dt, hs, reference, others, decoder_type, indices=None):
        assert indices == None

        N_, N_q, C = hs.shape
        query_mask = others['proposals_mask']
        gt_mask = dt['gt_boxes_mask']
        mix_mask = torch.zeros(query_mask.sum().item(), gt_mask.sum().item())
        query_nums, gt_nums = query_mask.sum(1).cpu(), gt_mask.sum(1).cpu()
        hs_r = torch.masked_select(hs, query_mask.unsqueeze(-1)).reshape(-1, C)

        row_idx, col_idx = 0, 0
        for i in range(N_):
            mix_mask[row_idx: (row_idx + query_nums[i]), col_idx: (col_idx + gt_nums[i])] = 1
            row_idx = row_idx + query_nums[i]
            col_idx = col_idx + gt_nums[i]

        cap_probs = {}

        if decoder_type in ['none']:
            cap_probs['cap_prob_train'] = torch.zeros(1, device=hs.device)
            cap_probs['cap_prob_eval'] = torch.zeros(N_, N_q, 3, device=hs.device)
            seq = torch.zeros(N_, N_q, 3, device=hs.device)
            return cap_probs, seq

        elif decoder_type in ['light']:
            clip = hs_r.unsqueeze(1)
            clip_mask = clip.new_ones(clip.shape[:2])
            event = None
            seq, cap_prob_eval = cap_head.sample(event, clip, clip_mask)
            if len(seq):
                seq = seq.reshape(-1, N_q, seq.shape[-1])
                cap_prob_eval = cap_prob_eval.reshape(-1, N_q, cap_prob_eval.shape[-1])
            cap_probs['cap_prob_eval'] = cap_prob_eval

        elif decoder_type in ['standard']:
            assert N_ == 1, 'only support batchsize > 1'
            with torch.no_grad():
                seq, cap_prob_eval = cap_head.sample(hs, reference, others)
                if len(seq):
                    seq = seq.reshape(-1, N_q, seq.shape[-1])
                    cap_prob_eval = cap_prob_eval.reshape(-1, N_q, cap_prob_eval.shape[-1])
                cap_probs['cap_prob_eval'] = cap_prob_eval

        return cap_probs, seq

class PostProcess(nn.Module):
    """ This module converts the model's output into the format expected by the coco api"""

    def __init__(self, opt):
        super().__init__()
        self.opt = opt
        if opt.enable_contrastive and vars(opt).get('eval_enable_grounding', False):
            from ecsr.matcher import HungarianMatcher_cl
            self.grounding_matcher = HungarianMatcher_cl(cost_class=opt.eval_set_cost_class,
                            cost_bbox=0.0,
                            cost_giou=0.0,
                            cost_alpha = opt.eval_grounding_cost_alpha,
                            cost_gamma = opt.eval_grounding_cost_gamma,
                            cost_cl= opt.eval_set_cost_cl,
                            )

    @torch.no_grad()
    def forward_grounding(self, outputs, target_sizes, targets):
        if not self.opt.enable_contrastive:
            return None, None

        for target in targets:
            target['boxes'] = target['boxes'] * 0
            target['labels'] = target['labels'] * 0

        all_boxes = box_ops.box_cl_to_xy(outputs['pred_boxes'])
        all_boxes[all_boxes < 0] = 0
        all_boxes[all_boxes > 1] = 1
        scale_fct = torch.stack([target_sizes, target_sizes], dim=1)
        all_boxes = all_boxes * scale_fct[:, None, :]
        all_boxes = all_boxes.cpu().numpy().tolist()

        all_logits = outputs['pred_logits'].sigmoid().cpu().numpy().tolist()
        outputs_without_aux = {k: v for k, v in outputs.items() if k != 'aux_outputs' and k != 'enc_outputs'}
        last_indices,_,C = self.grounding_matcher(outputs_without_aux, targets, return_C=True)

        def get_results(indices, C):
            results = []
            for i, (event_ind, cap_ind) in enumerate(indices):
                N_cap = len(targets[i]['boxes'])
                boxes = []
                confs = []
                cl_scores = []
                cap_ind = cap_ind.numpy().tolist()
                for j in range(N_cap):
                    if self.opt.eval_enable_maximum_matching_for_grounding:
                        event_j = C[i][:, j].argmin()
                    else:
                        if j not in cap_ind:
                            # print(C[0].shape, len(C), j)
                            event_j = C[i][:, j].argmin()
                        else:
                            match_id = cap_ind.index(j)
                            event_j = event_ind[match_id]
                    boxes.append(all_boxes[i][event_j])
                    confs.append(all_logits[i][event_j][0])
                    cl_scores.append(C[i][event_j, j].item())
                results.append({'boxes': boxes, 'confs': confs, 'cl_scores': cl_scores})
            return results

        last_results = get_results(last_indices, C)
        cl_scores = outputs['cl_match_mats']
        sizes = [len(v["boxes"]) for v in targets]
        if cl_scores.shape[1] > sum(sizes):
            bs, num_queries, _ = outputs['pred_boxes'].shape
            bg_cl_score = cl_scores[:, -1:].reshape(bs, num_queries, 1)
            cl_scores = cl_scores[:, :-1].reshape(bs, num_queries, -1)
            cl_scores = [torch.cat((c[i], bg_cl_score[i]), dim=1) for i, c in enumerate(cl_scores.split(sizes, dim=-1))]
        return last_results, cl_scores

    @torch.no_grad()
    def forward(self, outputs, target_sizes, loader, model=None, tokenizer=None):
        """ Perform the computation
        Parameters:
            outputs: raw outputs of the model
            target_sizes: tensor of dimension [batch_size] containing the size of each video of the batch
        """
        out_logits, out_bbox = outputs['pred_logits'], outputs['pred_boxes']
        N, N_q, N_class = out_logits.shape
        assert len(out_logits) == len(target_sizes)

        prob = out_logits.sigmoid()
        topk_values, topk_indexes = torch.topk(prob.view(out_logits.shape[0], -1), N_q, dim=1)
        scores = topk_values
        topk_boxes = topk_indexes // out_logits.shape[2]
        labels = topk_indexes % out_logits.shape[2]
        boxes = box_ops.box_cl_to_xy(out_bbox)
        raw_boxes = copy.deepcopy(boxes)
        boxes[boxes < 0] = 0
        boxes[boxes > 1] = 1
        boxes = torch.gather(boxes, 1, topk_boxes.unsqueeze(-1).repeat(1, 1, 2))

        scale_fct = torch.stack([target_sizes, target_sizes], dim=1)
        boxes = boxes * scale_fct[:, None, :]
        seq = outputs['seq']  # [batch_size, num_queries, max_Cap_len=30]
        cap_prob = outputs['caption_probs']['cap_prob_eval']  # [batch_size, num_queries]
        eseq_lens = outputs['pred_count'].argmax(dim=-1).clamp(min=1)
        bs, num_queries = boxes.shape[:2]

        phase_pred = None
        phase_score = None
        phase_probs = None
        if 'phase_logits' in outputs:
            phase_probs_tensor = torch.softmax(outputs['phase_logits'], dim=-1)
            phase_values = torch.arange(
                phase_probs_tensor.shape[-1], device=phase_probs_tensor.device,
                dtype=phase_probs_tensor.dtype
            )
            phase_pred = phase_probs_tensor.argmax(dim=-1).detach().cpu().numpy().astype(np.int64)
            phase_score = phase_probs_tensor.matmul(phase_values).detach().cpu().numpy().astype(float)
            phase_probs = phase_probs_tensor.detach().cpu().numpy().astype(float)

        # Preserve token-level decoder diagnostics in the prediction JSON.
        # These fields distinguish a genuine EOS from a sentence that merely
        # became shorter after post-processing.
        decoder_has_eos = np.zeros((bs, num_queries), dtype=np.bool_)
        decoder_lengths = np.zeros((bs, num_queries), dtype=np.int64)
        decoder_hit_max_len = np.zeros((bs, num_queries), dtype=np.bool_)
        decoder_bigram_repeat = np.zeros((bs, num_queries), dtype=np.float32)
        decoder_trigram_repeat = np.zeros((bs, num_queries), dtype=np.float32)

        def repeat_rate(tokens, n):
            if len(tokens) < n:
                return 0.0
            grams = [tuple(tokens[i:i + n]) for i in range(len(tokens) - n + 1)]
            return 1.0 - len(set(grams)) / float(len(grams))

        if isinstance(seq, torch.Tensor) and seq.numel() > 0:
            seq_ids = seq.detach().cpu().numpy().astype(np.int64)
            eos_idx = int(getattr(self.opt, 'eos_idx', 0))
            pad_idx = int(getattr(self.opt, 'pad_idx', 0))
            for batch_idx in range(min(bs, seq_ids.shape[0])):
                for query_idx in range(min(num_queries, seq_ids.shape[1])):
                    token_ids = seq_ids[batch_idx, query_idx].tolist()
                    eos_positions = [i for i, token in enumerate(token_ids)
                                     if token == eos_idx]
                    pad_positions = [i for i, token in enumerate(token_ids)
                                     if token == pad_idx]
                    has_eos = bool(eos_positions)
                    first_stop = eos_positions[0] if has_eos else (
                        pad_positions[0] if pad_positions else len(token_ids))
                    active_tokens = token_ids[:first_stop]
                    decoder_has_eos[batch_idx, query_idx] = has_eos
                    decoder_lengths[batch_idx, query_idx] = first_stop + 1 if has_eos else first_stop
                    decoder_hit_max_len[batch_idx, query_idx] = (
                        not has_eos and len(token_ids) >= int(self.opt.max_caption_len))
                    decoder_bigram_repeat[batch_idx, query_idx] = repeat_rate(active_tokens, 2)
                    decoder_trigram_repeat[batch_idx, query_idx] = repeat_rate(active_tokens, 3)

        if seq is None and 'gpt2_cap' in outputs['caption_probs']:
            caps = outputs['caption_probs']['gpt2_cap']
            cap_idx = 0
            caps_new = []
            for batch, b in enumerate(topk_boxes):
                caps_b = []
                for q_id, idx in enumerate(b):
                    caps_b.append(caps[cap_idx])
                    cap_idx += 1
                caps_new.append(caps_b)
            caps = caps_new
            mask = outputs['caption_probs']['gen_mask']
            cap_prob = outputs['caption_probs']['cap_prob_eval']
            cap_scores = (mask * cap_prob).sum(2).cpu().numpy().astype('float')
            caps = [[caps[batch][idx] for q_id, idx in enumerate(b)] for batch, b in enumerate(topk_boxes)]
        else:
            if len(seq):
                mask = (seq > 0).float()
                cap_scores = (mask * cap_prob).sum(2).cpu().numpy().astype('float')
                seq = seq.detach().cpu().numpy().astype('int')  # (eseq_batch_size, eseq_len, cap_len)
                caps = [[loader.dataset.translator.rtranslate(s) for s in s_vid] for s_vid in seq]
                caps = [[caps[batch][idx] for q_id, idx in enumerate(b)] for batch, b in enumerate(topk_boxes)]
                cap_scores = [[cap_scores[batch, idx] for q_id, idx in enumerate(b)] for batch, b in enumerate(topk_boxes)]
            else:
                bs, num_queries = boxes.shape[:2]
                cap_scores = [[-1e5] * num_queries] * bs
                caps = [[''] * num_queries] * bs

        if self.opt.enable_contrastive and self.opt.eval_enable_matching_score:
            event_embed = outputs['event_embed']
            cap_list = list(chain(*caps))
            text_encoder_inputs = tokenizer(cap_list, return_tensors='pt', padding=True)

            text_encoder_inputs = {key: _.to(self.opt.device) if isinstance(_, torch.Tensor) else _ for key, _ in
                                  text_encoder_inputs.items()}

            input_cap_num = [len(_) for _ in caps]
            memory = outputs.get('memory', [None] * len(input_cap_num))
            text_embed, word_embed, _, _ = model.text_encoding(text_encoder_inputs, input_cap_num, memory=memory)

            text_embed = torch.cat(text_embed[-1], dim=0) # feature of last decoder layer
            event_embed = event_embed.reshape(-1, event_embed.shape[-1])

            normalized_text_emb = F.normalize(text_embed, p=2, dim=1)
            normalized_event_emb = F.normalize(event_embed, p=2, dim=1)
            cl_logits = torch.mm(normalized_text_emb, normalized_event_emb.t())

            sizes = [num_queries] * bs
            cl_pre_logit = [torch.eq(m.split(sizes, 0)[i].argmax(dim=1), topk_indexes[i]).sum() for i, m in enumerate(cl_logits.split(sizes, 1))]
            cl_scores = [torch.gather(m.split(sizes, 0)[i], 1, topk_indexes[i].unsqueeze(1)).squeeze(1) for i, m in enumerate(cl_logits.split(sizes, 1))]
            cl_scores = [cl_score.cpu().numpy().astype('float') for cl_score in cl_scores]
        else:
            cl_scores = [[0.0] * num_queries] * bs

        results = [
            {'scores': s, 'labels': l, 'boxes': b, 'raw_boxes': b, 'captions': c, 'caption_scores': cs,
             'cl_scores': cls, 'query_id': qid, 'vid_duration': ts, 'pred_seq_len': sl, 'raw_idx': idx,
             'decoder_has_eos': decoder_has_eos[batch_idx][topk_boxes[batch_idx].detach().cpu().numpy()],
             'decoder_length': decoder_lengths[batch_idx][topk_boxes[batch_idx].detach().cpu().numpy()],
             'decoder_hit_max_len': decoder_hit_max_len[batch_idx][topk_boxes[batch_idx].detach().cpu().numpy()],
             'decoder_bigram_repeat_rate': decoder_bigram_repeat[batch_idx][topk_boxes[batch_idx].detach().cpu().numpy()],
             'decoder_trigram_repeat_rate': decoder_trigram_repeat[batch_idx][topk_boxes[batch_idx].detach().cpu().numpy()],
             'phase_pred': (phase_pred[batch_idx][topk_boxes[batch_idx].detach().cpu().numpy()]
                            if phase_pred is not None else None),
             'phase_score': (phase_score[batch_idx][topk_boxes[batch_idx].detach().cpu().numpy()]
                             if phase_score is not None else None),
             'phase_probs': (phase_probs[batch_idx][topk_boxes[batch_idx].detach().cpu().numpy()]
                             if phase_probs is not None else None)}
            for batch_idx, (s, l, b, rb, c, cs, cls, qid, ts, sl, idx) in enumerate(
                zip(scores, labels, boxes, raw_boxes, caps, cap_scores, cl_scores, topk_boxes,
                    target_sizes, eseq_lens, topk_indexes))]
        return results

class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=5000):
        super(PositionalEncoding, self).__init__()
        self.dropout = nn.Dropout(p=0.1)
        
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2, dtype=torch.float32) * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)
        self.register_buffer('pe', pe)
        
    def forward(self, x):
        x = x + self.pe[:, :x.size(1)]
        return self.dropout(x)

class MLP(nn.Module):
    """ Very simple multi-layer perceptron (also called FFN)"""

    def __init__(self, input_dim, hidden_dim, output_dim, num_layers):
        super().__init__()
        self.num_layers = num_layers
        h = [hidden_dim] * (num_layers - 1)
        self.layers = nn.ModuleList(nn.Linear(n, k) for n, k in zip([input_dim] + h, h + [output_dim]))

    def forward(self, x):
        for i, layer in enumerate(self.layers):
            x = F.relu(layer(x)) if i < self.num_layers - 1 else layer(x)
        return x


def build(args):
    device = torch.device(args.device)
    base_encoder = build_base_encoder(args)
    
    # 只在检索启用时加载clip模型
    clip_model = None
    if args.able_ret:
        try:
            import clip  # 动态导入clip模块
            for i in range(10):
                try:
                    with torch.no_grad():
                        clip_model, feature_extractor = clip.load("ViT-L/14", device="cuda")
                    break
                except:
                    print('download error in AutoModel, retry...')
                    time.sleep(1)
        except ImportError:
            print('CLIP module not found. Disabling retrieval module.')
            args.able_ret = False
            clip_model = None
    else:
        print('Retrieval is disabled, skipping CLIP model loading.')

    transformer = build_deforamble_transformer(args)
    captioner = build_captioner(args)

    model = ECSR(
        base_encoder,
        clip_model,
        transformer,
        captioner,
        num_classes=args.num_classes,
        num_queries=args.num_queries,
        num_feature_levels=args.num_feature_levels,
        aux_loss=args.aux_loss,
        with_box_refine=args.with_box_refine,
        opt=args
    )

    matcher = build_matcher_cl(args)
    weight_dict = {'loss_ce': args.cls_loss_coef,
                   'loss_bbox': args.bbox_loss_coef,
                   'loss_giou': args.giou_loss_coef,
                   'loss_counter': args.count_loss_coef,
                   'loss_caption': args.caption_loss_coef,
                   'contrastive_loss': args.contrastive_loss_start_coef,
                   }
    if getattr(args, 'enable_phase_supervision', False):
        weight_dict['loss_phase'] = float(getattr(args, 'phase_loss_coef', 0.0))
        if float(getattr(args, 'phase_direction_loss_coef', 0.0)) > 0.0:
            weight_dict['loss_phase_direction'] = float(
                getattr(args, 'phase_direction_loss_coef', 0.0)
            )
    # TODO this is a hack
    if args.aux_loss:
        aux_weight_dict = {}
        for i in range(args.dec_layers - 1):
            aux_weight_dict.update({k + f'_{i}': v for k, v in weight_dict.items()})
        weight_dict.update(aux_weight_dict)
    losses = ['labels', 'boxes', 'cardinality']

    criterion = SetCriterion_cl(args.num_classes, matcher, weight_dict, losses, focal_alpha=args.focal_alpha,
                             focal_gamma=args.focal_gamma, opt=args)
    contrastive_criterion = ContrastiveCriterion(temperature=args.contrastive_loss_temperature,
                                                 enable_cross_video_cl=args.enable_cross_video_cl,
                                                 enable_e2t_cl = args.enable_e2t_cl,
                                                 enable_bg_for_cl = args.enable_bg_for_cl)
    contrastive_criterion.to(device)
    criterion.to(device)
    postprocessors = {'bbox': PostProcess(args)}

    return model, criterion,contrastive_criterion, postprocessors




class LinearLayer(nn.Module):
    """linear layer configurable with layer normalization, dropout, ReLU."""

    def __init__(self, in_hsz, out_hsz, layer_norm=True, dropout=0.1, relu=True):
        super(LinearLayer, self).__init__()
        self.relu = relu
        self.layer_norm = layer_norm
        if layer_norm:
            self.LayerNorm = nn.LayerNorm(in_hsz)
        layers = [
            nn.Dropout(dropout),
            nn.Linear(in_hsz, out_hsz)
        ]
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        """(N, L, D)"""
        if self.layer_norm:
            x = self.LayerNorm(x)
        x = self.net(x)
        if self.relu:
            x = F.relu(x, inplace=True)
        return x  # (N, L, D)
