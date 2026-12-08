# ECSR-Net Core Model

This directory contains the core ECSR-Net model implementation and the code-level description of its training path. The model combines temporal deformable encoding, ESUM event extraction, ECGR graph propagation, proposal prediction, temporal localization, and dense video captioning.

## 1. Model overview

```text
video features [B, T, 768]
        │
        ▼
BaseEncoder
        │  multi-scale temporal features [B, T', 512]
        ▼
DeformableTransformer encoder/decoder
        │  proposal/query features [B, Q, 512]
        ▼
VideoEventExtractor (ESUM)
        │  event embeddings [B, N, 512]
        ▼
CausalGraphPredictor (ECGR)
        │  adjacency logits [B, N, N]
        │  updated event features [B, N, 512]
        ▼
ECSR prediction heads + LSTM-DSA caption head
        │
        ├─ temporal proposals [B, Q, 2]
        └─ caption token logits / decoded captions
```

### Notation

| Symbol | Meaning |
|---|---|
| $B$ | Batch size; the formal setting uses 1. |
| $T$ | Number of input video-frame features. |
| $Q$ | Number of proposal/query slots; the two formal baseline configurations use 100. |
| $N$ | Number of ESUM semantic event nodes used to construct the ECGR graph. |
| $d$ | Hidden dimension; the formal setting uses 512. |

## 2. Core modules

### Main model

`ecsr/ecsr_ret_encdec_clip.py`

- `ECSR`: combines the temporal encoder, deformable Transformer, event modules, causal graph, proposal heads, and caption head.
- `ECSR.forward`: main training and inference entry point.
- `parallel_prediction_full_train`: parallel proposal prediction and training-loss organization.
- `parallel_prediction_full`: full inference path.
- `caption_prediction` / `caption_prediction_eval`: caption training and decoding.
- `build`: constructs the model, criteria, and postprocessors from the resolved options.

### Temporal encoding

`ecsr/base_encoder.py`

- `BaseEncoder`: projects CLIP ViT-L/14 frame features to the model hidden dimension and builds multi-scale temporal inputs.

`ecsr/deformable_transformer.py`

- `DeformableTransformer`: temporal deformable-attention encoder and decoder.
- `DeformableTransformerEncoder` / `DeformableTransformerDecoder`: encoder and decoder stages.
- `MCA`: caption-side cross-modal attention component.
- `ecsr/ops/`: Python, C++, and CUDA implementations of multi-scale deformable attention.

### ESUM and ECGR

`ecsr/video_events.py`

- `VideoEventExtractor`: extracts event tokens and frame-level event attention from temporal features.
- Outputs event embeddings, an event-validity mask, and temporal attention weights.

`ecsr/causal_graph.py`

- `CausalGraphPredictor`: predicts directed adjacency logits from event embeddings.
- `propagate_causal_messages`: performs graph message passing over event nodes.
- `build_fully_connected_adjacency`: builds the fixed fully connected ablation graph.

`ecsr/event_losses.py`

- `event_diversity_loss`: prevents event-representation collapse.
- `causal_sparsity_loss`: constrains the average graph edge probability.
- `causal_direction_loss`: penalizes mutually active reverse edges.
- `compute_event_losses`: assembles the event and graph auxiliary losses.

### Captioning, matching, and criteria

`ecsr/CaptioningHead/LSTM_DSA.py`

- `LSTMDSACaptioner`: formal `standard` caption decoder.
- `Captioner.forward`: teacher-forcing caption training.
- `Captioner.sample`: autoregressive decoding.
- `ShowAttendTellCore`: attends to video and event features at each caption step.

`ecsr/CaptioningHead/LSTM.py` and `Puppet.py`

- Additional caption-decoder branches used by the caption factory and ablation paths.

`ecsr/matcher.py`

- `HungarianMatcher_cl`: matches proposal predictions to ground-truth events.
- Matching costs combine classification, temporal IoU/position, and caption terms.

`ecsr/criterion.py`

- `SetCriterion_cl`: computes proposal classification, temporal boundary, count, and caption losses.
- `ContrastiveCriterion`: optional text-event contrastive learning criterion.

`ecsr/phase_supervision.py` and `ecsr/prompt_conditioning.py`

- Optional phase-supervision and prompt/prototype paths retained by the model imports.

## 3. Training and experiment settings

### 3.1 Model and training parameters

YouCook2 and ActivityNet Captions use the same learning rate, batch size, and loss weights. Results are averaged over three random seeds.

| Parameter | YouCook2 | ActivityNet Captions |
|---|---:|---:|
| ESUM event nodes $N$ | **8** | **4** |
| ECGR adjacency size $N\times N$ | $8\times8$ | $4\times4$ |
| Visual features | Pre-extracted CLIP ViT-L/14 frame features | Pre-extracted CLIP ViT-L/14 frame features |
| Input feature dimension | 768 | 768 |
| Training epochs | **35** | **20** |
| Batch size | 1 | 1 |
| Initial learning rate | $5\times10^{-5}$ | $5\times10^{-5}$ |
| Learning-rate schedule | Halved every 3 epochs from epoch 10 | Halved every 3 epochs from epoch 10 |
| Number of random seeds | 3 | 3 |
| Additional video-language pretraining | None | None |

$N$ denotes the number of semantic event nodes extracted by ESUM for ECGR graph construction. ESUM queries and localization queries use independent parameters, so semantic nodes do not need to correspond one-to-one with final predicted segments. The selected $N$ values are based on sensitivity analysis; YouCook2 compares $N\in\{4,8,12,16,20\}$ and selects 8.

For the two formal baseline configurations, the proposal/query count is $Q=100$. This is distinct from $N$: $Q$ is the number of temporal proposal slots, while $N$ is the number of ESUM graph nodes.

### 3.2 Loss weights and target average edge probability

| Parameter | YouCook2 | ActivityNet Captions |
|---|---:|---:|
| Diversity loss weight $\lambda_{\mathrm{div}}$ | 1.9 | 1.9 |
| Structural sparsity weight $\lambda_{\mathrm{sp}}$ | 0.15 | 0.15 |
| Direction regularization weight $\lambda_{\mathrm{dir}}$ | 0.65 | 0.65 |
| Target average edge probability $\rho$ | 0.2 | 0.2 |
| Caption loss weight | 2.0 | 2.0 |
| Boundary regression loss weight | 4.0 | 4.0 |
| Event classification loss weight | 2.0 | 2.0 |
| Event-count loss weight | 0.5 | 0.5 |

The sparsity term constrains the mean non-diagonal edge probability toward $\rho=0.2$. Its contribution to the total objective is scaled by $\lambda_{\mathrm{sp}}=0.15$. The direction regularizer is computed before the decoder-side temporal mask; the corrected decoder path uses a strict time-ordered mask.

```text
lambda_div = 1.9
lambda_sp  = 0.15
lambda_dir = 0.65
rho        = 0.2
```

### 3.3 Dataset splits and evaluation

The split files below are the annotation files used by this project. The video count is the number of top-level JSON video entries; the segment count is the total number of `timestamps` / `sentences` entries.

#### YouCook2

| Role | File | Videos | Segments |
|---|---|---:|---:|
| Training | `data/yc2/captiondata/train.json` | 1,237 | 9,586 |
| Validation / local evaluation | `data/yc2/captiondata/val.json` | 436 | 3,350 |

The training loader reads `train.json`, and the validation loader reads `val.json`. The repository does not contain a separate public YouCook2 test caption-GT file, so locally reproducible caption and localization metrics are computed on `val.json`.

#### ActivityNet Captions

| Role | File | Videos | Segments |
|---|---|---:|---:|
| Training | `data/anet/captiondata/train_modified.json` | 10,009 | 37,421 |
| Main validation input | `data/anet/captiondata/val_1.json` | 4,917 | 17,505 |
| Validation reference file | `data/anet/captiondata/val_2.json` | 4,885 | 17,031 |

- The validation loader reads `val_1.json`.
- The evaluator uses `val_1.json` as the evaluation input and passes both `val_1.json` and `val_2.json` as caption and paragraph references.
- `val_1.json` and `val_2.json` are not disjoint splits: they share 4,885 videos, while `val_1.json` contains 32 additional videos.
- `fake_test.json` contains 5,044 test-video metadata entries but is not a ground-truth caption file.

The evaluation protocol follows CM², with temporal IoU thresholds 0.3, 0.5, 0.7, and 0.9. Reported caption metrics are CIDEr, METEOR, BLEU-4, and SODA$_c$; localization metrics are F1, Recall, and Precision. Main results are averaged over three seeds, and the revision reports mean ± standard deviation.

## 4. Core training procedure

### 4.1 Temporal encoding

1. `ECSR.forward` receives `video_tensor` with shape `[B,T,768]`, a valid-frame mask, video duration, and event targets.
2. `BaseEncoder` projects CLIP features to 512 dimensions and builds multi-scale temporal features.
3. `DeformableTransformer` encodes the temporal memory and produces proposal features `hs` for each decoder layer.

### 4.2 Event extraction and graph propagation

1. `VideoEventExtractor` applies learnable ESUM queries to obtain `event_emb` with shape `[B,N,512]`, together with event masks and temporal attention.
2. `CausalGraphPredictor` forms `[h_i,h_j,|h_i-h_j|]` for every event pair and predicts `adj_logits` with shape `[B,N,N]`.
3. The logits are converted with `sigmoid`; self-loops and invalid event pairs are masked.
4. Message passing aggregates incoming messages using $A^T X$. Each target event therefore receives information from its source events. Residual updates produce `event_updated`, which is ordered by the graph score and projected into `event_tokens`.
5. The event tokens are provided to the caption decoder, while the graph tensors are stored in `event_aux` for auxiliary supervision.

When decoder-side direction rectification is enabled in the main implementation, the original graph logits and structural losses remain unchanged. The decoder input additionally uses a time-aware forward adjacency, where the stronger edge of a mutually directed pair is assigned to the earlier-to-later direction before strict temporal masking.

### 4.3 Proposal prediction and captioning

For every Transformer decoder layer, the model computes:

- classification logits from `class_head`;
- normalized temporal center-length predictions from `bbox_head`;
- event-count logits from `count_head`;
- caption token probabilities from the LSTM-DSA caption head;
- optional text-event contrastive logits from `ContrastiveCriterion`.

Intermediate decoder layers produce auxiliary outputs for deep supervision. The final layer produces the main output.

### 4.4 Hungarian matching and task losses

`SetCriterion_cl.forward` first calls `HungarianMatcher_cl` to match proposal predictions to ground-truth events using classification, temporal boundary, and caption costs. The matched pairs are then used to compute:

- `loss_ce`: focal classification loss;
- `loss_bbox` and `loss_giou`: temporal boundary regression and generalized IoU losses;
- `loss_counter`: event-count loss;
- `loss_caption`: teacher-forcing caption loss on matched events;
- optional `contrastive_loss`: text-event alignment loss.

Caption supervision is applied to matched prediction-target pairs rather than averaged over all proposal slots.

### 4.5 Event and graph auxiliary losses

The training-side loss aggregation calls `compute_event_losses` with the `event_aux` dictionary:

- `event_diversity_loss` reduces collapse among updated event representations;
- `causal_sparsity_loss` constrains the mean valid non-diagonal edge probability toward $\rho$;
- `causal_direction_loss` penalizes the product of reciprocal edge probabilities, discouraging both directions from being simultaneously strong.

### 4.6 Objective and parameter update

The total objective is:

```text
L_total = L_classification
        + L_boundary
        + L_count
        + L_caption
        + lambda_div * L_event_diversity
        + lambda_sp  * L_causal_sparsity
        + lambda_dir * L_causal_direction
```

Each training iteration then:

1. sums the enabled losses with their configured coefficients;
2. backpropagates through the complete ECSR model;
3. clips the gradients;
4. updates the encoder, Transformer, ESUM, ECGR, proposal heads, and caption head with Adam/AdamW;
5. applies the epoch-level learning-rate schedule and evaluates on the validation split.

## 5. License and usage restrictions

This core snapshot is released under the **ECSR-Net Research Reproduction License v1.0**, provided in the accompanying [`LICENSE`](LICENSE) file.

Permission is granted only to download and run the unmodified original ECSR-Net code and documentation for:

- reproducing the experiments and results described in the accompanying materials;
- non-commercial academic research, teaching, or evaluation directly related to reproduction.

Without prior written permission from the copyright holder, the following uses are prohibited:

- any commercial use or use for monetary advantage;
- modifying, adapting, translating, or creating derivative works;
- publicly redistributing, repackaging, sublicensing, selling, renting, or hosting the code or derivatives;
- incorporating the code into a product, production system, commercial service, or hosted API;
- using the code or its outputs to provide a commercial service or to train a commercial model.

Any exception requires prior written permission. Permitted copies must retain this README, the `LICENSE` file, and the attribution to the ECSR-Net project.

This is a custom research-reproduction license and is not an OSI-approved open-source license. Third-party components, including the deformable-attention C++/CUDA sources, remain subject to their original licenses and are not relicensed by this file. No warranty is provided.
