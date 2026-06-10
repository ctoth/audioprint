---
title: "BEATs: Audio Pre-Training with Acoustic Tokenizers"
authors: "Sanyuan Chen, Yu Wu, Chengyi Wang, Shujie Liu, Daniel Tompkins, Zhuo Chen, Furu Wei"
year: 2023
venue: "ICML 2023"
doi_url: "https://doi.org/10.48550/arXiv.2212.09058"
pages: 16
arxiv_id: "2212.09058"
---

# BEATs: Audio Pre-Training with Acoustic Tokenizers

## Extraction Provenance
Read from local page images `pngs/page-000.png` through `pngs/page-015.png` on 2026-06-10. `page-000.png` was visually negated after conversion because the initial render made the title/abstract text unreadable; no PDF text extraction was used as the basis for these notes.

## One-Sentence Summary
BEATs replaces reconstruction-based audio SSL with iterative masked discrete-label prediction, where an acoustic tokenizer and an audio transformer improve each other through random-projection cold start, self-distillation, and optional supervised-teacher refinement. *(p.1-p.7)*

## Problem Addressed
Prior audio SSL systems mostly use contrastive learning or reconstruction objectives over low-level time-frequency details, but reconstruction can waste capacity on semantically irrelevant information and does not directly encourage high-level audio abstraction. *(p.1-p.4)* Discrete-label prediction works well in language and vision, yet general audio lacks natural phoneme-like sequences and has continuous signals with varied event durations and large non-speech variation, making semantic tokenization difficult. *(p.1-p.4)*

## Key Contributions
- Proposes BEATs, an iterative framework in which an acoustic tokenizer generates patch-level discrete labels and an audio SSL model learns masked label prediction from those labels. *(p.2-p.4)*
- Uses a random-projection tokenizer as a cold start when no teacher model exists. *(p.5)*
- Introduces a self-distilled tokenizer trained from the previous iteration's pre-trained or fine-tuned BEATs model so discrete labels become more semantically informative. *(p.5-p.6)*
- Uses a vanilla ViT-style audio model without heavy structural engineering, relying on masked discrete-label prediction and tokenizer quality instead. *(p.6-p.8)*
- Reports strong single-model and ensemble performance on AS-2M, AS-20K, ESC-50, Speech Commands KS1/KS2, and IEMOCAP emotion recognition. *(p.7-p.12)*
- Provides visualization evidence that BEATs tokenizer targets cluster by semantic audio class and resist random waveform disturbances better than reconstruction targets. *(p.11)*

## Methodology
BEATs alternates between tokenizer training and audio SSL model training. In each iteration, unlabeled audio is converted into acoustic features, split into regular grid patches, flattened to a sequence, and assigned patch-level discrete labels by the current acoustic tokenizer. The audio SSL model then masks input patches and predicts the tokenizer labels at masked positions. After the SSL model converges, it becomes the teacher used to train the next tokenizer. *(p.2-p.4)*

The first iteration uses a random-projection tokenizer: each patch vector is projected through a randomly initialized linear layer, then assigned to the nearest frozen random codebook embedding. Starting from the second iteration, BEATs trains a self-distilled tokenizer. The self-distilled tokenizer encodes patches with a 12-layer Transformer, quantizes encoded vectors against a learnable codebook using l2-normalized nearest-neighbor lookup, and trains a 3-layer Transformer tokenizer estimator to predict teacher-model outputs. The tokenizer estimator is discarded at inference; the tokenizer encoder and codebook produce patch-level labels. *(p.5-p.6)*

The audio SSL model uses a ViT structure: linear patch projection, Transformer encoder layers, convolution-based relative position embeddings, gated relative position bias, and DeepNorm for stable pretraining. For masked audio modeling, 75% of input patches are randomly masked, only unmasked patches are fed to the encoder, and the model predicts discrete labels for masked positions through a Transformer label predictor. *(p.6-p.7)*

Fine-tuning discards the label predictor, appends a task-specific linear classifier, optionally applies time/frequency masking as SpecAugment-style augmentation, feeds the whole patch sequence to the encoder, mean-pools a linear projection of encoder states, and applies softmax or sigmoid classification. CE is used for single-label tasks; BCE is used for multi-label tasks and mixup-enabled settings. *(p.7, p.16)*

## Key Equations / Statistical Models

$$
\hat{z}_t = \arg\min_i ||v_i - W x_t||_2^2
$$

Where `x_t` is the `t`-th patch vector, `W` is the random linear projection, `v_i` is a frozen random codebook embedding, `K` is codebook size, and `\hat{z}_t` is the nearest-neighbor label index for the random-projection tokenizer. *(p.5)*

$$
\hat{z}_t = \arg\min_i ||\ell_2(v_i) - \ell_2(e_t)||_2^2
$$

Where `e_t` is the encoded vector from the self-distilled tokenizer encoder and `v_i` is a learnable codebook embedding. l2 normalization improves codebook utilization. *(p.6)*

$$
\max_{X \in D}\sum_{t=1}^{T}\cos(o_t,\hat{o}_t) - ||sg[\ell_2(e_t)]-\ell_2(v_{\hat{z}_t})||_2^2 - ||\ell_2(e_t)-sg[\ell_2(v_{\hat{z}_t})]||_2^2
$$

Where `D` is the pretraining dataset, `o_t` is the tokenizer estimator output, `\hat{o}_t` is the teacher model output, `sg[]` is stop-gradient, and the two squared terms are VQ-style codebook/commitment losses with straight-through gradients and EMA codebook updates. *(p.6)*

$$
L_{MAM} = -\sum_{t \in M} \log p(\hat{z}_t | X^U)
$$

Where `M` is the set of masked positions containing 75% of patches, `X^U` is the unmasked patch sequence, and `\hat{z}_t` is the tokenizer label for masked patch `t`. *(p.7)*

$$
p(C) = \mathrm{Softmax}(\mathrm{MeanPool}(W_cR))
$$

Where `R` is the encoder representation sequence after feeding the whole patch sequence, `W_c` is the task classifier projection, and `C` is the downstream class label set. *(p.7)*

## Parameters

| Name | Symbol | Units | Default | Range | Page | Notes |
|------|--------|-------|---------|-------|------|-------|
| Mask ratio for MAM | `|M|/T` | fraction | 0.75 | - | p.6-p.7 | Randomly mask 75% of input patches during pretraining. |
| Codebook size | `K` | embeddings | 1024 | - | p.9 | All tokenizers use 1024 entries. |
| Codebook dimension | - | dims | 256 | - | p.9 | All tokenizers use 256-dimensional embeddings. |
| BEATs encoder layers | - | layers | 12 | - | p.8 | ViT-style backbone. |
| Hidden size | - | dims | 768 | - | p.8 | 90M parameter model. |
| Attention heads | - | heads | 8 | - | p.8 | 12-layer, 768-d hidden transformer. |
| Model parameters | - | count | 90M | - | p.8-p.9 | Comparable to prior SOTA audio SSL baselines. |
| Sample rate | - | Hz | 16,000 | - | p.8 | Raw waveform conversion. |
| Mel filter banks | - | bins | 128 | - | p.8 | Acoustic feature dimension. |
| Povey window | - | ms | 25 | - | p.8 | Feature extraction window. |
| Feature shift | - | ms | 10 | - | p.8 | Acoustic feature frame shift. |
| Patch size | - | bins | 16 x 16 | - | p.8 | Split acoustic features into 16 x 16 patches. |
| Normalization mean | - | - | 0 | - | p.8 | Acoustic features normalized to mean 0. |
| Normalization std | - | - | 0.5 | - | p.8 | Acoustic features normalized to std 0.5. |
| Pretraining steps | - | steps | 400K | - | p.9, p.16 | All BEATs model pretraining. |
| Tokenizer training steps | - | steps | 400K | - | p.9, p.16 | Self-distilled tokenizer with SSL teacher. |
| Supervised-tokenizer teacher steps | - | steps | 400K | - | p.9, p.16 | Self-distilled tokenizer with fine-tuned supervised teacher. |
| AS-2M fine-tune rerun steps | - | steps | 100K | - | p.12 | Used to make 10-model AS-2M ensemble. |
| SSL teacher tokenizer batch | - | seconds | 1.4K | - | p.9, p.16 | Tokenizer training batch. |
| Model pretraining batch | - | seconds | 5.6K | - | p.9, p.16 | Pretraining batch. |
| Supervised teacher tokenizer batch | - | seconds | 1.4K | - | p.9 | Teacher tokenizer training batch. |
| Peak learning rate | - | - | 5e-4 | 1e-4/3e-5 for fine-tuning tasks | p.9, p.16 | Pretraining/tokenizer LR; fine-tune varies by task. |
| Optimizer | - | - | AdamW | - | p.16 | Betas 0.9, 0.98. |
| Weight decay | - | - | 0.01 | - | p.16 | All settings. |
| Warmup steps | - | steps | 32K PT/tokenizer; 5K/8K FT | 5K-32K | p.16 | Appendix hyperparameter table. |
| GPU count | - | GPUs | 16 PT; 8 tokenizer; 4 FT | 4-16 | p.16 | Appendix table. |
| Dropout | - | - | 0.1 tokenizer; 0.0/0.1 FT | 0.0-0.1 | p.16 | Depends on task. |
| Layer dropout | - | - | 0.0 | - | p.16 | Appendix table. |
| SpecAug time/frequency | - | - | task-dependent | 0.15-0.3 | p.16 | Used in fine-tuning. |
| Mixup | - | - | 0.8 AS-2M/KS2; 0.0 others | 0.0-0.8 | p.16 | Appendix table. |
| Dataset mean | - | - | 15.41663 tokenizer/PT; 11.72215 AS-2M; 11.43905 AS-20K; 11.41045 KS; 12.0889 ER | - | p.16 | Normalization values. |
| Dataset std | - | - | 6.55582 tokenizer/PT; 10.60431 AS-2M; 5.64913 AS-20K; 5.67857 KS; 4.29147 ER | - | p.16 | Normalization values. |

## Effect Sizes / Key Quantitative Results

| Outcome | Measure | Value | CI | p | Population/Context | Page |
|---------|---------|-------|----|---|--------------------|------|
| BEATs_iter3+ AS-2M | mAP | 48.6 | - | - | Single model, AS SSL data | p.9-p.10 |
| BEATs_iter3+ AS-20K | mAP | 38.9 | - | - | Single model broad SOTA table | p.9-p.10 |
| BEATs_iter3+ ESC-50 | accuracy % | 98.1 | - | - | With AS-2M supervised data in broad table | p.9 |
| BEATs_iter3+ KS1 | accuracy % | 98.1 | - | - | Speech Commands V1 | p.9 |
| BEATs_iter3+ KS2 | accuracy % | 98.1 | - | - | Speech Commands V2 | p.9 |
| BEATs_iter3+ ER | accuracy % | 65.0 | - | - | IEMOCAP emotion recognition | p.9 |
| BEATs_iter3+ AS-20K with AS-2M fine-tuned teacher tokenizer | mAP | 41.8 | - | - | Tokenizer comparison table | p.10 |
| BEATs_iter3+ ESC-50 with AS-2M fine-tuned teacher tokenizer | accuracy % | 97.1 | - | - | No extra supervised AS-2M pretraining for fair tokenizer comparison | p.10 |
| BEATs 5-model ensemble | AS-2M mAP | 50.4 | - | - | Ensemble of five AS-2M fine-tuned BEATs models | p.11-p.12 |
| BEATs 10-model ensemble | AS-2M mAP | 50.6 | - | - | Adds five rerun fine-tuned models | p.11-p.12 |
| ESC-50 error reduction | relative error | 25% | - | - | Abstract claim over previous SOTA | p.1-p.3 |

## Methods & Implementation Details
- Pretrain tokenizers and audio SSL models on AudioSet AS-2M; evaluate on AS-2M, AS-20K, ESC-50, Speech Commands V1/V2, and IEMOCAP ER. *(p.7-p.8)*
- Use AS-2M balanced and unbalanced training clips for AS-2M fine-tuning; use only the 21K balanced set for AS-20K. Evaluate on the 19K AudioSet eval set using mAP. *(p.8)*
- Use 5-fold cross-validation for ESC-50 and IEMOCAP ER. *(p.8)*
- BEATs_iter1 uses random-projection tokenizer; BEATs_iter2 uses a self-distilled tokenizer with BEATs_iter1 as teacher; BEATs_iter3 uses BEATs_iter2 as teacher; BEATs_iter3+ uses fine-tuned BEATs_iter2 as teacher. *(p.8-p.10)*
- The self-distilled tokenizer is not highly sensitive to whether the teacher is BEATs_iter1 or BEATs_iter2, but using a supervised fine-tuned BEATs_iter2 teacher produces the strongest audio-classification token labels. *(p.10)*
- During fine-tuning, pretrained model weights are kept frozen for SUPERB policy evaluation where marked, but BEATs main fine-tuning attaches a classifier and trains downstream models. *(p.9)*
- T-SNE visualization uses ten ESC-50 validation samples, adds random waveform disturbances using RIR reverberation and DNS noise, and shows same-class/same-audio disturbed variants cluster better with BEATs targets than reconstruction targets. *(p.11)*

## Figures of Interest
- **Fig. 1 (p.2):** Iterative BEATs loop: tokenizer labels unlabeled audio, SSL model learns masked label prediction, SSL model distills back into tokenizer.
- **Fig. 2 (p.5):** Random-projection tokenizer and self-distilled tokenizer diagrams.
- **Fig. 3 (p.7):** Audio SSL model pretraining and fine-tuning; MAM label predictor for pretraining, linear classifier for fine-tuning.
- **Fig. 4 (p.11):** T-SNE target comparison; reconstruction targets scatter under disturbances, BEATs_iter3 and BEATs_iter3+ targets cluster more semantically.

## Results Summary
BEATs_iter3+ sets the strongest reported single-model AS-2M result in the paper at 48.6 mAP, ahead of Audio-MAE 47.4 and prior supervised/SSL baselines with fewer parameters than Audio-MAE-L. The 10-model BEATs ensemble reaches 50.6 AS-2M mAP. The random-projection tokenizer already beats several reconstruction-based systems on five of six tasks, but self-distillation improves label quality, especially for scarce-data tasks. Using a supervised fine-tuned teacher for tokenizer training gives the best AS-20K and ESC-50 results in the tokenizer comparison. *(p.9-p.12)*

## Limitations
The paper's explicit future work is to scale model size and pretraining data and to combine audio with vision and language. *(p.12)* Practical limitations implied by the method include a multi-stage iterative pipeline, substantial 400K-step tokenizer/model training costs, reliance on AudioSet-scale unlabeled data, and possible leakage of supervised-task semantics into the tokenizer when using BEATs_iter3+. *(p.8-p.10, p.16)*

## Arguments Against Prior Work
- Reconstruction objectives focus on low-level time-frequency correctness and can neglect semantic abstraction; BEATs argues discrete labels are a better pretraining target for audio understanding. *(p.1-p.4, p.11)*
- Contrastive objectives and reconstruction methods do not directly solve semantic tokenization for continuous general audio; BEATs uses tokenizer distillation to create semantic labels. *(p.3-p.6)*
- Heavy audio-specific model engineering is less central than the target-label design: BEATs uses a vanilla ViT backbone and attributes gains to acoustic tokenizer quality. *(p.6-p.8)*

## Design Rationale
- Use random-projection tokenization first because there is no teacher model in iteration 1, and random projected nearest-neighbor labels are sufficient as a cold start. *(p.5)*
- Use self-distillation after iteration 1 because the trained SSL model contains semantic knowledge that can refine token labels beyond simple feature clustering. *(p.4-p.6, p.10)*
- Use discrete label prediction rather than reconstruction because labels can discard redundant waveform detail and force abstraction of event semantics. *(p.1-p.4, p.11)*
- Feed only unmasked patches to the encoder in pretraining to accelerate training and slightly improve downstream tasks. *(p.7)*
- Use supervised fine-tuned teachers in BEATs_iter3+ when target semantics are allowed to shape tokenizers; this improves AS-20K and AS-2M substantially. *(p.8-p.10)*

## Testable Properties
- The first BEATs iteration should work with a frozen random-projection tokenizer and still improve over several reconstruction baselines on most tasks. *(p.5, p.10)*
- A self-distilled tokenizer trained from a prior BEATs model should improve AS-2M/AS-20K/ESC-50 over random projection. *(p.10)*
- MAM pretraining should mask 75% of patches and optimize cross entropy over tokenizer labels only at masked positions. *(p.6-p.7)*
- Codebook labels should be generated from l2-normalized nearest-neighbor lookup in the self-distilled tokenizer to improve codebook utilization. *(p.6)*
- A tokenizer trained from a supervised fine-tuned teacher should produce the strongest AS-20K and ESC-50 tokenizer comparison results. *(p.10)*
- BEATs tokenizer targets should cluster random disturbances of the same audio/class more tightly than reconstruction targets in an ESC-50 visualization setup. *(p.11)*

## Relevance to Project
BEATs is relevant to audioprint as a semantic-token pretraining recipe rather than an exact fingerprinting method. Its acoustic tokenizer could be repurposed as a discrete semantic code layer for candidate filtering, robustness-aware reranking, or learned token features alongside exact fingerprints. The caution is that BEATs intentionally discards low-level detail, which helps audio understanding but may harm exact-recording identification unless paired with a high-specific fingerprint channel.

## Collection Cross-References

### Already in Collection
- [Masked Autoencoders that Listen](../Huang_2022_MaskedAutoencodersListen/notes.md) - cited as Audio-MAE, a reconstruction-based masked audio modeling baseline that BEATs outperforms by switching to semantic discrete-label prediction.
- [CLAP: Learning Audio Concepts From Natural Language Supervision](../Elizalde_2022_CLAPLearningAudioConcepts/notes.md) - cited as an in-domain supervised audio-language pretraining baseline using paired audio/text supervision.
- [Audio Set: An Ontology and Human-Labeled Dataset for Audio Events](../Gemmeke_2017_AudioSetOntologyHuman-labeled/notes.md) - cited as the AS-2M/AS-20K dataset source and 527-class evaluation substrate.
- [PANNs: Large-Scale Pretrained Audio Neural Networks for Audio Pattern Recognition](../Kong_2019_PANNsLarge-ScalePretrainedAudio/notes.md) - cited as a no-pretraining and in-domain supervised baseline family for audio classification.
- [BYOL for Audio: Self-Supervised Learning for General-Purpose Audio Representation](../Niizumi_2021_BYOLAudioSelf-SupervisedLearning/notes.md) - cited as a reconstruction/augmentation-invariant self-supervised audio representation baseline.
- [Contrastive Learning of General-Purpose Audio Representations](../Saeed_2020_ContrastiveLearningGeneral-PurposeAudio/notes.md) - cited as a contrastive audio SSL baseline that contrasts with BEATs' masked discrete-label objective.

### New Leads (Not Yet in Collection)
- Chiu et al. (2022) - "Self-supervised learning with random-projection quantizer for speech recognition" - source of the random-projection tokenizer idea used for BEATs cold start.
- Gong et al. (2021) - "AST: Audio spectrogram transformer" - ImageNet-pretrained audio transformer baseline.
- Gong et al. (2022) - "SSAST: Self-supervised audio spectrogram transformer" - patch-based reconstruction/contrastive audio SSL baseline.
- Baade et al. (2022) - "MAE-AST: Masked autoencoding audio spectrogram transformer" - direct masked reconstruction competitor.
- Chong et al. (2022) - "Masked spectrogram prediction for self-supervised audio pre-training" - direct masked spectrogram prediction competitor.
- Chen et al. (2022) - "WavLM: Large-scale self-supervised pre-training for full stack speech processing" - speech SSL teacher/tokenization precedent.
- Hsu et al. (2021) - "HuBERT: Self-supervised speech representation learning by masked prediction of hidden units" - speech discrete-label masked prediction precedent.
- Gong et al. (2022) - "Contrastive audio-visual masked autoencoder" - multimodal masked audio-visual baseline.

### Cited By (in Collection)
- (none found)

### Supersedes or Recontextualizes
- [Masked Autoencoders that Listen](../Huang_2022_MaskedAutoencodersListen/notes.md) - BEATs explicitly challenges reconstruction as the preferred audio SSL target, arguing semantic-rich discrete labels outperform low-level masked reconstruction for audio understanding benchmarks.

### Conceptual Links (not citation-based)
- [Neural Audio Fingerprint for High-Specific Audio Retrieval Based on Contrastive Learning](../Chang_2020_NeuralAudioFingerprintHigh-specific/notes.md) - both learn audio representations with retrieval/classification downstream utility, but Chang optimizes exact segment discrimination while BEATs intentionally abstracts to semantic token labels.
- [Contrastive Learning of General-Purpose Audio Representations](../Saeed_2020_ContrastiveLearningGeneral-PurposeAudio/notes.md) - BEATs provides a contrasting hypothesis: class-like discrete token prediction can beat instance-level contrastive audio objectives for semantic understanding.
- [CLAP: Learning Audio Concepts From Natural Language Supervision](../Elizalde_2022_CLAPLearningAudioConcepts/notes.md) - complementary semantic supervision route: CLAP aligns audio to text labels/captions, while BEATs creates audio-only discrete labels by tokenizer distillation.

## Open Questions
- [ ] Can BEATs discrete acoustic tokens retain enough timing and recording-specific information for near-duplicate retrieval, or are they too semantic for fingerprinting?
- [ ] Would a two-stage system using exact fingerprints for candidates and BEATs tokens for semantic reranking improve robustness to distortions?
- [ ] Does BEATs_iter3+ supervised-teacher tokenization overfit task semantics in ways that are undesirable for open-catalog audio search?
- [ ] Can tokenizer codebook usage statistics serve as compact audio fingerprints or coarse hash keys?

## Related Work Worth Reading
- Xu et al. 2022, Masked Autoencoders that Listen: reconstruction-based masked audio modeling baseline now in this collection. *(p.16)*
- Gong et al. 2021, AST and Gong et al. 2022, SSAST: audio spectrogram transformer baselines. *(p.13)*
- Baade et al. 2022, MAE-AST; Chong et al. 2022, MaskSpec; Niizumi et al. 2022, masked spectrogram modeling: direct reconstruction/masked-token baselines. *(p.12-p.14)*
- Hsu et al. 2021, HuBERT and Chen et al. 2022, WavLM: speech SSL tokenization/distillation precedents. *(p.12-p.14)*
- Gemmeke et al. 2017, AudioSet; Kong et al. 2020, PANNs; Elizalde et al. 2022, CLAP: already collected substrates and comparators. *(p.13-p.14)*
