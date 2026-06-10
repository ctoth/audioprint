---
title: "Masked Autoencoders that Listen"
authors: "Po-Yao Huang, Hu Xu, Juncheng Li, Alexei Baevski, Michael Auli, Wojciech Galuba, Florian Metze, Christoph Feichtenhofer"
year: 2022
venue: "NeurIPS 2022"
doi_url: "https://doi.org/10.48550/arXiv.2207.06405"
pages: 20
arxiv_id: "2207.06405"
---

# Masked Autoencoders that Listen

## Extraction Provenance
Read from local page images `pngs/page-000.png` through `pngs/page-019.png` on 2026-06-10. No PDF text extraction was used as the basis for these notes.

## One-Sentence Summary
Audio-MAE adapts image masked autoencoders to log-mel spectrogram patches, using high-ratio masked reconstruction for audio-only self-supervised pretraining and local-window decoder attention to recover spectrogram structure efficiently. *(p.1-p.4)*

## Problem Addressed
Transformer audio classifiers often reuse ImageNet-pretrained visual models by deflating RGB patch embeddings to one-channel spectrograms and interpolating positional embeddings, but image-to-audio transfer can be suboptimal because spectrograms have different local structure and inherit non-audio label bias. *(p.1-p.3)* Audio-only SSL methods before this paper usually encode full masked and unmasked audio segments or add contrastive objectives, which keeps computation high and does not exploit MAE's efficiency of discarding masked tokens before the encoder. *(p.2-p.4)*

## Key Contributions
- Extends MAE to audio spectrograms with an encoder that sees only visible patches and a decoder that reconstructs masked patches from encoded visible context plus mask tokens. *(p.1-p.4)*
- Shows high unstructured random masking, around 80%, is feasible for spectrogram pretraining, while lower structured time+frequency masking works better during fine-tuning. *(p.3, p.6)*
- Adds local attention in the decoder because spectrogram semantics depend on local time/frequency position rather than translation-invariant object layout. *(p.4, p.7)*
- Trains from scratch on AudioSet rather than relying on ImageNet, and reports state-of-the-art results across AudioSet, ESC-50, Speech Commands, and VoxCeleb speaker identification tasks. *(p.5, p.8-p.10)*
- Provides negative evidence that an extra contrastive objective does not improve the reconstruction-only Audio-MAE objective. *(p.19-p.20)*

## Methodology
Audio is converted to mel spectrograms, divided into non-overlapping regular patches, flattened, linearly projected, and given fixed sinusoidal positional embeddings. During pretraining, a large subset of patches is masked; only non-masked patch embeddings are passed through a Transformer encoder, reducing sequence length and quadratic attention cost. *(p.3-p.4)* The decoder receives encoded visible patches plus trainable mask tokens, restores original time-frequency order with fixed sinusoidal decoder positional embeddings, and predicts spectrogram values through a linear head. Reconstruction loss is computed only over unknown/masked patches. *(p.2, p.4)*

The audio-specific decoder design uses local-window attention. Shifted local attention shifts windows by 50% between consecutive decoder layers, cyclically shifting the spectrogram to handle margins. The hybrid variant uses local attention in all but the last few decoder layers and global attention near the reconstruction head to mix cross-window information. The paper uses no pooling or hierarchy in the decoder. *(p.4)*

For downstream classification, the decoder is discarded and the encoder is fine-tuned. Unlike SpecAug, which zeroes masked patches, Audio-MAE during fine-tuning removes a portion of real-valued patches before the encoder, reducing computation and regularizing with a limited spectrogram view. The encoder output is average-pooled and fed to a linear classifier. *(p.4-p.5)*

## Key Equations / Statistical Models

$$
L_c = -\frac{1}{N}\sum_{i=1}^{N}\log\frac{e^{c_i^T x_i}}{\sum_{j=1}^{N} e^{c_i^T x_j}}
$$

Where `x_i` is the value of the `i`-th masked spectrogram patch, `c_i` is the contextualized embedding for that masked position after a separate decoder head, and `N` is the number of masked patches in the instance. This was tested as an additional contrastive objective and did not help. *(p.19)*

$$
L_r = \frac{1}{N}\sum_{i=1}^{N}(\hat{x}_i - x_i)^2
$$

Where `\hat{x}_i` is the decoder reconstruction of the `i`-th masked patch and `x_i` is the original masked patch. Reconstruction alone is the default and best-performing objective. *(p.19-p.20)*

## Parameters

| Name | Symbol | Units | Default | Range | Page | Notes |
|------|--------|-------|---------|-------|------|-------|
| Pretraining masking ratio | `p` | fraction | 0.8 | 0.3-0.9 in ablation | p.3, p.6 | Random unstructured masking is best for pretraining. |
| Fine-tuning masking ratio | - | fraction | 0.3 time + 0.3 frequency | 0.0-0.5 in ablation | p.5-p.6 | Structured time+frequency masking is best for fine-tuning. |
| Visible patches at 80% mask | - | patches | 102 | 102 of 512 | p.19 | 10-second AudioSet clip with 64 x 8 patch grid. |
| Encoder backbone | - | layers/params | ViT-B, 12 layers, 86M params | ViT-S 22M; ViT-L 304M | p.4, p.7 | ViT-B is default; ViT-L improves mAP modestly at much higher cost. |
| Decoder depth | - | layers | 16 | 2, 8, 16 | p.5, p.7 | 16-layer local decoder gives best AS-2M mAP. |
| Decoder width | - | embedding dim | 512 | 256, 512, 768 | p.7 | 512 is best tradeoff; 768 does not improve mAP. |
| Patch size | - | spectrogram bins | 16 x 16 | 16 x 16, 16 x 10, 32 x 16, 16 x 32 | p.5, p.7 | Non-overlapping 16 x 16 is default. |
| Patch stride | - | spectrogram bins | 16 x 16 | 16 x 16, 10 x 10, 16 x 16 | p.5, p.7 | Overlap increases FLOPs without improving mAP. |
| Spectrogram window | - | ms | 25 | - | p.5 | Hanning window. |
| Spectrogram hop | - | ms | 10 | - | p.5 | 128 Kaldi-compatible mel-frequency bands. |
| Sampling rate | - | Hz | 16,000 | - | p.5, p.17 | Mono-channel preprocessing. |
| AudioSet input shape | - | bins | 1 x 1024 x 128 | - | p.5, p.17 | 10-second clips. |
| ESC-50 input shape | - | bins | 1 x 512 x 128 | - | p.17 | 5-second clips. |
| SPC-1 input shape | - | bins | 1 x 128 x 128 | - | p.17 | 1-second clips. |
| SID input shape | - | bins | 1 x 1024 x 128 | - | p.17 | 10-second clips. |
| Pretraining epochs | - | epochs | 32 | 8, 16, 24, 32, 40 in ablation | p.5, p.7, p.17 | Saturates after about 24 epochs; 32 is default. |
| Pretraining batch size | - | clips | 512 | - | p.5, p.17 | Distributed over 64 V100 GPUs. |
| Pretraining learning rate | - | - | 0.0002 | - | p.5, p.17 | AdamW, cosine schedule. |
| Fine-tuning AS-2M epochs | - | epochs | 100 | - | p.6, p.17-p.18 | Samples 200K instances per epoch, about 10 full epochs total. |
| Fine-tuning AS-2M weighted sample size | - | clips/epoch | 200,000 | - | p.17-p.18 | Weighted by inverse label frequency. |
| Weight decay | - | - | 0.0001 | - | p.17 | AdamW across pretraining and fine-tuning. |
| Adam betas | `beta_1`, `beta_2` | - | 0.9, 0.95 | - | p.17 | Optimizer momentum. |
| Minimum learning rate | - | - | 0.000001 | - | p.17 | Half-cycle cosine decay. |
| Drop path | - | - | 0.0 PT; 0.1 FT | 0.0-0.1 | p.17 | Fine-tuning uses 0.1. |
| Mixup | - | - | 0.0 PT; 0.5 AS/ESC/SPC | 0.0-0.5 | p.17 | SID uses 0.0. |
| Dataset mean normalization | - | - | -4.268 AS; -6.627 ESC; -6.846 SPC-2; -6.702 SPC-1; -6.370 SID | - | p.17 | Dataset-specific mean estimated from train split. |
| Dataset std normalization | - | - | 4.569 AS; 5.359 ESC; 5.565 SPC-2; 5.448 SPC-1; 3.074 SID | - | p.17 | Dataset-specific std estimated from train split. |
| Weighted sampling epsilon | `epsilon` | - | 0.01 | - | p.18 | Avoids underflow in majority classes. |
| Packet loss concealment simulated loss | - | percent | 25 | - | p.19 | Qualitative generative case study. |

## Effect Sizes / Key Quantitative Results

| Outcome | Measure | Value | CI | p | Population/Context | Page |
|---------|---------|-------|----|---|--------------------|------|
| AS-2M benchmark | mAP | 47.3 +/- 0.11 | - | - | Audio-MAE local, ViT-B, AudioSet SSL | p.8 |
| AS-20K benchmark | mAP | 37.0 +/- 0.11 | - | - | Audio-MAE local, ViT-B, AudioSet SSL | p.8 |
| ESC-50 benchmark | accuracy % | 94.1 +/- 0.10 | - | - | Audio-MAE local | p.8 |
| SPC-2 benchmark | accuracy % | 98.3 +/- 0.06 | - | - | Audio-MAE local | p.8 |
| SPC-1 benchmark | accuracy % | 96.9 +/- 0.00 | - | - | Audio-MAE local | p.8 |
| VoxCeleb SID benchmark | accuracy % | 94.8 +/- 0.11 | - | - | Audio-MAE local | p.8 |
| ESC-50 with extra supervised AS-2M pretraining | accuracy % | 97.4 | - | - | Audio-MAE local, AS-SSL + AS-SL | p.18 |
| Reconstruction-only objective | AS-20K / AS-2M | 37.1 / 47.3 | - | - | Default `L_r` | p.20 |
| Contrastive-only objective | AS-20K / AS-2M | 36.4 / 46.6 | - | - | `L_c` only | p.20 |
| Contrastive plus reconstruction | AS-20K / AS-2M | 36.8 / 46.8 | - | - | `L_r + alpha L_c`, best alpha 0.2 | p.19-p.20 |

## Methods & Implementation Details
- Convert raw waveform to mono 16 kHz audio, then compute 128-bin mel spectrograms using a 25 ms Hanning window and 10 ms hop. *(p.5, p.17)*
- Use 10-second AudioSet clips, 5-second ESC clips, 1-second Speech Commands clips, and 10-second VoxCeleb SID clips; pad or trim per dataset. *(p.5, p.17)*
- Use convolutional patch embedding with 16 x 16 kernel and stride in both time and frequency to avoid patch overlap. *(p.5-p.7)*
- Use vanilla 12-layer ViT-B as default encoder; encoder sees only non-masked patches, giving 20% visible sequence length under 80% pretraining masking. *(p.4)*
- Use 16-layer Transformer decoder with shifted local attention by default; local windows are shifted 50% between consecutive decoder layers. *(p.4, p.7)*
- Pretrain on AudioSet-2M for 32 epochs, batch size 512, learning rate 0.0002, 64 V100 GPUs, about 36 hours. *(p.5, p.17)*
- Use random starting time, cyclic 10 ms rolling, and random magnitude jitter up to +/-6 dB during pretraining; no natural audio spectrogram augmentations are used by default because strong augmentations did not help. *(p.5, p.17)*
- Fine-tune AS-2M for 100 epochs with 200K weighted samples per epoch; fine-tuning takes about 12 hours on 64 GPUs. *(p.5-p.6, p.18)*
- Weighted sampling for AS-2M samples label pools inversely proportional to label frequency with class weight `1000/(count + epsilon)` and `epsilon = 0.01`. *(p.18)*
- Use BCE loss for multi-label datasets and mixup-enabled settings; use CE for ESC and SID. *(p.17)*
- Estimate dataset-specific mean and standard deviation on each target training split to avoid pretrain/fine-tune normalization mismatch. *(p.18)*
- For visual reconstruction, use ViT-L encoder and 16-layer local decoder; invert mel spectrograms with Griffin-Lim, which can introduce phase-estimation artifacts. *(p.9, p.15)*

## Figures of Interest
- **Fig. 1 (p.2):** Audio-MAE pipeline: spectrogram to patches, 80% masking, visible-patch encoder, mask-token decoder, MSE on masked portions.
- **Fig. 2 (p.3):** Masking patterns over mel spectrograms: unstructured, time, frequency, and time+frequency.
- **Fig. 3 (p.4):** Shifted local windows in decoder layers `L` and `L+1`.
- **Fig. 4 (p.6):** Masking ablation; high random mask best for pretraining, low structured mask best for fine-tuning.
- **Fig. 5 (p.7):** Local decoder reconstructs harmonics and context better than global attention in qualitative spectrogram examples.
- **Fig. 6 (p.9):** Reconstruction visualizations for speech, music, event, and other AudioSet examples at 70% masking.
- **Fig. 7 (p.16):** Additional reconstruction examples at 70% and 80% masking, showing music/event easier than speech.
- **Fig. 8 (p.19):** Packet loss concealment case study with 25% simulated packet loss and Audio-MAE restoration.

## Results Summary
Audio-MAE local attention is the strongest version on most tasks: 37.0 AS-20K mAP, 47.3 AS-2M mAP, 94.1% ESC-50, 98.3% SPC-2, and 94.8% SID. It outperforms prior audio-only SSL baselines and several ImageNet-pretrained transformer audio models without using external non-audio labels. *(p.8-p.10)* ImageNet initialization does not help after Audio-MAE pretraining and can degrade smaller-data downstream accuracy, supporting the paper's claim that audio-only from-scratch pretraining is preferable. *(p.7-p.8)* More pretraining data and longer pretraining help up to saturation, and local decoder attention is a useful audio-specific modification. *(p.6-p.7)*

## Limitations
The authors identify data scale, short 10-second AudioSet clips, AudioSet class imbalance and limited coverage beyond 527 classes, and transformer cost on lengthy/high-dimensional audio as direct limitations. They argue AudioSet is about two orders of magnitude smaller than the corpora used in large language-model pretraining, so larger audio corpora could improve results. *(p.20)*

## Arguments Against Prior Work
- ImageNet-pretrained audio transformers can transfer visual label bias and may not match spectrogram structure; Audio-MAE from-scratch audio-only pretraining avoids cross-modality bias. *(p.1-p.3, p.8)*
- Prior audio SSL methods such as SS-AST encode full masked and non-masked segments and often combine contrastive and reconstruction objectives, while Audio-MAE discards masked patches before the encoder and finds reconstruction alone sufficient. *(p.3-p.4, p.19-p.20)*
- Global decoder attention from image MAE is less appropriate for spectrograms because local time/frequency arrangement directly changes sound semantics. *(p.4, p.7)*

## Design Rationale
- High masking works because audio spectrograms are continuous and redundant, so a small visible subset can force global contextual representations while reducing encoder compute. *(p.3-p.6)*
- Random unstructured masking is preferred in task-agnostic pretraining because structured time/frequency masking can become too hard at high ratios and hurts self-supervised representation learning. *(p.6)*
- Structured time+frequency masking is preferred in fine-tuning because lower mask ratios regularize task-specific learning and reduce compute. *(p.6)*
- Local decoder attention is used because harmonics, formants, and friction/noise components are locally correlated; exact position matters for audio semantics in a way it often does not for object-centric image patches. *(p.4, p.7)*
- Non-overlapping 16 x 16 patches are retained because overlap leaks information into masked patches and increases FLOPs without mAP gain. *(p.6-p.7)*

## Testable Properties
- A faithful implementation should discard masked patches before the encoder during pretraining, not feed zeroed patches through the encoder. *(p.2-p.4)*
- With 10-second AudioSet inputs shaped 1 x 1024 x 128 and 16 x 16 patches, the patch grid has 64 x 8 = 512 patches; under 80% masking, 102 visible patches remain. *(p.9, p.19)*
- Reconstruction loss should be computed only over masked patches and should be sufficient without an auxiliary contrastive objective. *(p.4, p.19-p.20)*
- Local shifted decoder attention should match or outperform global decoder attention on AS-20K, AS-2M, ESC-50, SPC-2, and SID in the reported setup. *(p.7)*
- Increasing pretraining data from 1% to 100% of AS-2M should monotonically improve mAP in the ablation pattern. *(p.7)*
- ImageNet initialization should not be required for the main Audio-MAE result and may degrade AS-20K/AS-2M after SSL pretraining. *(p.7-p.8)*

## Relevance to Project
For audioprint, Audio-MAE is not an exact fingerprinting system, but it is a strong blueprint for self-supervised spectrogram encoders that could produce robust semantic or perceptual embeddings for reranking, candidate filtering, or learned robustness tests. The most directly reusable pieces are high-ratio masked spectrogram pretraining, local decoder attention, non-overlapping patch choices, dataset-specific normalization, and the negative result against adding contrastive objectives when reconstruction already trains useful audio representations.

## Collection Cross-References

### Already in Collection
- [Audio Set: An Ontology and Human-Labeled Dataset for Audio Events](../Gemmeke_2017_AudioSetOntologyHuman-labeled/notes.md) - cited as the AudioSet pretraining/evaluation substrate and the source of the 527-class weak-label benchmark used throughout Audio-MAE.
- [PANNs: Large-Scale Pretrained Audio Neural Networks for Audio Pattern Recognition](../Kong_2019_PANNsLarge-ScalePretrainedAudio/notes.md) - cited as a no-transformer/pretrained CNN baseline in the comparison table and as an AudioSet-pretrained representation family.

### New Leads (Not Yet in Collection)
- Gong et al. (2021) - "AST: audio spectrogram transformer" - direct ImageNet-pretrained transformer baseline for spectrogram patches.
- Gong et al. (2021) - "SSAST: Self-supervised audio spectrogram transformer" - closest self-supervised spectrogram transformer baseline before Audio-MAE.
- Baade et al. (2022) - "MAE-AST: Masked autoencoding audio spectrogram transformer" - concurrent masked spectrogram autoencoding work.
- Chong et al. (2022) - "Masked spectrogram prediction for self-supervised audio pre-training" - concurrent masked spectrogram pretraining method.
- Koutini et al. (2021) - "Efficient training of audio transformers with patchout" - efficient audio transformer training baseline relevant to masked/patch dropping designs.

### Cited By (in Collection)
- [BEATs: Audio Pre-Training with Acoustic Tokenizers](../Chen_2022_BEATsAudioPre-TrainingAcoustic/notes.md) - cites Audio-MAE as a reconstruction-based masked audio modeling baseline and argues BEATs' semantic discrete-label objective outperforms reconstruction targets.

### Conceptual Links (not citation-based)
- [BEATs: Audio Pre-Training with Acoustic Tokenizers](../Chen_2022_BEATsAudioPre-TrainingAcoustic/notes.md) - direct methodological tension: Audio-MAE shows reconstruction-only masked spectrogram modeling works well, while BEATs argues self-distilled semantic acoustic tokens are stronger pretraining targets for audio understanding.
- [BYOL for Audio: Self-Supervised Learning for General-Purpose Audio Representation](../Niizumi_2021_BYOLAudioSelf-SupervisedLearning/notes.md) - also trains general-purpose audio representations without labels, but uses non-contrastive two-view agreement and augmentation design rather than masked reconstruction.
- [Contrastive Learning of General-Purpose Audio Representations](../Saeed_2020_ContrastiveLearningGeneral-PurposeAudio/notes.md) - contrasts with Audio-MAE's negative result for extra contrastive objectives; COLA relies on contrastive same-recording/different-recording pairs while Audio-MAE finds masked reconstruction alone sufficient.
- [CLAP: Learning Audio Concepts From Natural Language Supervision](../Elizalde_2022_CLAPLearningAudioConcepts/notes.md) - complementary semantic embedding route: CLAP aligns audio to language, while Audio-MAE learns audio-only spectrogram representations without text or labels.

## Open Questions
- [ ] Does Audio-MAE preserve enough fine timing to support exact or near-exact audio fingerprint retrieval, or is it mainly useful as a semantic layer?
- [ ] Would local decoder pretraining improve a downstream metric-learning fingerprint model if the decoder is discarded before retrieval training?
- [ ] How much longer-context audio is needed before the short AudioSet-clip limitation becomes material for fingerprinting or cover-song matching?
- [ ] Can the packet-loss reconstruction behavior be converted into robustness against missing or corrupted spectrogram landmarks?

## Related Work Worth Reading
- He et al. 2021, Masked Autoencoders are Scalable Vision Learners: direct architectural template. *(p.10)*
- Gong et al. 2021, AST: main ImageNet-pretrained audio transformer baseline. *(p.10)*
- Gong et al. 2021, SS-AST: closest audio SSL benchmark. *(p.11)*
- Baade et al. 2022, MAE-AST: concurrent masked audio spectrogram transformer. *(p.12)*
- Chen et al. 2021, BEiT: masked image token prediction inspiration. *(p.11)*
- Griffin and Lim 1984: waveform reconstruction used for qualitative Audio-MAE outputs. *(p.13)*
