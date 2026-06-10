---
title: "CDPAM: Contrastive Learning for Perceptual Audio Similarity"
authors: "Pranay Manocha, Zeyu Jin, Richard Zhang, Adam Finkelstein"
year: 2021
venue: "ICASSP 2021"
doi_url: "https://doi.org/10.1109/ICASSP39728.2021.9413711"
pages: 5
arxiv_id: "2102.05109"
---

# CDPAM: Contrastive Learning for Perceptual Audio Similarity

## Extraction Provenance
Read from local page images `pngs/page-000.png` through `pngs/page-004.png` on 2026-06-10. No PDF text extraction was used as the basis for these notes.

## One-Sentence Summary
CDPAM extends a human-judgment-trained deep perceptual audio metric with contrastive self-supervision, multi-dimensional acoustic/content representations, and triplet fine-tuning so it correlates with human similarity judgments across broader audio perturbations and can serve as a differentiable loss. *(p.1)*

## Problem Addressed
Deep speech and audio systems need automatic differentiable perceptual metrics for loss functions, but handcrafted metrics such as PESQ and ViSQOL are rule-based, non-differentiable, or fail on small perturbations, while DPAM requires many human annotations and generalizes poorly outside its just-noticeable-difference training range. *(p.1)* CDPAM targets robust perceptual similarity across content differences, recording environments, speech synthesis artifacts, denoising, dereverberation, voice conversion, and other perturbations. *(p.1-p.4)*

## Key Contributions
- Combines contrastive learning, multi-dimensional representation learning, and triplet learning to improve a perceptual audio similarity metric from limited human labels. *(p.1)*
- Separates learned representations into acoustic embeddings and content embeddings, allowing the metric to model acoustic similarity while reducing sensitivity to irrelevant content changes. *(p.2)*
- Uses self-supervised synthetic augmentations, a 55K-pair JND dataset, and a newly collected about-30K-pair triplet-comparison dataset. *(p.2)*
- Reports higher Spearman correlations than DPAM and conventional metrics across most MOS datasets in Table 1, plus higher 2AFC accuracy than DPAM and conventional metrics in Table 2. *(p.3)*
- Shows CDPAM can be used as an added loss for MelGAN waveform generation and DEMUCS speech enhancement, improving subjective and objective evaluation. *(p.4)*

## Study Design
- **Type:** Metric-learning and benchmark evaluation with subjective human judgments, MOS datasets, triplet comparisons, ablations, and downstream model training. *(p.1-p.4)*
- **Population:** Public and collected audio datasets: JND human judgments around 55K pairs, fine-tuning triplet dataset around 30K paired examples, self-supervised pretraining around 100K examples, nine evaluation datasets, VCTK/DNS for speech enhancement, LJ/DAPS/VCTK for waveform generation. *(p.2-p.4)*
- **Intervention(s):** CDPAM training pipeline with contrastive encoder pretraining, loss-net training on JND data, and triplet fine-tuning. *(p.2)*
- **Comparator(s):** MSE, PESQ, ViSQOL, DPAM, self-supervised ablations, triplet-only self-supervision, contrastive-only self-supervision, no-content-dimension variant, DEMUCS baseline. *(p.3-p.4)*
- **Primary endpoint(s):** Spearman rank correlation with MOS, 2AFC accuracy, ablation metrics for common area/monotonicity/Spearman correlation. *(p.3)*
- **Secondary endpoint(s):** Downstream preference/MOS for MelGAN and PESQ/STOI/CSIG/CBAK/COVL/MOS for DEMUCS speech enhancement. *(p.4)*
- **Follow-up:** Not applicable.

## Methodology
Training has three stages. First, an audio encoder is pretrained with a contrastive objective over augmented audio, producing separate content and acoustic embeddings that are passed through a projection network. *(p.2)* Second, a loss-net is trained on JND data: it takes acoustic embeddings from two audio inputs, outputs a distance `d_sigma`, and uses a classification head with cross-entropy loss to predict whether the human judgment says the recordings are exactly the same or different. *(p.2)* Third, the loss-net is fine-tuned on the collected triplet-comparison dataset using a margin-ranking loss so a reference is closer to the human-preferred sample. *(p.2)*

The pretraining objective follows SimCLR: two augmented versions of the same audio are positives, unrelated audio in the batch forms negatives, and cosine distance measures similarity. *(p.2)* Multi-dimensional learning forces the encoder to emit acoustic and content components separately: acoustic embeddings use same content with different perturbation parameters, while content embeddings use different content with the same perturbation parameters. *(p.2)* CDPAM then uses the learned acoustic embedding distance as the differentiable metric. *(p.2)*

## Key Equations / Statistical Models

The paper names NT-Xent / normalized temperature-scaled cross-entropy as the pretraining loss and says it maps two augmented versions of an audio clip to high similarity while pushing all other examples in the batch to low similarity. It does not print the full formula in the main paper, but identifies it as the SimCLR/Chen et al. loss and uses cosine distance for similarity. *(p.2)*

The loss-net outputs a distance `d_sigma` from acoustic embeddings and trains a classification head with cross-entropy on same/different JND labels. *(p.2)* The final triplet fine-tuning uses `MarginRankingLoss` with margin 0.1, comparing a reference `x` against a closer/farther pair according to human triplet judgments. *(p.2)*

## Parameters

| Name | Symbol | Units | Default | Range | Page | Notes |
|------|--------|-------|---------|-------|------|-------|
| Encoder depth | - | layers | 16 | - | p.2 | CNN encoder. |
| Encoder kernel size | - | samples/frames | 15 x 1 | - | p.2 | Downsampled by half every fourth layer. |
| Encoder output embedding | - | dimensions | 1024 | - | p.2 | Global average pooled, split into acoustic and content components. |
| Projection embedding size | - | dimensions | 256 | - | p.2 | Projection network output. |
| Acoustic/content split | - | dimensions | 512 / 512 | - | p.2 | 1024-dimensional encoder output equally split. |
| Contrastive optimizer | - | - | Adam | - | p.2 | Used for encoder pretraining. |
| Contrastive batch size | - | examples | 16 | - | p.2 | Pretraining stage. |
| Contrastive learning rate | - | - | 1e-4 | - | p.2 | Pretraining stage. |
| Contrastive epochs | - | epochs | 250 | - | p.2 | Pretraining stage. |
| JND dataset size | - | pairs | about 55K | - | p.2 | Human subjective same/different judgments. |
| Fine-tuning triplet dataset size | - | paired examples | about 30K | - | p.2 | Crowd-sourced triplet comparisons. |
| Loss-net depth | - | layers | 4 | - | p.2 | Fully connected network. |
| Loss-net learning rate | - | - | 1e-4 | - | p.2 | Adam optimizer. |
| Loss-net epochs | - | epochs | 250 | - | p.2 | JND stage. |
| Triplet fine-tune margin | - | dimensionless | 0.1 | - | p.2 | MarginRankingLoss. |
| Triplet fine-tune learning rate | - | - | 1e-4 | - | p.2 | Adam optimizer. |
| Triplet fine-tune epochs | - | epochs | 100 | - | p.2 | Final stage. |
| Delay augmentation | - | seconds | 0.25 | - | p.2 | Random silence at beginning or end for shift invariance. |
| Gain augmentation | - | dB | - | -20 to 0 | p.2 | Random training gain for amplitude invariance. |
| Acoustic perturbation groups | `K` | groups | 10 | - | p.4 | Used for top-K retrieval precision of acoustic clustering. |
| Files per perturbation group | - | files | 100 | - | p.4 | Used for clustered acoustic-space analysis. |
| Top-K clustered retrieval | `K` | neighbors | 10, 20 | - | p.4 | CDPAM gets mean precision 0.92 and 0.87. |
| MelGAN training iterations | - | iterations | about 2 million | - | p.4 | Existing models plus CDPAM added as loss. |
| MelGAN evaluation recordings | - | clips | 500 | - | p.4 | Unseen audio recordings. |
| MelGAN raters per pair | - | subjects | 6 | - | p.4 | AMT A/B preference, majority vote. |
| DEMUCS test clips | - | clips | 500 | - | p.4 | Random VCTK test clips. |
| AMT MOS scale | - | rating | 1 to 5 | 1=Bad, 5=Excellent | p.4 | About 1200 ratings per method. |

## Effect Sizes / Key Quantitative Results

| Outcome | Measure | Value | CI | p | Population/Context | Page |
|---------|---------|-------|----|---|--------------------|------|
| VoCo correlation | Spearman correlation | CDPAM 0.73 vs DPAM 0.71 | - | - | Table 1 MOS tests | p.3 |
| FFTnet correlation | Spearman correlation | CDPAM 0.68 vs DPAM 0.63 | - | - | Table 1 MOS tests | p.3 |
| BWE correlation | Spearman correlation | CDPAM 0.65 vs DPAM 0.61 | - | - | Table 1 MOS tests | p.3 |
| Dereverb correlation | Spearman correlation | CDPAM 0.93 vs DPAM 0.45 | - | - | Table 1 MOS tests | p.3 |
| HiFi-GAN correlation | Spearman correlation | CDPAM 0.68 vs DPAM 0.30, PESQ 0.70 | - | - | Table 1 MOS tests | p.3 |
| PEASS correlation | Spearman correlation | CDPAM 0.74 vs DPAM 0.63 | - | - | Table 1 MOS tests | p.3 |
| Voice conversion correlation | Spearman correlation | CDPAM 0.61 vs DPAM 0.45 | - | - | Table 1 MOS tests | p.3 |
| Noizeus correlation | Spearman correlation | CDPAM 0.71 vs DPAM 0.10 | - | - | Table 1 MOS tests | p.3 |
| FFTnet 2AFC | Accuracy | CDPAM 88.5 vs DPAM 61.5 | - | - | Table 2 | p.3 |
| BWE 2AFC | Accuracy | CDPAM 75.9 vs DPAM 87.7 | - | - | Table 2; DPAM better on BWE | p.3 |
| HiFiGAN 2AFC | Accuracy | CDPAM 96.5 vs DPAM 93.2 | - | - | Table 2 | p.3 |
| Simulated 2AFC | Accuracy | CDPAM 87.7 vs DPAM 71.8 | - | - | Table 2 | p.3 |
| Acoustic clustering | Mean precision | `MP^k=10 = 0.92`, `MP^k=20 = 0.87` | - | - | 10 acoustic perturbation groups, 100 files each | p.4 |
| MelGAN pairwise preference | Percent preferred | Single speaker 74% vs 26%, cross speaker 92% vs 8% | - | p < 1e-4 | CDPAM-enhanced MelGAN vs baseline | p.4 |
| DEMUCS+CDPAM MOS | MOS | 3.86 vs 3.73 baseline | - | - | VCTK/DNS enhancement | p.4 |
| Finetune CDPAM MOS | MOS | 4.07 vs 3.73 baseline | - | - | VCTK/DNS enhancement | p.4 |
| Clean MOS reference | MOS | 4.33 | - | - | Fig. 2b | p.4 |

## Methods & Implementation Details
- Figure 1(a) pretrains an encoder by applying data augmentations, passing paired audio through the encoder and projection network, then maximizing similarity for related embeddings and minimizing similarity for negatives. *(p.2)*
- Figure 1(b) trains a loss-net on JND data using acoustic embeddings and a classification head with cross-entropy. *(p.2)*
- Figure 1(c) fine-tunes the loss-net with triplet ranking over a reference `x`, a negative/farther example, and a positive/closer example. *(p.2)*
- The self-supervised dataset has about 100K examples; augmentations create pairs `x_i` and `x_j`, each passed through encoder and projection to representations `z_i` and `z_j`. *(p.2)*
- JND perturbations include additive linear background noise, reverberation, coding/compression, equalization, and miscellaneous noises such as pops and dropouts. *(p.2)*
- The fine-tuning dataset follows the same perturbation framework as DPAM but collects triplet comparisons asking which of two sounds is closer to a reference. *(p.1-p.2)*
- The subjective validation computes correlation between model-predicted distance and publicly available MOS using Spearman rank order correlation per speaker when speaker scores exist. *(p.3)*
- 2AFC validation presents one reference recording and two test recordings, asks which sounds more similar to the reference, and evaluates roughly 10 listeners per triplet. *(p.3)*
- The ablation metrics are robustness to content variations, monotonicity with increasing perturbation levels, and correlation with subjective ratings. *(p.3-p.4)*
- Robustness to content variations is measured by common area between normalized distributions for same acoustic perturbation/different content versus different perturbation/content; lower common area is better. *(p.3)*
- Monotonicity is assessed on datasets with different audio content and increasing noise perturbation levels, correlating metric distance with perturbation levels. *(p.4)*
- Speech enhancement evaluation adds CDPAM to DEMUCS in two variants: training from scratch with L1, multi-resolution STFT, and CDPAM losses; or fine-tuning an L1 + multi-resolution STFT model on CDPAM. *(p.4)*

## Figures of Interest
- **Fig. 1 (p.2):** Three-stage training architecture: contrastive encoder pretraining, JND loss-net training, and triplet-ranking fine-tuning.
- **Table 1 (p.3):** Spearman correlations across MOS tests; CDPAM is usually highest, with exceptions such as PESQ on HiFi-GAN.
- **Table 2 (p.3):** 2AFC accuracies; CDPAM is strongest on FFTnet, HiFiGAN, and simulated data, while DPAM is strongest on BWE.
- **Table 3 (p.3):** Ablations showing common area, monotonicity, and correlations; full `+JND+fine-tune` has best or tied-best common area, monotonicity, VoCo, and FFTnet.
- **Fig. 2 (p.4):** Subjective waveform/enhancement tests: CDPAM-enhanced MelGAN is preferred, and denoising MOS improves from noisy/baseline through CDPAM fine-tuning.
- **Table 4 (p.4):** DEMUCS enhancement metrics with noisy, baseline, DEMUCS+CDPAM, and Finetune CDPAM rows.

## Results Summary
CDPAM correlates better than DPAM on most MOS datasets and is especially stronger for large perturbations such as dereverberation and Noizeus, while DPAM remains competitive or stronger near JND-style subtle BWE pairwise comparisons. *(p.3)* The authors interpret this as a tradeoff: conventional metrics often capture large differences better than subtle ones, DPAM is tuned for near-JND differences, and CDPAM generalizes across a wider range. *(p.3)* The ablations show that contrastive learning and multi-dimensional representation learning both matter; self-supervised learning alone already obtains useful perceptual signal, and adding JND plus triplet fine-tuning improves generalization. *(p.3-p.4)* In downstream tasks, CDPAM improves MelGAN preference judgments and DEMUCS denoising MOS, supporting use as a differentiable optimization objective. *(p.4)*

## Limitations
CDPAM focuses on acoustic similarity and the authors explicitly note a future extension toward content similarity and more general semantic similarity beyond low-level acoustic perturbations. *(p.4)* Higher objective enhancement scores do not necessarily guarantee higher MOS, which motivates perceptual metrics but also shows objective metrics remain imperfect proxies. *(p.4)* DPAM can outperform CDPAM on BWE 2AFC, suggesting CDPAM is not uniformly superior for all near-JND/subtle pairwise ordering tasks. *(p.3)* The paper reports main architecture and hyperparameters but leaves many lower-level augmentation and loss-net implementation details to code or cited prior work. *(p.2-p.4)*

## Arguments Against Prior Work
- PESQ and ViSQOL are useful but sensitive to perceptually invariant transformations, too narrow in focus, or non-differentiable, making them poor direct objectives for deep learning. *(p.1)*
- Existing proxy models for PESQ can be unstable and may fail to generalize to unseen perturbations. *(p.1)*
- DPAM learns from human judgments and correlates well near JND, but its dataset is limited, costly to acquire, and likely less robust to large perturbations. *(p.1)*
- Conventional metrics can perform better for large distances but often fail to correlate well with human perception on subtle differences. *(p.3)*

## Design Rationale
- Contrastive learning supplies unlimited synthetic positive/negative structure from augmentations, reducing dependence on costly human labels. *(p.1-p.2)*
- Multi-dimensional representation learning separates content and acoustic variation so acoustic similarity can generalize across unseen speakers/content. *(p.1-p.2)*
- Triplet comparisons directly ask humans which candidate is closer to a reference, aligning the final metric with relative perceptual similarity rather than only binary same/different JND labels. *(p.1-p.2)*
- Random silence and gain augmentation impose shift and amplitude invariance, which are important if the same perceptual content arrives with small timing or loudness changes. *(p.2)*
- Using CDPAM as a training loss tests whether the metric is not only correlated with judgments but also usable for differentiable optimization. *(p.4)*

## Testable Properties
- A CDPAM implementation should split the 1024-dimensional encoder output into acoustic and content embeddings before projection/loss-net use. *(p.2)*
- The contrastive pretraining stage should use Adam, batch size 16, learning rate `1e-4`, and 250 epochs under the reported setup. *(p.2)*
- Loss-net JND training should use a 4-layer fully connected network, Adam learning rate `1e-4`, and 250 epochs. *(p.2)*
- Triplet fine-tuning should use margin ranking with margin 0.1, Adam learning rate `1e-4`, and 100 epochs. *(p.2)*
- CDPAM should outperform DPAM on dereverberation and Noizeus Spearman correlations by large margins under the paper's MOS evaluation. *(p.3)*
- CDPAM may underperform DPAM on BWE 2AFC despite outperforming on many other datasets; reproductions should preserve this exception rather than expecting uniform dominance. *(p.3)*
- Adding CDPAM to DEMUCS should improve subjective MOS from the baseline 3.73 toward 3.86 for direct addition and 4.07 for fine-tuning under the paper's setting. *(p.4)*

## Relevance to Project
CDPAM is less directly a fingerprinting system than the Chang paper, but it is useful for judging perceptual audio similarity and building robust augmentation/evaluation losses. It could help evaluate whether two fingerprint candidates are perceptually close, choose augmentation severity, or train embeddings that separate acoustic conditions from content when exact identity is not the only objective.

## Open Questions
- [ ] Can CDPAM-like acoustic/content factorization improve audio fingerprint robustness without hurting exact identity matching? *(p.2-p.4)*
- [ ] Which of the private or code-level augmentation details are necessary to reproduce the reported correlations? *(p.2)*
- [ ] How well does CDPAM behave on music and environmental audio beyond the speech-heavy evaluation tasks? *(p.1-p.4)*
- [ ] Can the metric be adapted for retrieval ranking without overemphasizing perceptual similarity where exact-source identity is required? *(p.4)*

## Related Work Worth Reading
- Manocha et al. 2020 DPAM: direct predecessor and main JND metric. *(p.5)*
- Chen et al. 2020 SimCLR: contrastive pretraining recipe. *(p.5)*
- PESQ and ViSQOL papers for conventional metric baselines. *(p.5)*
- Lee et al. 2020, Hung et al. 2018, Chou et al. 2018, and Chen et al. 2019 for disentangled/multi-dimensional audio representation learning. *(p.2, p.5)* -> NOW IN COLLECTION: [Disentangled Multidimensional Metric Learning for Music Similarity](../Lee_2020_DisentangledMultidimensionalMetricLearning/notes.md)
- DEMUCS, MelGAN, HiFi-GAN, FFTNet, and BWE references for downstream synthesis/enhancement evaluations. *(p.4-p.5)*

## Collection Cross-References

### Already in Collection
- (none found)

### New Leads (Not Yet in Collection)
- Manocha et al. (2020) - "A differentiable perceptual audio metric learned from just noticeable differences" - DPAM predecessor and JND metric/dataset foundation.
- Chen et al. (2020) - "A simple framework for contrastive learning of visual representations" - SimCLR objective used for contrastive pretraining.
- Defossez et al. (2020) - "Real time speech enhancement in the waveform domain" - DEMUCS downstream enhancement baseline and application target.
- Kumar et al. (2019) - "Melgan: Generative adversarial networks for conditional waveform synthesis" - waveform-generation downstream application.
- Rix et al. (2001) and Hines et al. (2015) - PESQ and ViSQOL conventional perceptual metric baselines.

### Now in Collection (previously listed as leads)
- [Disentangled Multidimensional Metric Learning for Music Similarity](../Lee_2020_DisentangledMultidimensionalMetricLearning/notes.md) - Provides the multi-dimensional music metric-learning precedent CDPAM cites: fixed masked subspaces separate genre, mood, instrumentation, and tempo in one audio embedding, whereas CDPAM separates acoustic/content factors for perceptual audio similarity.

### Supersedes or Recontextualizes
- (none)

### Cited By (in Collection)
- (none found)

### Conceptual Links (not citation-based)
- [Neural Audio Fingerprint for High-Specific Audio Retrieval Based on Contrastive Learning](../Chang_2020_NeuralAudioFingerprintHigh-specific/notes.md) - Moderate connection: both papers use contrastive learning and augmentation to produce robust audio embeddings, but CDPAM separates acoustic/content factors for perceptual similarity while Chang et al. train compact L2-normalized fingerprints for exact segment retrieval.
- [Disentangled Multidimensional Metric Learning for Music Similarity](../Lee_2020_DisentangledMultidimensionalMetricLearning/notes.md) - Strong connection: both learn factor-aware audio similarity spaces, but CDPAM separates perceptual acoustic/content factors for audio-quality and synthesis evaluation while Lee et al. exposes user-selectable music dimensions for retrieval.
- [Contrastive Learning of Musical Representations](../Spijkervet_2021_ContrastiveLearningMusicalRepresentations/notes.md) - Strong connection: both adapt SimCLR-style audio augmentation to learn label-efficient representations; CLMR targets music classification transfer from raw waveforms, while CDPAM targets perceptual audio similarity and differentiable quality evaluation.
