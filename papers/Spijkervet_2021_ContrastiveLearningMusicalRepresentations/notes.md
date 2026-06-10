---
title: "Contrastive Learning of Musical Representations"
authors: "Janne Spijkervet, John Ashley Burgoyne"
year: 2021
venue: "ISMIR"
doi_url: null
pages: 15
---

# Contrastive Learning of Musical Representations

## One-Sentence Summary
This paper adapts SimCLR to raw music waveforms as CLMR, using a music-specific augmentation chain and contrastive learning to produce label-free representations that transfer to music-tagging/classification tasks.

## Problem Addressed
Music classification benefits from deep learning, but large labeled music datasets are expensive and time-consuming to create, while raw unlabeled music is abundant. The paper asks whether self-supervised contrastive learning on raw audio can learn representations that support downstream music classification, transfer to different music corpora, and remain useful when only a small fraction of labels is available. *(p.1)*

## Key Contributions
- Introduces CLMR, a SimCLR-style contrastive learning framework for raw time-domain music audio with a music-specific augmentation chain. *(p.1, p.2, p.3)*
- Shows competitive downstream music classification on MagnaTagATune and Million Song Dataset using a linear classifier on frozen self-supervised representations. *(p.1, p.4, p.5)*
- Demonstrates transfer from one music dataset to another: CLMR and CPC are pre-trained on a separate source dataset and evaluated on MagnaTagATune. *(p.5)*
- Shows data efficiency: using only 259 labeled MagnaTagATune songs, about 1% of the full dataset, CLMR still reaches 33.1% average precision in linear evaluation. *(p.1, p.5)*
- Releases pre-trained models and source code for reproducibility. *(p.1, p.5)*

## Study Design
- **Type:** self-supervised representation-learning experiment with downstream linear evaluation and ablations. *(p.3-p.5)*
- **Population/data:** raw music audio from MagnaTagATune and Million Song Dataset; labels are semantic tags used only in downstream evaluation, not during CLMR pretraining. *(p.4)*
- **Intervention:** CLMR pretraining on augmented raw waveform pairs using an NT-Xent/SimCLR contrastive objective. *(p.2-p.4)*
- **Comparators:** supervised 1D CNN, SampleCNN, Musicnn, CPC, random CNN, and CLMR ablations such as pretraining dataset, sample rate, augmentations, batch size, and extra hidden layer/training duration. *(p.1, p.4-p.5, p.10-p.12)*
- **Primary endpoints:** ROC-AUC and PR-AUC / average precision for music classification/tagging, especially top-50 tags on MagnaTagATune and tags on MSD. *(p.4-p.5)*

## Methodology
CLMR follows SimCLR's two-view contrastive recipe. For each sampled raw-audio fragment, the method independently applies a stochastic chain of augmentations twice, producing a positive pair. An encoder network maps each augmented waveform to a hidden representation `h`, and a projection head maps `h` to a contrastive latent vector `z`. The contrastive loss attracts the two projections from the same source fragment and repels all other examples in the batch. After pretraining, the projection head is discarded and the encoder representation is evaluated by training a linear classifier. *(p.2-p.4)*

## Key Equations / Statistical Models

$$
z_i = W^{(2)}\mathrm{ReLU}(W^{(1)}h_i)
$$
Where: `h_i` is the 512-dimensional encoder output for audio input `i`; `z_i` is the 128-dimensional projection-head output used for contrastive learning. *(p.3)*

$$
\ell_{i,j} = -\log \frac{\exp(\mathrm{sim}(z_i, z_j)/\tau)}{\sum_{k=1}^{2N}\mathbf{1}_{[k \ne i]}\exp(\mathrm{sim}(z_i, z_k)/\tau)}
$$
Where: `(i,j)` is a positive augmented pair, `2N` is the number of augmented examples in a batch, `sim` is the similarity function, and `tau` is the temperature. *(p.4)*

## Parameters

| Name | Symbol | Units | Default | Range | Page | Notes |
|------|--------|-------|---------|-------|------|-------|
| Audio input length | - | samples | 59049 | - | 3 | Fixed input at 22,050 Hz; approximately 2.67 seconds. |
| Sample rate | - | Hz | 22050 | 8000, 16000, 22050 tested | 3,10 | 22,050 Hz used for main experiments. |
| Encoder hidden size | h | dimensions | 512 | - | 3 | SampleCNN final feature vector after removing output layer. |
| Projection output size | z | dimensions | 128 | - | 3 | Nonlinear projection head for contrastive objective. |
| Encoder architecture | - | blocks | 9 | - | 3 | One-dimensional conv blocks, filter size 3, batch norm, ReLU, max-pool size 3. |
| Trainable parameters | - | parameters | 2500000 | - | 3 | Total model parameter count. |
| Main batch size | N | examples | 96 | larger sizes tested | 3,9 | Larger batches improve contrastive difficulty but increase GPU cost. |
| Negatives per anchor | - | examples | `2(N-1)` | - | 3 | All other augmented examples in batch are negatives. |
| Training duration | - | epochs | 1000 | - | 3,11 | With two 1080Ti GPUs, largest dataset takes about 5 days. |
| Optimizer | - | - | Adam | - | 4 | Used for CLMR training. |
| Learning rate | - | - | 0.0003 | - | 4 | Adam learning rate. |
| Adam beta1 | beta1 | - | 0.9 | - | 4 | Optimizer parameter. |
| Adam beta2 | beta2 | - | 0.999 | - | 4 | Optimizer parameter. |
| Temperature | tau | - | 0.5 | - | 4 | NT-Xent contrastive temperature. |
| Random crop size | s | samples | 59049 | - | 3,8 | Crop is taken from a piece of music; zero-padded when needed. |
| Additive noise SNR | - | dB | 80 | - | 3,8 | White Gaussian noise augmentation. |
| Gain reduction | - | dB | - | -6 to 0 | 3,8 | Uniform random gain reduction. |
| Low-pass cutoff | - | Hz | - | 2200-4000 | 3,8 | Uniform cutoff range. |
| High-pass cutoff | - | Hz | - | 200-1200 | 3,8 | Uniform cutoff range. |
| Delay volume factor | - | - | 0.5 | - | 3,9 | Delayed signal added to original. |
| Delay time | - | ms | - | 200-500 in 50 ms increments | 3,9 | Delay augmentation. |
| Pitch shift | - | semitones | - | -5 to +5 | 3,9 | Up to a perfect fourth. |
| Reverb room size/damping | - | - | - | 0-100 | 3,9 | Drawn uniformly for room size, reverberation, and damping factor. |
| Data-efficient labels | - | songs | 259 | 1% of full MTT | 1,5 | Produces 33.1% average precision in linear evaluation. |

## Effect Sizes / Key Quantitative Results

| Outcome | Measure | Value | CI | p | Population/Context | Page |
|---------|---------|-------|----|---|--------------------|------|
| CLMR with 1% labels | average precision / PR-AUC | 33.1% | - | - | MagnaTagATune linear evaluation with 259 labeled songs | 1,5 |
| CLMR relative to supervised models | average precision | higher than supervised models | - | - | MagnaTagATune, linear classifier on CLMR representations | 1,5 |
| CLMR on MSD | classification performance | comparable to supervised models | - | - | Million Song Dataset linear evaluation | 1,5 |
| CLMR vs CPC transfer | ROC-AUC / PR-AUC | CLMR generally stronger | - | - | Pretrain out-of-domain, evaluate on MagnaTagATune | 5 |
| Training without ground-truth labels | label usage | 0 labels | - | - | CLMR self-supervised pretraining | 1,3 |

## Methods & Implementation Details
- Preprocessing uses raw waveforms, not mel spectrograms; the main sample rate is 22,050 Hz and each input is 59,049 samples. *(p.3, p.8)*
- The augmentation chain is stochastic and applied independently to both views. The paper stresses augmentation order because, for example, adding delay after reverberation can change the musical result. *(p.3)*
- The augmentation chain includes random crop, polarity inversion, additive white Gaussian noise, gain reduction, frequency filtering, delay, pitch shift, and reverb. *(p.3, p.8-p.9)*
- Positive pairs are two independently augmented views of the same sampled fragment; all other `2(N-1)` examples in the batch are negatives. *(p.3)*
- When training on multiple GPUs, batch statistics are globally aggregated across devices to avoid batch-normalization leakage from positive pairs placed on the same device. *(p.3)*
- The encoder is SampleCNN with the final output layer removed, producing a 512-dimensional hidden representation. *(p.3)*
- Linear evaluation uses logistic regression / linear classifiers on frozen representations; representations are averaged over multiple fragments to obtain fixed-length song-level vectors. *(p.4)*
- The paper evaluates augmentations in two ways: ROC-AUC/PR-AUC change when an augmentation is removed, and robustness to applying a transform at test time. *(p.5, p.10-p.11)*
- The authors publish source code, pre-trained models, and an example page for CLMR. *(p.1, p.3, p.5)*

## Figures of Interest
- **Figure 1 (p.1):** Compares model complexity and top-50 PR-AUC on MagnaTagATune; CLMR is shown as a self-supervised model with competitive performance relative to supervised models.
- **Figure 2 (p.3):** Shows two augmented waveform views, encoder outputs `h`, projection vectors `z`, attraction between positives, and repulsion from other batch examples.
- **Figure 3 (p.5):** Shows ROC-AUC/PR-AUC effects of removing individual augmentations and of test-time augmentation stress tests.
- **Figure 4 (p.5):** Shows data efficiency on MagnaTagATune as a function of labeled-song percentage.
- **Figure 5 (p.5):** Shows analogous data-efficiency behavior on MSD.
- **Figure C.1 (p.13):** t-SNE of CLMR and CPC hidden vectors for 10 validation-set tracks; each point is a 2.67-second fragment.
- **Figure C.2 (p.14):** Normalized magnitude spectra of convolutional-layer filters; CLMR/CPC filters differ from supervised SampleCNN filters.
- **Figure C.3 (p.15):** Tag-wise ROC-AUC for top-50 MagnaTagATune tags comparing CLMR, CPC, and supervised SampleCNN.

## Results Summary
CLMR learns raw-waveform music representations without labels and produces useful downstream classification features. On MagnaTagATune, a linear classifier on CLMR representations exceeds supervised baselines in average precision according to the paper's summary. On MSD, CLMR is broadly comparable to supervised baselines. CLMR also transfers when pre-trained on one music corpus and evaluated on another, with performance patterns indicating that the learned representation is not simply memorizing source-dataset labels. Data-efficiency experiments show that the model remains useful with only 1% of MagnaTagATune labels, reaching 33.1% average precision. *(p.1, p.5)*

## Limitations
- The main evaluation is downstream classification/tagging, not exact audio identification, offset recovery, or large-scale nearest-neighbor retrieval. *(p.4-p.5)*
- Training is expensive: 1000 epochs on the largest dataset takes about 5 days with two 1080Ti GPUs, and larger batches require multiple GPUs. *(p.3)*
- Larger batch sizes improve contrastive learning but make raw-waveform GPU training harder because input dimensionality grows with sample rate. *(p.3, p.9)*
- The paper's best results depend on an augmentation chain whose composition and order are domain-specific and may need retuning for fingerprint robustness. *(p.3, p.8-p.11)*

## Arguments Against Prior Work
- Supervised music representation learning depends on expensive labeled corpora, while unlabeled raw audio is abundant. *(p.1)*
- Earlier unsupervised music approaches often used transformation pipelines such as PCA, PMSC, and spherical k-means rather than modern contrastive learning on raw audio. *(p.1)*
- Some audio self-supervised work operates in time-frequency space or is evaluated on speech/environmental audio; CLMR argues raw music waveforms need a music-specific augmentation chain. *(p.2-p.3)*

## Design Rationale
- SimCLR is attractive because it directly optimizes agreement between correlated augmented views and does not need proxy labels. *(p.2-p.3)*
- The projection head is used because contrastive learning on a separate latent space can improve representations, while downstream evaluation uses the encoder representation. *(p.3)*
- Raw waveform SampleCNN is chosen to compare with a strong end-to-end supervised music classifier and to avoid hand-designed time-frequency preprocessing. *(p.3)*
- Global batch normalization across GPUs is used to prevent positive-pair leakage in batch statistics. *(p.3)*

## Testable Properties
- Two augmented views of the same waveform fragment should map closer together in projection space than views from different fragments in the same batch. *(p.3-p.4)*
- Removing or weakening important augmentations should reduce downstream PR-AUC/ROC-AUC if those transforms are needed for invariant representation learning. *(p.5, p.10-p.11)*
- A linear classifier trained on frozen CLMR representations should remain competitive with supervised baselines on music-tagging tasks. *(p.1, p.4-p.5)*
- CLMR should retain nontrivial MagnaTagATune average precision when trained with only 259 labeled songs during linear evaluation. *(p.1, p.5)*
- Larger batch sizes should improve contrastive representation quality until compute and parameter limits dominate. *(p.3, p.9)*

## Relevance to Project
CLMR is most relevant as a learned music-representation baseline for semantic similarity, candidate reranking, or low-label music classification. It is not a direct replacement for an audio fingerprinting system because it does not specify an offset-aware index or false-positive-controlled identification path, but its raw-waveform augmentation chain and contrastive setup are useful for training robust learned embeddings that could complement classical fingerprints.

## Open Questions
- [ ] Which CLMR augmentations transfer to exact audio fingerprinting without damaging identity specificity?
- [ ] Can the raw-waveform encoder be indexed efficiently enough for large-catalog query-by-example retrieval?
- [ ] Would combining CLMR-style semantic embeddings with a separate exact fingerprint score improve retrieval UX without increasing false matches?

## Related Work Worth Reading
- Chen et al. 2020, SimCLR, for the visual contrastive recipe adapted here. *(p.7)*
- Oord et al. 2018, CPC, for contrastive predictive coding baseline. *(p.7)*
- Lee et al. 2020, CLAR/contrastive memory representations, for a related music representation method. *(p.6)*
- Dieleman and Schrauwen 2014/2015 and Lee et al. 2018 for supervised music neural networks used as comparators. *(p.6-p.7)*

## Collection Cross-References

### Already in Collection
- [Deep Content-Based Music Recommendation](../Oord_2013_DeepContent-BasedMusicRecommendation/notes.md) - cited as prior deep content-based music recommendation work that predicts collaborative-filtering/recommendation signals from audio, whereas CLMR learns label-free raw-waveform representations for downstream music classification.

### New Leads (Not Yet in Collection)
- Chen et al. (2020) - "A Simple Framework for Contrastive Learning of Visual Representations" - SimCLR objective and two-view contrastive recipe adapted here to music audio.
- Oord et al. (2018) - "Representation Learning with Contrastive Predictive Coding" - CPC contrastive baseline compared to CLMR.
- Lee et al. (2018) - "SampleCNN: End-to-End Deep Convolutional Neural Networks Using Very Small Filters for Music Classification" - raw-waveform encoder architecture reused by CLMR.
- Defferrard et al. (2017) - "FMA: A Dataset for Music Analysis" - public music-audio corpus used in transfer and related learned-fingerprint experiments.

### Supersedes or Recontextualizes
- (none)

### Cited By (in Collection)
- (none found)

### Conceptual Links (not citation-based)
- [Neural Audio Fingerprint for High-Specific Audio Retrieval Based on Contrastive Learning](../Chang_2020_NeuralAudioFingerprintHigh-specific/notes.md) - Strong connection: both adapt contrastive learning to music audio, but CLMR learns semantic/tagging representations from raw waveform augmentations while Chang et al. learns compact exact-identification fingerprints with MIPS retrieval.
- [CDPAM: Contrastive Learning for Perceptual Audio Similarity](../Manocha_2021_CDPAMContrastiveLearningPerceptual/notes.md) - Strong connection: both use SimCLR-style audio augmentations to reduce label dependence, but CLMR targets music classification transfer while CDPAM targets perceptual distance and differentiable audio-quality evaluation.
- [Look, Listen, and Learn More: Design Choices for Deep Audio Embeddings](../Cramer_2019_LookListenLearnMore/notes.md) - Moderate connection: both study self-supervised audio embeddings and transfer, but Cramer uses audio-visual correspondence and mel inputs while CLMR uses raw music waveform augmentations and contrastive positives.
- [CLAP: Learning Audio Concepts From Natural Language Supervision](../Elizalde_2022_CLAPLearningAudioConcepts/notes.md) - Moderate connection: both reduce task-specific label dependence through contrastive audio representation learning; CLMR is audio-only self-supervised pretraining, while CLAP aligns audio to natural language for zero-shot semantic tasks.
- [Disentangled Multidimensional Metric Learning for Music Similarity](../Lee_2020_DisentangledMultidimensionalMetricLearning/notes.md) - Moderate connection: both learn music-audio embeddings for semantic retrieval/classification rather than exact identity; Lee et al. uses tagged triplets and dimension masks, while CLMR uses unlabeled waveform augmentations.
- [Enhancing Neural Audio Fingerprint Robustness to Audio Degradation for Music Identification](../Araz_2025_EnhancingNeuralAudioFingerprint/notes.md) - Moderate connection: both examine self-supervised metric/contrastive learning over music audio, but Araz et al. optimizes exact music identification under degradation while CLMR optimizes classification transfer.
