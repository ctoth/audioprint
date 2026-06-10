---
title: "Disentangled Multidimensional Metric Learning for Music Similarity"
authors: "Jongpil Lee, Nicholas J. Bryan, Justin Salamon, Zeyu Jin, Juhan Nam"
year: 2020
venue: "ICASSP"
doi_url: "https://doi.org/10.1109/ICASSP40776.2020.9053442"
pages: 5
---

# Disentangled Multidimensional Metric Learning for Music Similarity

## One-Sentence Summary
This paper adapts Conditional Similarity Networks to music audio so one embedding can expose separate genre, mood, instrumentation, and tempo subspaces while optional track regularization preserves global same-track similarity for query-by-example retrieval.

## Problem Addressed
Music replacement and query-by-example search need "similar feel" rather than exact identity, but music similarity is not one-dimensional: two recordings can be similar by genre, mood, instrumentation, tempo, or track identity while differing along other axes. Existing content-based similarity and metric-learning methods usually learn one global similarity function and do not let a user specify or weight which musical dimensions matter at retrieval time. *(p.1)*

## Key Contributions
- Introduces a multidimensional music similarity embedding with disjoint subspaces for genre, mood, instrumentation, and tempo, using conditional masking over a shared neural embedding. *(p.2)*
- Extends Conditional Similarity Networks from image retrieval to audio and trains using triplets sampled from semantic tag categories plus algorithmic tempo estimates. *(p.2, p.3)*
- Adds track regularization: extra triplets where anchor and positive are non-overlapping excerpts from the same song and negative is from another song, forcing the complete embedding to preserve global track similarity. *(p.2)*
- Provides both automatic triplet evaluation and a human user-study; the category+disentanglement+track-regularization model achieves the best user agreement score, 0.792. *(p.3, p.4)*

## Study Design
- **Type:** computational model evaluation plus human listening triplet study. *(p.3)*
- **Dataset:** Million Song Dataset tracks with Last.FM tag annotations; tags are grouped into 28 genre tags, 12 mood tags, and 5 instrument tags, with tempo estimated algorithmically using Madmom because tempo tags are unavailable. *(p.3)*
- **Splits:** 201,680 training samples, 11,774 validation samples, and 28,435 test samples. *(p.3)*
- **Input:** 3-second excerpts represented as log-scaled mel spectrograms with 23 ms windows, 50% overlap, 128 mel bands, log compression `log10(1 + 10*S)`, input size 129 x 128, and z-score standardization with fixed mean 0.2 and standard deviation 0.25. *(p.3)*
- **Evaluation triplets:** 40,000 held-out triplets per music dimension plus 40,000 track-based triplets. Full-song embeddings are obtained by embedding 3-second non-overlapping windows and averaging over time, except track-based triplets stay at 3-second excerpts with anchor/positive overlap capped at 50%. *(p.3)*
- **Human study:** 4,000 sampled triplets; each is annotated by 5-12 people; 39,440 human annotations total; triplets with annotator agreement below 0.9 are filtered, leaving 879 high-agreement triplets. *(p.3)*

## Methodology
The base network maps a log-mel spectrogram excerpt `x` to an embedding `f(x)`. Training begins with standard triplet loss, where an anchor should be closer to a positive sample than to a negative sample by a margin. The paper then partitions the 256-dimensional embedding into four fixed 64-dimensional subspaces, one per music-similarity dimension. For category triplets, a binary mask `m_s` selects only the subspace corresponding to dimension `s`. For track-regularization triplets, the mask is all ones so the whole embedding must preserve same-track similarity. *(p.2, p.3)*

## Key Equations / Statistical Models

$$
L(t) = \max\{0, D(x_a, x_p) - D(x_a, x_n) + \Delta\}
$$
Where: `t` is a training triplet; `x_a` is anchor audio, `x_p` is positive audio, `x_n` is negative audio; `D` is Euclidean distance between embeddings; `Delta` is the triplet margin. *(p.2)*

$$
D(x_i, x_j) = \|f(x_i) - f(x_j)\|_2
$$
Where: `f(.)` is the nonlinear audio embedding function/neural network. *(p.2)*

$$
t_s^i = (x_a^i, x_p^i, x_n^i; s)
$$
Where: `s` is the similarity dimension used to sample and evaluate the triplet. *(p.2)*

$$
D(x_i, x_j; s) = \|f(x_i) \circ m_s - f(x_j) \circ m_s\|_2
$$
Where: `m_s` is the mask for similarity dimension `s`, and `circ` is the Hadamard product. *(p.2)*

$$
L(t_s) = \max\{0, D(x_a, x_p; m_s) - D(x_a, x_n; m_s) + \Delta\}
$$
Where: the loss is computed only inside the masked subspace for category/dimension triplets. *(p.2)*

$$
L(t_c, t_t) = L(t_c) + \lambda L(t_t)
$$
Where: `t_c` are triplets sampled from the music-similarity dimensions, `t_t` are track-information triplets, and `lambda` controls the tradeoff between semantic similarity and track specificity. *(p.2)*

## Parameters

| Name | Symbol | Units | Default | Range | Page | Notes |
|------|--------|-------|---------|-------|------|-------|
| Embedding dimensionality | d | dimensions | 256 | - | 3 | Final output size of Inception-based network. |
| Similarity dimensions | s | dimensions | 4 | genre, mood, instruments, tempo | 2,3 | Each dimension gets a disjoint subspace. |
| Per-dimension subspace size | - | dimensions | 64 | - | 3 | 256 total dimensions / 4 dimensions. |
| Excerpt duration | - | seconds | 3 | - | 3 | Used for training excerpts and track-triplet evaluation. |
| STFT window size | - | ms | 23 | - | 3 | Librosa feature extraction. |
| STFT overlap | - | percent | 50 | - | 3 | Librosa feature extraction. |
| Mel bands | - | bands | 128 | - | 3 | Produces 129 x 128 input after framing. |
| Log compression | - | - | `log10(1 + 10*S)` | - | 3 | Applied to mel spectrogram `S`. |
| Z-score mean | - | - | 0.2 | - | 3 | Fixed standardization value. |
| Z-score standard deviation | - | - | 0.25 | - | 3 | Fixed standardization value. |
| Genre tag count | - | tags | 28 | - | 3 | Last.FM tags grouped into categories. |
| Mood tag count | - | tags | 12 | - | 3 | Last.FM tags grouped into categories. |
| Instrument tag count | - | tags | 5 | - | 3 | Last.FM tags grouped into categories. |
| Tempo similarity threshold | - | BPM | 5 | - | 3 | Two tracks are tempo-similar if estimates are within 5 BPM. |
| Training samples | - | samples | 201680 | - | 3 | Split following prior work. |
| Validation samples | - | samples | 11774 | - | 3 | Split following prior work. |
| Test samples | - | samples | 28435 | - | 3 | Split following prior work. |
| Initial learning rate | - | - | 0.01 | reduced by factor 5 | 3 | Adam optimizer; reduce after 4 validation-loss plateau epochs, up to 5 reductions. |
| Triplet margin | Delta | - | 0.1 | - | 3 | Margin for triplet loss. |
| Track regularization weight | lambda | - | 0.5 | - | 3 | Set empirically when track regularization is applied. |
| Held-out triplets per dimension | - | triplets | 40000 | - | 3 | For genre, mood, instruments, tempo; plus 40,000 track triplets. |
| User-study sampled triplets | - | triplets | 4000 | - | 3 | Randomly sampled from test set. |
| Human annotations | - | annotations | 39440 | - | 3 | 5-12 annotations per triplet. |
| High-agreement triplets | - | triplets | 879 | agreement >= 0.9 | 3 | Filtered human-study set. |
| MFCC-VQ clusters | K | clusters | 1024 | - | 3,4 | K-means dictionary for baseline. |
| MFCC-VQ training frames | - | frames | 2500000 | - | 3 | Random frames clustered for vector-quantization baseline. |

## Effect Sizes / Key Quantitative Results

| Outcome | Measure | Value | CI | p | Population/Context | Page |
|---------|---------|-------|----|---|--------------------|------|
| MFCC-VQ all-dimensions overall | triplet accuracy | 0.514 | - | - | Category-based triplets | 4 |
| Track-only model overall | triplet accuracy | 0.568 | - | - | Category-based triplets | 4 |
| Category model overall | triplet accuracy | 0.679 | - | - | Category-based triplets | 4 |
| Category + track regularization overall | triplet accuracy | 0.681 | - | - | Category-based triplets | 4 |
| Category + disentanglement overall | triplet accuracy | 0.716 | - | - | All dimensions used for scoring category triplets | 4 |
| Category + disentanglement + track regularization overall | triplet accuracy | 0.715 | - | - | All dimensions used for scoring category triplets | 4 |
| Specialized networks overall | triplet accuracy | 0.718 | - | - | Sub-dimension scoring with four separately trained networks | 4 |
| Category + disentanglement sub-dimension overall | triplet accuracy | 0.832 | - | - | Masked subspace corresponding to sampled dimension | 4 |
| Category + disentanglement + track regularization sub-dimension overall | triplet accuracy | 0.790 | - | - | Masked subspace corresponding to sampled dimension | 4 |
| Category + disentanglement + track regularization tempo | triplet accuracy | 0.953 | - | - | Best/near-best tempo score; sub-dimension scoring | 4 |
| Category + disentanglement track-based | triplet accuracy | 0.985 | - | - | Track-based triplets | 4 |
| Category + disentanglement + track regularization track-based | triplet accuracy | 0.988 | - | - | Track-based triplets | 4 |
| Category + disentanglement + track regularization user-study | user agreement score | 0.792 | - | - | High-agreement human triplets | 4 |

## Methods & Implementation Details
- Implement `f(x)` as an Inception-style CNN: start with 64 convolutional filters using a 5 x 5 kernel, then 2 x 2 strided max-pooling, then six Inception blocks; each block has a naive inception module with stride 2 followed by another inception module; final output dimensionality is 256. *(p.3)*
- Use ReLU for all layers and L2-normalize embeddings before computing distances. *(p.3)*
- Use fixed disjoint masks instead of a trainable masking layer; the authors tried trainable masks but observed no significant improvement. Fixed masks also allow post-hoc weighting of musical dimensions by a user. *(p.3)*
- For category/dimension triplets, anchor and positive share at least one Last.FM tag in the selected category, or in the tempo case have tempo estimates within 5 BPM. *(p.3)*
- For track triplets, anchor and positive are from the same song and may overlap by no more than 50%; negative is from a different song. *(p.2, p.3)*
- For full-song evaluation, compute embeddings over 3-second non-overlapping windows and average embeddings over time. *(p.3)*
- Score a triplet as 1 if anchor-positive distance is smaller than anchor-negative distance, otherwise 0; average scores to get 0-1 accuracy. *(p.3)*
- Baseline MFCC-VQ computes 13 MFCC coefficients plus first and second derivatives per frame, clusters 2,500,000 frames with K-means `K=1024`, assigns each frame to its nearest cluster, and represents a track as a normalized histogram of cluster assignments. *(p.3, p.4)*

## Figures of Interest
- **Fig. 1 (p.1):** Shows three recordings that are near or far depending on the dimension, e.g. instrument, mood, genre, or track.
- **Fig. 2 (p.2):** Summarizes the proposed training scheme: standard triplet metric learning, conditional masks for category dimensions, and all-dimension track regularization.

## Results Summary
All deep metric-learning variants beat the MFCC-VQ baseline. Disentangling the embedding improves almost all category/dimension results, and the joint category+disentanglement model outperforms four separately trained specialized networks on sub-dimension triplet accuracy (0.832 vs. 0.718 overall). Track regularization predictably decreases some per-dimension category scores because it enforces a global notion of same-track similarity, but improves agreement with human similarity ratings in the user study, reaching 0.792 for category+disentanglement+track regularization. *(p.4)*

## Limitations
- The paper uses tag-derived similarity labels and algorithmic tempo estimates, so the training signal is only as reliable as Last.FM tag grouping and tempo estimation. *(p.3)*
- Human evaluation is narrowed to 879 high-agreement triplets after filtering for agreement >= 0.9; this improves reliability but leaves a small and deliberately non-ambiguous evaluation subset. *(p.3)*
- Track regularization trades per-dimension semantic purity for global track specificity, reducing some category-triplet scores while improving human agreement. *(p.4)*
- The paper does not report latency, index size, approximate nearest-neighbor behavior, or large-catalog retrieval performance. *(p.4)*

## Arguments Against Prior Work
- Metadata/collaborative filtering can fail for music replacement because desired traits are hard to describe textually and user history can have little correlation with future replacement needs. *(p.1)*
- Prior music similarity systems usually model similarity as a single global axis, but real music similarity is multidimensional and context-dependent. *(p.1)*
- Specialized per-dimension networks are less flexible than one shared multidimensional model because they do not provide a unified embedding that users can weight post hoc. *(p.3, p.4)*

## Design Rationale
- Disjoint fixed subspaces let the same embedding support both global and dimension-specific retrieval while making user weighting straightforward at query time. *(p.2, p.3)*
- Track regularization is added because music replacement needs retrieved songs to sound globally close, not merely share a semantic tag category. *(p.2)*
- L2 normalization is applied before distance computation to make Euclidean triplet distances operate on normalized embedding features. *(p.3)*

## Testable Properties
- For a valid category triplet, the masked distance from anchor to positive should be less than the masked distance from anchor to negative for the sampled dimension. *(p.2, p.3)*
- For track-regularization triplets, an all-ones mask should make same-song excerpts closer than different-song excerpts across the complete embedding. *(p.2)*
- The embedding can be partitioned into four 64-dimensional subspaces if total dimensionality is 256 and four dimensions are used. *(p.3)*
- Full-song embeddings should be reproducible by averaging embeddings from 3-second non-overlapping windows. *(p.3)*
- Human-study agreement should be computed only after filtering triplets below 0.9 annotator agreement if reproducing the paper's user-study metric. *(p.3)*

## Relevance to Project
For audioprint, this is not an exact audio fingerprinting system; it is a learned perceptual/semantic similarity layer. It is useful for query-by-example "similar track" retrieval, replacement recommendations, reranking exact-match candidates by musical feel, or adding user-controllable dimensions on top of a stricter fingerprint index. The concrete implementation hook is a 256-dimensional normalized embedding with dimension masks and triplet training data generated from tags, tempo, and same-track excerpts.

## Open Questions
- [ ] Can the same fixed-subspace idea coexist with fingerprint-level robustness goals such as time-stretch, pitch-shift, codec, and microphone distortions?
- [ ] Would learned or overlapping masks help in this project if dimension labels are noisy or incomplete, despite not improving this paper's setup?
- [ ] How should a production retrieval system combine exact identity confidence with semantically weighted similarity distances?

## Related Work Worth Reading
- Veit et al. 2017, "Conditional similarity networks" for the original masking formulation. *(p.5)*
- Jansen et al. 2018, "Unsupervised learning of semantic audio representations" for audio representation learning. *(p.5)* -> NOW IN COLLECTION: [Unsupervised Learning of Semantic Audio Representations](../Jansen_2017_UnsupervisedLearningSemanticAudio/notes.md)
- McFee et al. 2012/2014 work on content similarity and codebook-based music tagging, used here as background and baseline. *(p.5)*

## Collection Cross-References

### Already in Collection
- [Unsupervised Learning of Semantic Audio Representations](../Jansen_2017_UnsupervisedLearningSemanticAudio/notes.md) - cited as an audio representation-learning baseline for semantic embeddings.

### New Leads (Not Yet in Collection)
- Veit et al. (2017) - "Conditional similarity networks" - original conditional masking formulation adapted here from image retrieval to music-audio similarity.
- McFee et al. (2012/2014) - content similarity and codebook-based music-tagging work used as background and a vector-quantized baseline family.

### Now in Collection (previously listed as leads)
- [Unsupervised Learning of Semantic Audio Representations](../Jansen_2017_UnsupervisedLearningSemanticAudio/notes.md) - provides an audio-only triplet-learning baseline for semantic embeddings, contrasting with Lee et al.'s user-controllable multidimensional music-similarity subspaces.

### Supersedes or Recontextualizes
- (none)

### Cited By (in Collection)
- [CDPAM: Contrastive Learning for Perceptual Audio Similarity](../Manocha_2021_CDPAMContrastiveLearningPerceptual/notes.md) - cites Lee et al. as a precedent for disentangled and multi-dimensional audio representation learning.

### Conceptual Links (not citation-based)
- [CDPAM: Contrastive Learning for Perceptual Audio Similarity](../Manocha_2021_CDPAMContrastiveLearningPerceptual/notes.md) - Strong connection: both learn audio similarity spaces that try to separate latent factors, but Lee et al. exposes user-selectable music dimensions for retrieval while CDPAM learns perceptual acoustic/content components for audio-quality and synthesis evaluation.
- [Neural Audio Fingerprint for High-Specific Audio Retrieval Based on Contrastive Learning](../Chang_2020_NeuralAudioFingerprintHigh-specific/notes.md) - Moderate connection: both train normalized neural audio embeddings for retrieval with metric/contrastive supervision, but Lee et al. targets semantic music similarity and dimension weighting while Chang et al. targets exact high-specific segment identification with MIPS.
- [Enhancing Neural Audio Fingerprint Robustness to Audio Degradation for Music Identification](../Araz_2025_EnhancingNeuralAudioFingerprint/notes.md) - Moderate connection: both use triplet-style metric learning signals over music audio, but Lee et al. uses semantic and same-track triplets for multidimensional similarity whereas Araz et al. tunes triplet learning for robust exact music identification under degradation.
