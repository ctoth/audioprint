---
title: "Unsupervised Learning of Semantic Audio Representations"
authors: "Aren Jansen, Manoj Plakal, Ratheet Pandya, Daniel P. W. Ellis, Shawn Hershey, Jiayang Liu, R. Channing Moore, Rif A. Saurous"
year: 2018
venue: "IEEE ICASSP 2018"
doi_url: "https://doi.org/10.1109/ICASSP.2018.8461684"
pages: 5
---

# Unsupervised Learning of Semantic Audio Representations

## One-Sentence Summary
This paper trains low-dimensional semantic audio embeddings from unlabeled AudioSet clips by converting audio-specific invariances into triplet-loss constraints, then shows that a joint unsupervised triplet model recovers 41% of supervised query-by-example retrieval performance and 84% of supervised sound-classification performance. *(p.1-p.4)*

## Problem Addressed
Large unlabeled audio collections are easy to gather, but semantic sound-event labels are expensive and time-consuming. The paper asks how to learn categorical nonspeech audio structure without explicit labels by using constraints that are meaningful for audio but incompatible with ordinary classification losses because no category ids are known. *(p.1-p.2)*

## Key Contributions
- Defines several class-agnostic semantic audio constraints: Gaussian-noise robustness, time/frequency translation robustness, example mixing, and temporal proximity. *(p.1-p.3)*
- Converts those constraints into triplets for metric learning, avoiding the need for explicit class labels. *(p.1-p.2)*
- Uses a ResNet-50 audio architecture with a 128-dimensional L2-normalized embedding as the metric-learning backbone. *(p.3)*
- Evaluates embeddings directly by query-by-example sound retrieval and indirectly by shallow supervised classifiers on top of embeddings. *(p.3-p.4)*
- Shows joint unsupervised triplet training provides the strongest unsupervised representation, especially for limited-label downstream classification. *(p.4)*

## Study Design
- **Type:** Empirical unsupervised representation-learning study with downstream retrieval and classification evaluation. *(p.1-p.4)*
- **Population:** AudioSet: over 2M 10-second YouTube audio segments annotated with 527 sound-event categories, minimum 120 segments per class. The paper uses a larger internal training split and the released evaluation set. *(p.3)*
- **Intervention(s):** Train ResNet-50 triplet-embedding models from unlabeled or lightly labeled triplets sampled under different semantic constraints. *(p.2-p.3)*
- **Comparator(s):** Raw log-mel spectrogram features, explicit-label triplet top-line, individual unsupervised triplet constraints, and joint unsupervised triplet training. *(p.3-p.4)*
- **Primary endpoint(s):** Query-by-example retrieval mAP and shallow sound-classification mAP. *(p.3-p.4)*
- **Secondary endpoint(s):** Recovery percentage relative to supervised triplet top-line and lightly supervised classification with only 20 labeled segments per class. *(p.4)*
- **Follow-up:** Not applicable; this is a benchmark representation-learning study. *(p.1-p.4)*

## Methodology
The training procedure has two stages: sample training triplets from unlabeled audio recordings, then learn a map from spectrogram context windows to a low-dimensional vector space using triplet loss. Each input context window is a matrix with frequency channels F and frames T. The learned map is implemented as a convolutional neural network whose output is a 128-dimensional vector. *(p.2-p.3)*

For the audio front end, AudioSet clips are converted into 64-channel mel-scale spectrograms with a 25 ms FFT window and 10 ms step. Spectrograms are split into non-overlapping 0.96 second context windows, so each training example has F=64 and T=96. Triplets are sampled in the energy domain because some mechanisms need an energy interpretation; a stabilized logarithm is applied before model input. *(p.3)*

The backbone is adapted from the ResNet-50 architecture used in prior large-scale sound classification. Each 64 x 96 context window is processed by 64 convolutional 7 x 7 filters, followed by 3 x 3 max pooling with stride 2 in both dimensions, then four standard ResNet blocks, final average pooling over time and frequency, and a 128-unit fully connected layer. The output is length-normalized before loss computation. *(p.3)*

## Key Equations / Statistical Models

$$
\mathcal{L}(\mathcal{T}) = \sum_{i=1}^{N} \left[ \|g(x_a^{(i)}) - g(x_p^{(i)})\|_2^2 - \|g(x_a^{(i)}) - g(x_n^{(i)})\|_2^2 + \delta \right]_+
$$

Where: T is a set of N triplets; x_a, x_p, and x_n are anchor, positive, and negative examples; g maps an input spectrogram context to a d-dimensional embedding; ||.||_2 is the L2 norm; [.]_+ is standard hinge loss; and delta is a non-negative margin. *(p.2)*

$$
\|g(x_a) - g(x_p)\|_2^2 + \delta \leq \|g(x_a) - g(x_n)\|_2^2
$$

Where: satisfying this inequality means the positive example is closer to the anchor than the negative by at least margin delta. *(p.2)*

$$
x_{p,tf} = x_{i,tf}(1 + |\epsilon_{tf}|)
$$

Where: x_p is a Gaussian-noise positive derived from anchor x_i; epsilon_tf is sampled from a normal distribution N(0, sigma^2) independently for each time-frequency element; sigma is a model hyperparameter. *(p.2)*

$$
x_p = \mathrm{Trunc}_S(\mathrm{Circ}_T(x_i))
$$

Where: Circ_T circularly shifts time by an integer number of frames uniformly sampled from [0, T-1], and Trunc_S shifts frequency by an integer number of bins uniformly sampled from [-S, S], setting missing shifted values to zero energy. *(p.2)*

$$
x_p = x_a + \alpha \frac{E(x_a)}{E(x_n)} x_n
$$

Where: x_p is a mixed positive example formed from random anchor x_a and negative x_n, E(x) is total energy, and alpha is a hyperparameter controlling the contribution of the mixed-in example. *(p.3)*

$$
|\mathrm{time}(x_a) - \mathrm{time}(x_p)| < \Delta_t
$$

Where: x_a and x_p come from the same recording, x_n comes from a different recording, and Delta_t is the temporal-proximity window. *(p.3)*

$$
g = \frac{h}{\|h\|_2}
$$

Where: h is the output embedding layer of the network and g is the L2-normalized embedding used in the loss, making squared Euclidean distance proportional to cosine distance. *(p.3)*

## Parameters

| Name | Symbol | Units | Default | Range | Page | Notes |
|------|--------|-------|---------|-------|------|-------|
| AudioSet size | - | segments | >2M | - | p.3 | 10-second YouTube segments. |
| AudioSet label vocabulary | - | categories | 527 | - | p.3 | Minimum 120 segments per class. |
| FFT window | - | ms | 25 | - | p.3 | Front-end feature extraction. |
| Spectrogram step | - | ms | 10 | - | p.3 | Front-end feature extraction. |
| Mel channels | F | channels | 64 | - | p.3 | Frequency dimension for input matrix. |
| Context-window duration | - | seconds | 0.96 | - | p.3 | Non-overlapping windows. |
| Context frames | T | frames | 96 | - | p.3 | Time dimension for each context window. |
| Embedding dimension | d | dimensions | 128 | - | p.3 | Factor 48 reduction from 64 x 96 input. |
| Triplets per model | - | triplets | ~10M | 10M; 40M for joint model | p.3 | Joint model uses roughly equal triplets from all unsupervised types. |
| Triplet margin | delta | - | 0.1 | - | p.3 | Used in all cases. |
| Gaussian noise scale | sigma | - | 0.5 best | 0.1-1.0 | p.3-p.4 | Best retrieval mAP at sigma=0.5 or 1.0 tied in Table 1, sigma=0.5 listed in Table 2. |
| Frequency shift range | S | mel bins | 10 best | 0-10 | p.2-p.4 | Larger S improves retrieval mAP. |
| Mixed-example weight | alpha | - | 0.25 best | 0.1-1.0 | p.3-p.4 | Best Table 1 mAP at alpha=0.25. |
| Temporal proximity window | Delta_t | seconds | 10 | - | p.3-p.4 | Effectively clip duration for AudioSet; additional values not explored. |
| Semi-hard negative learning rate | - | - | 1e-4 | - | p.3 | Used for supervised, temporal proximity, and combined unsupervised models. |
| Disabled-mining learning rate | - | - | 1e-6 | - | p.3 | Used otherwise. |
| Light-supervision labels | - | segments/class | 20 | 20 total per class over three random draws | p.4 | 0.5% of labeled data. |
| Classifier hidden units | - | units | 512 | 1-2 layers | p.4 | Shallow classifiers use independent logistic outputs for 527 classes. |

## Effect Sizes / Key Quantitative Results

| Outcome | Measure | Value | CI | p | Population/Context | Page |
|---------|---------|-------|----|---|--------------------|------|
| Gaussian noise sigma=0.1 | QbE retrieval mAP | 0.453 | - | - | Segment retrieval validation sweep | p.3 |
| Gaussian noise sigma=0.25 | QbE retrieval mAP | 0.466 | - | - | Segment retrieval validation sweep | p.3 |
| Gaussian noise sigma=0.5 | QbE retrieval mAP | 0.478 | - | - | Segment retrieval validation sweep | p.3 |
| Gaussian noise sigma=1.0 | QbE retrieval mAP | 0.478 | - | - | Segment retrieval validation sweep | p.3 |
| T/F translation S=0 | QbE retrieval mAP | 0.461 | - | - | Segment retrieval validation sweep | p.3 |
| T/F translation S=2 | QbE retrieval mAP | 0.492 | - | - | Segment retrieval validation sweep | p.3 |
| T/F translation S=5 | QbE retrieval mAP | 0.493 | - | - | Segment retrieval validation sweep | p.3 |
| T/F translation S=10 | QbE retrieval mAP | 0.508 | - | - | Segment retrieval validation sweep | p.3 |
| Mixed example alpha=0.1 | QbE retrieval mAP | 0.483 | - | - | Segment retrieval validation sweep | p.3 |
| Mixed example alpha=0.25 | QbE retrieval mAP | 0.489 | - | - | Segment retrieval validation sweep | p.3 |
| Mixed example alpha=0.5 | QbE retrieval mAP | 0.487 | - | - | Segment retrieval validation sweep | p.3 |
| Mixed example alpha=1.0 | QbE retrieval mAP | 0.476 | - | - | Segment retrieval validation sweep | p.3 |
| Explicit label triplet top-line | QbE / classifier 1-layer / classifier 2-layer mAP | 0.790 / 0.288 / 0.289 | - | - | Supervised top-line | p.4 |
| Raw log-mel baseline | QbE / classifier 1-layer / classifier 2-layer mAP | 0.423 / 0.065 / 0.102 | - | - | Original log-mel spectrogram | p.4 |
| Gaussian noise triplet | QbE / classifier 1-layer / classifier 2-layer mAP | 0.478 / 0.096 / 0.114 | - | - | sigma=0.5 | p.4 |
| T/F translation triplet | QbE / classifier 1-layer / classifier 2-layer mAP | 0.508 / 0.108 / 0.125 | - | - | S=10 | p.4 |
| Mixed example triplet | QbE / classifier 1-layer / classifier 2-layer mAP | 0.489 / 0.103 / 0.122 | - | - | alpha=0.25 | p.4 |
| Temporal proximity triplet | QbE / classifier 1-layer / classifier 2-layer mAP | 0.562 / 0.226 / 0.241 | - | - | Delta_t=10 s | p.4 |
| Joint unsupervised triplet | QbE / classifier 1-layer / classifier 2-layer mAP | 0.575 / 0.244 / 0.259 | - | - | Mixture of four unsupervised triplet types | p.4 |
| Joint unsupervised recovery | Performance recovery | 41% QbE / 80% 1-layer / 84% 2-layer | - | - | Relative to log-mel baseline and explicit-label top-line | p.4 |
| Light supervision, log-mel FC | mAP | 0.032 | - | - | Fully connected 4 x 512, 20 examples/class | p.4 |
| Light supervision, log-mel ResNet-50 | mAP | 0.072 | - | - | ResNet-50, 20 examples/class | p.4 |
| Light supervision, joint triplet FC | mAP | 0.143 | - | - | Fully connected 1 x 512 on unsupervised embedding, 20 examples/class | p.4 |

## Methods & Implementation Details
- Triplet loss is preferred because it only needs relative similarity constraints and does not require a known category assignment. *(p.1-p.2)*
- Within-batch semi-hard negative mining chooses the closest negative to the anchor that remains farther than the positive; the absolute closest negative is considered vulnerable to label noise. *(p.2)*
- Gaussian-noise triplets make an anchor and perturbed version positives, with another random example as the negative. *(p.2)*
- Time/frequency translation triplets use circular time shifts and truncated frequency shifts to encode temporal/frequency robustness without reconstructing input. *(p.2)*
- Example-mixing triplets form the positive by mixing a random anchor and random negative with energy normalization; it is the only method not strictly compatible with semi-hard mining because negatives are not randomly sampled. *(p.3)*
- Temporal-proximity triplets assume nearby events in a recording are more likely same or related than events from another recording. *(p.3)*
- Joint training simply mixes all triplet sources, optionally with source-dependent weights; the paper uses approximately equal numbers of triplets from the four unsupervised sources. *(p.3-p.4)*
- Query-by-example evaluation uses no additional training: map each 0.96-second context window to a 128-dimensional vector, average within each AudioSet segment, then compute cosine distance between within-class present pairs as targets and present/not-present pairs as non-targets. *(p.3-p.4)*
- Sound classification trains shallow fully connected classifiers with independent logistic regression outputs for all 527 classes, using segment-level scores averaged from frame-level predictions. *(p.4)*

## Figures of Interest
- **Table 1 (p.3):** Validation hyperparameter sweep for Gaussian noise, frequency shift range, and mixing weight. Larger frequency shifts are most valuable in the listed sweep. *(p.3)*
- **Table 2 (p.4):** Main representation comparison for QbE retrieval and classifier transfer, showing joint unsupervised triplet as strongest unsupervised method. *(p.4)*
- **Table 3 (p.4):** Lightly supervised classification with 20 segments per class, where joint unsupervised triplet features double the ResNet-50 raw-log-mel result. *(p.4)*

## Results Summary
Every unsupervised triplet method improves over raw log-mel features for QbE retrieval and shallow classification, but temporal proximity is the strongest individual unsupervised signal. The joint unsupervised model improves mAP by 15 absolute points over the log-mel retrieval baseline, recovers more than 40% of the gap to the supervised top-line, and reaches 84% recovery for the two-layer classifier. *(p.4)*

For limited supervision, a one-layer classifier on joint unsupervised triplet embeddings reaches mAP 0.143 with only 20 segments per class, compared with 0.072 for a ResNet-50 classifier on raw log-mel and 0.032 for a fully connected log-mel classifier. *(p.4)*

## Limitations
- The semantic constraints are heuristic and may fail when proximity, mixing, or transformations do not preserve perceptual category membership. *(p.1-p.3)*
- AudioSet clips are at most 10 seconds, so the temporal-proximity experiment did not explore longer Delta_t values. *(p.4)*
- The paper evaluates segment-level semantic retrieval and classification, not high-specificity duplicate detection or fingerprint matching. *(p.3-p.4)*
- The joint model uses approximately equal triplet counts; it does not report a systematic weighting search across constraint sources. *(p.3-p.4)*
- Some triplet procedures are incompatible with semi-hard mining, so optimization settings differ across conditions. *(p.3)*

## Arguments Against Prior Work
- Standard classification losses cannot be applied when examples have unknown categorical assignments, even if the data supports useful semantic constraints. *(p.1-p.2)*
- Earlier unsupervised audio representations, such as convolutional deep belief networks and denoising autoencoders, produced useful task-specific features but did not explicitly introduce mechanisms to elicit semantic structure in embeddings. *(p.1)*
- Supervised learning is constrained by labeling cost; the paper argues unlabeled audio is plentiful and should be exploited for representations that reduce annotation requirements. *(p.1-p.4)*

## Design Rationale
- Use triplet loss because audio constraints naturally specify relative similarity, such as "X should be closer to Y than to Z," without requiring category labels. *(p.1-p.2)*
- Use L2-normalized 128-dimensional embeddings so squared Euclidean distance is proportional to cosine distance, a common learned-representation metric. *(p.3)*
- Use ResNet-50 because of its strong prior performance in large-scale sound classification. *(p.3)*
- Use shallow classifiers for downstream classification to measure representational quality rather than end-to-end supervised capacity. *(p.3-p.4)*
- Use joint triplet training because different unsupervised constraints are complementary. *(p.3-p.4)*

## Testable Properties
- The input feature pipeline should produce 64 x 96 context windows from 25 ms FFT windows, 10 ms step, and 0.96 second non-overlapping windows. *(p.3)*
- The embedding head should output 128 units and apply L2 normalization before triplet loss. *(p.3)*
- The margin delta should be 0.1 for all triplet conditions. *(p.3)*
- A correct implementation of T/F translation should support S=10 frequency-bin shifts and improve retrieval mAP over S=0 in the paper's setting. *(p.2-p.3)*
- Joint unsupervised triplet training should outperform each individual unsupervised triplet strategy on the main Table 2 results. *(p.4)*
- With 20 labeled segments per class, a classifier on joint triplet embeddings should substantially outperform classifiers from raw log-mel inputs. *(p.4)*

## Relevance to Project
This paper is useful for audioprint as a semantic embedding and metric-learning reference. It is not a high-specificity audio fingerprinting system, but its triplet construction ideas can inform learned representations for semantic similarity, coarse candidate generation, or robustness pretraining around a stricter fingerprinting backend.

## Open Questions
- [ ] Would these embeddings collapse distinctions needed for exact song/version identification because they are explicitly trained for semantic invariance? *(p.1-p.4)*
- [ ] Can temporal-proximity or mixing constraints be adapted to music fingerprinting without encouraging false matches between co-occurring but distinct sources? *(p.3)*
- [ ] How should triplet-source weights be tuned if the downstream task is retrieval of near-duplicates rather than semantic event categories? *(p.3-p.4)*

## Related Work Worth Reading
- Hershey et al. 2017, "CNN architectures for large-scale audio classification," for the ResNet-50 audio backbone. *(p.3, p.5)*
- Gemmeke et al. 2017, "Audio Set: An ontology and human-labeled dataset for audio events," for the dataset. *(p.3, p.5)* -> NOW IN COLLECTION: [Audio Set: An Ontology and Human-Labeled Dataset for Audio Events](../Gemmeke_2017_AudioSetOntologyHuman-labeled/notes.md)
- Schroff et al. 2015, "FaceNet," for triplet-loss embedding training. *(p.5)*
- Arandjelovic and Zisserman 2017, "Look, listen and learn," for audio-visual self-supervised representations. *(p.1, p.5)*

## Reading Provenance
Read directly from page images `pngs/page-000.png` through `pngs/page-004.png`. No PDF text extraction was used.

## Collection Cross-References

### Already in Collection
- [CNN Architectures for Large-Scale Audio Classification](../Hershey_2016_CNNArchitecturesLarge-ScaleAudio/notes.md) - cited as the source of the ResNet-50 audio architecture used for the 128-dimensional triplet embedding model.

### New Leads (Not Yet in Collection)
- Schroff et al. (2015) - "FaceNet: A unified embedding for face recognition and clustering" - key triplet-loss embedding reference.
- Arandjelovic and Zisserman (2017) - "Look, listen and learn" - audio-visual self-supervised representation baseline.
- Aytar et al. (2016) - "SoundNet: Learning sound representations from unlabeled video" - unlabeled-video audio representation baseline.

### Now in Collection (previously listed as leads)
- [Audio Set: An Ontology and Human-Labeled Dataset for Audio Events](../Gemmeke_2017_AudioSetOntologyHuman-labeled/notes.md) - Defines the YouTube segment corpus and ontology that Jansen uses as the substrate for unsupervised triplet-constraint semantic audio embedding evaluation.

### Supersedes or Recontextualizes
- (none)

### Cited By (in Collection)
- [Audio Set: An Ontology and Human-Labeled Dataset for Audio Events](../Gemmeke_2017_AudioSetOntologyHuman-labeled/notes.md) - notes that this paper uses AudioSet as the training/evaluation corpus for semantic triplet embeddings.
- [Look, Listen, and Learn More: Design Choices for Deep Audio Embeddings](../Cramer_2019_LookListenLearnMore/notes.md) - cites this as an unsupervised semantic audio representation baseline.
- [Disentangled Multidimensional Metric Learning for Music Similarity](../Lee_2020_DisentangledMultidimensionalMetricLearning/notes.md) - cites this as an audio representation-learning baseline for semantic embeddings.
- [Contrastive Learning of General-Purpose Audio Representations](../Saeed_2020_ContrastiveLearningGeneral-PurposeAudio/notes.md) - cites this as a triplet-loss audio representation-learning predecessor.
- [BYOL for Audio: Self-Supervised Learning for General-Purpose Audio Representation](../Niizumi_2021_BYOLAudioSelf-SupervisedLearning/notes.md) - cites this as a prior audio self-supervised representation-learning method based on relationships between audio segments.

### Conceptual Links (not citation-based)
- [CNN Architectures for Large-Scale Audio Classification](../Hershey_2016_CNNArchitecturesLarge-ScaleAudio/notes.md) - Strong connection: this paper directly reuses Hershey et al.'s ResNet-50 audio architecture but changes the learning signal from weak video labels to unsupervised semantic triplets.
- [Look, Listen, and Learn More: Design Choices for Deep Audio Embeddings](../Cramer_2019_LookListenLearnMore/notes.md) - Moderate connection: both learn transferable audio embeddings without direct downstream labels, but Jansen uses audio-only triplet constraints while Cramer uses audio-video correspondence.
- [Disentangled Multidimensional Metric Learning for Music Similarity](../Lee_2020_DisentangledMultidimensionalMetricLearning/notes.md) - Moderate connection: both use metric-learning embeddings for semantic audio similarity, but Jansen learns class-agnostic AudioSet event structure while Lee learns user-controllable music-similarity subspaces.
- [Contrastive Learning of General-Purpose Audio Representations](../Saeed_2020_ContrastiveLearningGeneral-PurposeAudio/notes.md) - Moderate connection: both use unlabeled AudioSet-style representation learning for transfer, but Jansen uses explicit triplet constraints and Saeed uses in-batch contrastive same-clip positives.
