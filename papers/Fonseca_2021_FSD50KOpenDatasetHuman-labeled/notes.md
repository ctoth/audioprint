---
title: "FSD50K: An Open Dataset of Human-Labeled Sound Events"
authors: "Eduardo Fonseca, Xavier Favory, Jordi Pons, Frederic Font, Xavier Serra"
year: 2021
venue: "IEEE/ACM Transactions on Audio, Speech, and Language Processing"
doi_url: "https://doi.org/10.1109/TASLP.2021.3133208"
pages: 24
---

# FSD50K: An Open Dataset of Human-Labeled Sound Events

## One-Sentence Summary
FSD50K is an open, CC-licensed, human-labeled Freesound-derived dataset of 51,197 variable-length audio clips over 200 AudioSet-derived classes, with explicit curation, split, label-propagation, and baseline SER recipes.

## Problem Addressed
Sound event recognition needs large, open, waveform-level benchmarks. AudioSet is large but not open as waveforms and is vulnerable to YouTube disappearance and licensing problems. Earlier SER datasets are small, domain-specific, or have limited vocabulary, so FSD50K provides a freely distributable benchmark with detailed provenance, labels, splits, metadata, and baseline experiments. *(p.1-p.3)*

## Key Contributions
- Introduces a human-labeled open dataset for multi-label sound event classification and other sound event research tasks. *(p.2)*
- Documents the creation process from Freesound clips and the AudioSet Ontology: data acquisition, candidate label nomination, validation, split, refinement, and post-processing. *(p.2, p.4)*
- Characterizes dataset limitations, label noise, class imbalance, clip length, audio quality, and split contamination risks. *(p.9-p.13)*
- Reports reproducible baseline systems and shows validation split design materially affects apparent performance. *(p.13-p.17)*

## Study Design

## Methodology
The dataset is built from Freesound, which had more than 10 million registered users and over 500,000 audio clips, and the AudioSet Ontology, which contains 632 classes over up to 6 levels. The authors use Freesound user tags to nominate candidate labels for AudioSet-derived classes, manually validate candidate labels, split clips into development/evaluation pools by uploader-aware criteria, refine evaluation labels for exhaustiveness, reduce a 395-class intermediate vocabulary to 200 classes, and propagate hierarchical labels to ancestors. *(p.4-p.10)*

The validation task first trains raters with the ontology hierarchy, textual descriptions, representative examples, and class FAQs. Raters then classify clips as "Present and predominant" (PP), "Present but not predominant" (PNP), "Not Present" (NP), or "Unsure" (U). Final labels require inter-annotator agreement; spectrogram visualizations, loudness normalization, quality control clips, and clip prioritization are added to improve annotation quality. *(p.5-p.7)*

The evaluation split prioritizes uploader non-divisibility, small uploaders for evaluation, coarse rather than exact fine class distribution, and leaf nodes with more than 100 clips. This is intended to avoid overoptimistic generalization caused by related clips from the same uploader or recording environment appearing in both train and evaluation. *(p.7-p.8)*

## Key Equations / Statistical Models

$$
score^u = n\_labels^u_{max} + \frac{1}{K_u}\sum_{k=1}^{K_u} n\_labels^u_{c_k}
$$
Where: `n_labels^u_max` is the maximum number of labels provided by uploader `u` in any class; `n_labels^u_ck` is the number of labels from uploader `u` in class `c_k`; `K_u` is the number of classes touched by `u`. Lower score uploaders are transferred first to the candidate evaluation set. *(p.8)*

$$
d' = \sqrt{2}F^{-1}(ROCAUC)
$$
Where: `F^{-1}` is the inverse CDF of the unit Gaussian; `d'` is a monotonic transform of ROC-AUC. *(p.14)*

$$
lwlrap = \frac{1}{\sum_s |C(s)|}\sum_s\sum_{c \in C(s)} Prec(s,c)
$$
Where: `C(s)` is the set of reference labels for sample `s`; `Prec(s,c)` is label-ranking precision for class `c`; the metric is label-weighted label-ranking average precision. *(p.14)*

$$
score^u_{c_i} = \alpha n\_labels^u_{c_i} + \beta\frac{1}{K_u}\sum_{k=1}^{K_u} n\_labels^u_{c_k}
$$
Where: `n_labels^u_ci` is the number of labels from uploader `u` in class `c_i`; `alpha` and `beta` tune relevance of direct class contribution versus scatter across classes; the score ranks uploaders for validation allocation. *(p.19)*

## Parameters

| Name | Symbol | Units | Default | Range | Page | Notes |
|------|--------|-------|---------|-------|------|-------|
| Released clips | - | clips | 51,197 | - | p.1, p.9 | Final FSD50K total. |
| Total audio duration | - | hours | 108.3 | over 100 | p.1, p.9 | 80.4 h dev, 27.9 h eval. |
| Classes | - | classes | 200 | 144 leaf, 56 intermediate | p.9 | Drawn from AudioSet Ontology subset. |
| Initial mapped Freesound clips | - | clips | >300,000 | - | p.5 | Candidate nomination before filtering. |
| Candidate clips after 90 s filter | - | clips | 268,261 | - | p.5 | Average 2.62 candidate labels. |
| Max initial candidate length | - | seconds | 90 | - | p.5 | Later reduced to 30 s. |
| Validation prototype clips per class | - | clips | up to 72 | 6 pages x 12 clips | p.5 | Initial prototype. |
| IQA candidates per class | - | clips | 12 | 1 page | p.5 | Internal quality assessment. |
| IQA volunteer subjects | - | people | 11 | - | p.5 | Could leave comments. |
| Annotation campaign contributors | - | raters | >350 | 6 hired + first 3 authors | p.6 | Crowdsourcing plus hired raters. |
| Easy classes | - | classes | 77 | - | p.7 | Crowdsourcing and hired annotators. |
| Medium classes | - | classes | 100 | - | p.7 | Crowdsourcing and hired annotators. |
| Difficult classes | - | classes | 218 | - | p.7 | Hired annotators. |
| Valid clips after validation | - | clips | 51,684 | - | p.7 | At least one Present label before later processing. |
| Present labels after validation | - | labels | 59,981 | - | p.7 | Includes 3,390 lower-confidence cases. |
| Split pool | - | clips | 51,684 | - | p.7 | Input to data split. |
| Candidate evaluation uploaders | - | uploaders | 2,794 | 7,229 total processed | p.8 | Candidate eval has 11,466 clips. |
| Development clips | - | clips | 40,966 | 80% | p.9 | Train + validation. |
| Evaluation clips | - | clips | 10,231 | 20% | p.9 | Exhaustively labeled. |
| Unpropagated labels | - | labels | 62,657 | 45,607 dev; 17,050 eval | p.9 | Table IV. |
| Propagated labels | - | labels | 152,867 | 114,271 dev; 38,596 eval | p.9 | Hierarchical propagation. |
| Clips with leaf labels | - | clips | 40,461 | 31,310 dev; 9,151 eval | p.9-p.10 | Remaining 9,656 dev clips only intermediate labels. |
| Average labels per clip | - | labels/clip | 1.22 | dev 1.11, eval 1.67 | p.9 | Unpropagated. |
| Average duration per clip | - | seconds | 7.6 | 0.3-30 | p.9-p.10 | Eval 9.8 s, dev 7.1 s. |
| Uploaders | - | uploaders | 7,225 | dev 4,936; eval 2,289 | p.9 | Freesound users. |
| Audio format | - | kHz/bit | 44.1 kHz / 16-bit | mono | p.10 | Uncompressed PCM audio. |
| Most open licenses | - | percent | 84.7 | CC0 + CC-BY | p.10 | Per-clip Freesound licenses vary. |
| Dev clips shorter than 4 s with single PP label | - | clips | 12,357 | - | p.11 | Quasi-strong labels. |
| Dev clips longer than 10 s | - | clips | 9,494 | - | p.11 | Weaker supervision. |
| Refinement input clips | - | clips | 11,847 | 13,681 labels | p.12 | Mostly selected for eval. |
| Additional labels found in refinement | - | clips | 6,030 | 50.9% | p.12 | Missing material existed. |
| Generated extra labels | - | labels | 10,473 | - | p.12 | For 6,030 clips. |
| Rejected incoming labels | - | labels | 773 | 5.7% | p.12 | 94.3% verified correct. |
| FSD50K P.563 SNR | - | dB | 26 mean / 25 median | - | p.13 | Compared with AudioSet 14/10. |
| Baseline audio sampling rate | - | Hz | 22,050 | - | p.14 | Downsampled incoming audio. |
| Log-mel bands | - | bands | 96 | - | p.14 | Input representation. |
| T-F patch length | - | seconds | 1 | 101 frames of 30 ms with 10 ms hop | p.14 | Shape T x F = 101 x 96. |
| Patch overlap for long clips | - | percent | 50 | - | p.14 | Clip-level label inherited by patches. |
| Optimizer | - | - | Adam | - | p.14 | Binary cross-entropy loss. |
| Batch size | - | samples | 64 | - | p.14 | Training. |
| Max epochs | - | epochs | 100 | - | p.14 | Early stopping. |
| Early stopping patience | - | epochs | 10 | - | p.14 | Validation PR-AUC. |
| CRNN filters | - | filters | 128 | 3 conv layers | p.14 | 5x5 receptive field, BN/ReLU/max-pooling. |
| CRNN GRU units | - | units | 64 | bidirectional | p.14 | Last output used. |
| CRNN classifier output | - | units | 200 | sigmoid | p.14 | Multi-label output. |
| VGG-like filters | - | filters | 32/64/128 | 3x3 kernels | p.14 | 3 conv layers of 32, 2 of 64, 1 of 128. |
| Proposed validation size | - | clips | 4,170 | 9.9 h; 641 shared uploaders | p.17 | PR-AUC drop approximately 0. |
| Candidate validation size | - | clips | 4,170 | 13.3% leaf-node content, 10.2% entire dev | p.20 | Table VIII. |

## Effect Sizes / Key Quantitative Results

| Outcome | Measure | Value | CI | p | Population/Context | Page |
|---------|---------|-------|----|---|--------------------|------|
| CRNN baseline | mAP / d' / lwlrap | 0.417 +/- 0.003 / 2.068 +/- 0.015 / 0.519 +/- 0.002 | - | - | FSD50K eval, 0.96M weights, lr 5e-4 | p.15 |
| VGG-like baseline | mAP / d' / lwlrap | 0.434 +/- 0.002 / 2.167 +/- 0.011 / 0.514 +/- 0.003 | - | - | Best overall mAP, 0.27M weights, lr 3e-4 | p.15 |
| ResNet-18 baseline | mAP / d' / lwlrap | 0.373 +/- 0.001 / 1.883 +/- 0.020 / 0.465 +/- 0.001 | - | - | 11.3M weights, lr 1e-5 | p.15 |
| DenseNet-121 baseline | mAP / d' / lwlrap | 0.425 +/- 0.002 / 2.112 +/- 0.032 / 0.505 +/- 0.004 | - | - | 12.5M weights, lr 5e-5 | p.15 |
| `val_random` candidate split | PR-AUC drop | 0.15 | - | - | 4,697 clips, 9.7 h, 930 shared uploaders | p.17 |
| `val_is` candidate split | PR-AUC drop | 0.14 | - | - | 4,543 clips, 9.3 h, 857 shared uploaders | p.17 |
| Proposed `val` split | PR-AUC drop | ~0 | - | - | 4,170 clips, 9.9 h, 641 shared uploaders | p.17 |
| Validation label correctness after validation task | verified labels | 94.3% | - | - | 11,847 clips, 13,681 incoming labels | p.12 |
| Clips with missing labels after refinement | clips | 50.9% | - | - | 6,030 of 11,847 clips received extra labels | p.12 |

## Methods & Implementation Details
- Overall pipeline: Freesound + AudioSet Ontology -> data acquisition -> candidate label nomination -> validation task -> data split -> refinement task -> post-processing -> FSD50K. *(p.4)*
- Candidate nomination matches Freesound user tags to manually curated keyword lists per class. Keywords are derived from class names/descriptions plus frequent co-occurring Freesound tags; Porter stemming normalizes terms. *(p.5)*
- Problematic homonyms are blocked manually, e.g. tags such as "turkish" and "Istanbul" for the `Turkey` bird class. *(p.5)*
- Validation tool improvements include FAQs for ambiguous class descriptions, PP/PNP split for "Present", quality control clips, spectrogram visualizations, EBU R-128 loudness normalization, and prioritization of previously unrated short clips. *(p.5-p.6)*
- The refinement task reviews existing labels and adds missing Present labels using ontology navigation, class descriptions, examples, and trained raters. Each evaluation label is verified/reviewed by 2-5 annotators including at least one expert. *(p.8-p.9)*
- FSD50K distributes two annotation formats: sound collection format with raw 395-class annotations and machine-learning ground truth format with curated 200-class labels. *(p.9)*
- Baselines use 1 s log-mel patches; short clips are concatenated to 1 s, long clips are sliced with 50% overlap, and patch scores are averaged across patches to form clip-level predictions. *(p.14)*
- Validation is done at clip level, not patch level, because patch-level validation with inherited weak labels produced misleading results. *(p.14)*
- PR-AUC is used for training selection because PR curves are more informative for imbalanced data; built-in TensorFlow PR-AUC is used instead of mAP for simplicity. *(p.14)*

## Figures of Interest
- **Fig. 1 (p.4):** End-to-end FSD50K creation pipeline and color-coded automatic/manual/processing stages.
- **Fig. 2 (p.6):** Training phase page showing ontology hierarchy, class description, URI, examples, siblings, and FAQ.
- **Fig. 3 (p.6):** Validation phase page with clip cards, spectrograms, and PP/PNP/NP/U response choices.
- **Table II (p.7):** Response definitions for PP, PNP, NP, U.
- **Table III (p.7):** Annotation strategy by class difficulty: easy 77, medium 100, difficult 218.
- **Algorithm 1 (p.8):** Candidate evaluation set allocation over 113 classes using uploader ranking and class targets.
- **Fig. 4 (p.9):** Ontology exploration table used during refinement.
- **Table IV (p.9):** Main FSD50K statistics for total/dev/eval.
- **Fig. 5 (p.10):** Label-count distributions for dev and eval, showing eval has more labels due to curation.
- **Fig. 6 (p.10):** Clip length distributions; eval clips tend to be longer by design.
- **Table V (p.13):** FSD50K versus AudioSet properties, including waveform vs features and SNR comparison.
- **Table VI (p.15):** Baseline model performance.
- **Fig. 7 (p.16):** Per-class AP for VGG-like and CRNN, showing strong classes and weak classes.
- **Table VII (p.17):** Candidate validation set statistics and PR-AUC drops.
- **Fig. 8 (p.18):** Learning curves showing validation/evaluation mismatch for contaminated splits and close agreement for proposed `val`.
- **Algorithm 2 (p.19):** Candidate validation allocation using uploader-per-class ranking.
- **Table VIII (p.20):** Candidate validation set: 4,170 clips, 9.9 h, 2,224 uploaders.

## Results Summary
FSD50K is smaller than AudioSet but provides waveform audio, CC licensing, explicit metadata, and an exhaustively labeled evaluation set. The VGG-like baseline achieves the best mAP and d' despite being smaller and less modern than larger off-the-shelf vision architectures; DenseNet-121 is close, and CRNN is best for lwlrap. The split study shows that random and iterative-stratification validation sets can produce inflated validation scores when train/validation share uploaders/classes, while the proposed validation split makes validation a better proxy for evaluation. *(p.13-p.17)*

## Limitations
Label noise remains, especially missing Present labels in development data due to nomination-system limits, ambiguous classes, finite vocabulary, and out-of-vocabulary sound events. *(p.11-p.12)* Class imbalance exists because Freesound class availability, clip length, and ontology hierarchy are uneven. *(p.12)* Development data can be biased by large uploaders in some classes, e.g. musical instruments such as Trumpet. *(p.12)* The 200-class vocabulary merges some leaf nodes into parents and loses specificity such as Blender/Chopping/Toothbrush into Domestic sounds/home sounds. *(p.12)* Freesound recordings may not fully match real-world adverse conditions; some are carefully recorded or purpose-generated sound-design material. *(p.11)*

## Arguments Against Prior Work
- AudioSet is large but its official release is feature-only and original YouTube audio may disappear or be hard to retrieve legally. *(p.1, p.13)*
- Pre-AudioSet datasets are short, small, and often use k-fold setups; post-AudioSet datasets are often domain-specific or noisy. *(p.2-p.3)*
- Standard random or iterative-stratification validation splits do not preserve uploader non-divisibility and can create contamination. *(p.15-p.17, p.19)*
- Off-the-shelf larger computer-vision architectures are not automatically superior for FSD50K; audio-informed smaller models perform competitively. *(p.15)*

## Design Rationale
- FSD50K uses weak clip-level labels because clip-level annotation is simpler and cheaper than timestamped event onset/offset annotation, while still useful for supervised sound recognition. *(p.3)*
- Manual annotation is chosen over active-learning/semi-automatic methods for first release label reliability, despite higher cost. *(p.4)*
- Evaluation set quality is prioritized because it defines target benchmark behavior; eval receives exhaustive refinement while development remains correct-but-potentially-incomplete. *(p.3, p.7-p.9)*
- Uploader-aware splits are used to avoid "uploader effect" or "artist effect" contamination analogous to album/artist leakage in music recognition. *(p.7, p.15-p.17)*
- Hierarchical propagation preserves ontology consistency and enables ancestor labels for lower-level events. *(p.20)*

## Testable Properties
- The released dataset should contain 51,197 clips, 200 classes, 108.3 hours, and 7,225 uploaders. *(p.9)*
- The development/evaluation split should contain 40,966 and 10,231 clips respectively. *(p.9)*
- The final vocabulary should contain 144 leaf nodes and 56 intermediate nodes. *(p.9, p.18)*
- Evaluation clips should be exhaustively labeled and therefore absence of labels should imply absence of considered sound events except for human error. *(p.9-p.10)*
- Audio should be mono uncompressed PCM 16-bit 44.1 kHz. *(p.10)*
- The VGG-like baseline should reach around mAP 0.434 and d' 2.167 on the authors' split. *(p.15)*
- Proposed validation split should exhibit near-zero evaluation PR-AUC drop compared with validation, unlike `val_random` and `val_is`. *(p.17-p.18)*

## Relevance to Project
FSD50K is a high-value benchmark for audioprint when the goal is semantic sound-event retrieval, learned embeddings, noisy-label robustness, ontology-aware filtering, or non-music acoustic matching. It is less directly about exact audio fingerprint identity, but its split and contamination analysis is immediately relevant: uploader/recording-source leakage can make audio retrieval and representation evaluations look better than they are.

## Open Questions
- [ ] Can audio fingerprints distinguish exact/near-duplicate Freesound clips without leaking uploader-specific recording environments? *(p.7, p.15-p.17)*
- [ ] How do learned audio embeddings trained on FSD50K transfer to AudioSet or music-heavy corpora given the SNR and source-domain mismatch? *(p.13)*
- [ ] Should audioprint evaluation use FSD50K's `dev/train/val/eval` split directly or construct a fingerprint-specific split with stricter duplicate constraints? *(p.17-p.20)*
- [ ] How much does PP versus PNP label distinction correlate with acoustic source separation difficulty? *(p.6)*

## Related Work Worth Reading
- Gemmeke et al. 2017 AudioSet for ontology and large-scale weak-label contrast. *(p.21)*
- Fonseca et al. 2019 FSDnoisy18k / noisy-label learning. *(p.21-p.22)*
- McFee et al. 2018 adaptive pooling operators for weakly labeled sound event detection. *(p.22)*
- Salamon et al. 2014 UrbanSound taxonomy. *(p.22)*
- Kong et al. 2020 PANNs for large-scale pretrained audio neural networks. *(p.23)*

## Collection Cross-References

### Already in Collection
- [Audio Set: An Ontology and Human-Labeled Dataset for Audio Events](../Gemmeke_2017_AudioSetOntologyHuman-labeled/notes.md) - cited as the ontology and large-scale weak-label benchmark that FSD50K complements with open waveform distribution and a curated evaluation set.
- [CNN Architectures for Large-Scale Audio Classification](../Hershey_2016_CNNArchitecturesLarge-ScaleAudio/notes.md) - cited through the AudioSet CNN baseline lineage; FSD50K uses similar log-mel weak-label CNN framing but compares smaller audio-informed architectures against off-the-shelf vision backbones.
- [PANNs: Large-Scale Pretrained Audio Neural Networks for Audio Pattern Recognition](../Kong_2019_PANNsLarge-ScalePretrainedAudio/notes.md) - cited as a large-scale pretrained audio neural network reference; FSD50K provides an open waveform benchmark that can evaluate or fine-tune AudioSet-pretrained models.
- [ESC: Dataset for Environmental Sound Classification](../Piczak_2015_ESCDatasetEnvironmentalSound/notes.md) - cited as a pre-AudioSet Freesound-derived environmental sound dataset; FSD50K generalizes this style to larger vocabulary and multi-label settings.
- [A Dataset and Taxonomy for Urban Sound Research](../Salamon_2014_DatasetTaxonomyUrbanSound/notes.md) - cited as UrbanSound/UrbanSound8K; FSD50K borrows the Freesound and taxonomy-driven dataset tradition but scales it to 200 classes and explicit label refinement.

### New Leads (Not Yet in Collection)
- McFee et al. (2018) - "Adaptive pooling operators for weakly labeled sound event detection" - relevant for variable-length weak-label clip aggregation.
- Fonseca et al. (2019) - "Learning sound event classifiers from web audio with noisy labels" - relevant predecessor for FSDnoisy18k and label-noise handling.
- Sechidis et al. (2011) - "On the stratification of multi-label data" - relevant baseline split algorithm contrasted with uploader-aware validation splitting.

### Supersedes or Recontextualizes
- [Audio Set: An Ontology and Human-Labeled Dataset for Audio Events](../Gemmeke_2017_AudioSetOntologyHuman-labeled/notes.md) - recontextualizes AudioSet for open waveform benchmarking: same ontology family, but FSD50K trades scale for redistributable audio, detailed label provenance, and exhaustive evaluation labels.

### Conceptual Links (not citation-based)
- [HEAR: Holistic Evaluation of Audio Representations](../Turian_2022_HEARHolisticEvaluationAudio/notes.md) - HEAR evaluates frozen audio representations across tasks; FSD50K contributes a dataset-design and split-contamination blueprint for adding sound-event tasks without optimistic leakage.
- [BEATs: Audio Pre-Training with Acoustic Tokenizers](../Chen_2022_BEATsAudioPre-TrainingAcoustic/notes.md) - BEATs uses semantic audio tokens for AudioSet-style recognition; FSD50K supplies an open waveform dataset where such tokenizers can be evaluated under curated labels and Freesound domain shift.
- [Large-Scale Contrastive Language-Audio Pretraining with Feature Fusion and Keyword-to-Caption Augmentation](../Wu_2022_Large-scaleContrastiveLanguage-AudioPretraining/notes.md) - both depend on weak semantic audio labels and text; FSD50K's Freesound tags/descriptions expose a smaller but cleaner text-audio grounding surface.
- [CLAP: Learning Audio Concepts From Natural Language Supervision](../Elizalde_2022_CLAPLearningAudioConcepts/notes.md) - CLAP-style text-audio retrieval can use FSD50K's labels, tags, and descriptions as an evaluation/reranking target for open sound-event concepts.

### Cited By (in Collection)
- (none found in current collection notes during this pass)
