---
title: "Audio Set: An Ontology and Human-Labeled Dataset for Audio Events"
authors: "Jort F. Gemmeke, Daniel P. W. Ellis, Dylan Freedman, Aren Jansen, Wade Lawrence, R. Channing Moore, Manoj Plakal, Marvin Ritter"
year: 2017
venue: "ICASSP 2017"
doi_url: "https://doi.org/10.1109/ICASSP.2017.7952261"
pages: 5
---

# Audio Set: An Ontology and Human-Labeled Dataset for Audio Events

## Extraction Provenance
Read from local page images `pngs/page-000.png` through `pngs/page-004.png` on 2026-06-10. No PDF text extraction was used as the basis for these notes.

## One-Sentence Summary
Audio Set defines a 632-class hierarchical audio-event ontology and releases a large human-rated YouTube segment dataset for training and evaluating broad acoustic event recognizers. *(p.1-p.4)*

## Problem Addressed
Computer vision benefited from ImageNet-scale labeled datasets, but audio event recognition lacked a comparably broad dataset and ontology for real-world sound categories. *(p.1)* Existing audio-event datasets tended to be small, domain-limited, temporally inconsistent, or taxonomy-specific, making it difficult to train general-purpose recognizers for hundreds of event types. *(p.1)*

## Key Contributions
- Introduces the Audio Set ontology, a manually refined hierarchy of 632 audio event categories with a maximum depth of 6 levels. *(p.2)*
- Defines category-design principles: comprehensive coverage, listener-intuitive names, typical-listener distinguishability, sound-based categories rather than visual/context categories, and shallow enough hierarchy for human annotation. *(p.2)*
- Releases the ontology as JSON, with stable Knowledge Graph MIDs, display names, descriptions, citations, examples, child links, and restriction flags. *(p.2-p.3)*
- Constructs a human-labeled YouTube corpus of 1,789,621 10-second segments totaling 4,971 hours. *(p.4)*
- Provides balanced train and test subsets from disjoint videos with at least 50 positive examples in both subsets for as many classes as possible. *(p.4)*
- Reports a baseline classifier using a large-scale video-topic CNN embedding and a shallow fully connected network, achieving mAP 0.314 and AUC 0.959 over 485 evaluated categories. *(p.4)*

## Study Design
- **Type:** Dataset and ontology construction paper with baseline benchmark. *(p.1-p.4)*
- **Population:** YouTube video segments, each up to 10 seconds long, labeled with one or more Audio Set ontology classes. *(p.3-p.4)*
- **Intervention(s):** Human rating pipeline for candidate segments, plus automatic and metadata-based segment selection methods. *(p.3-p.4)*
- **Comparator(s):** Prior audio taxonomies and datasets including environmental sounds, urban sounds, Audiosentibank, DCASE-style event detection, and acoustic-scene/event corpora. *(p.1-p.2, p.5)*
- **Primary endpoint(s):** Labeled dataset size, ontology coverage, number of classes with enough examples, and baseline classifier mAP/AUC/d-prime. *(p.4)*
- **Secondary endpoint(s):** Rater unanimity, unsure rate, candidate-selection yield, label-count imbalance, and per-category best/worst AP. *(p.3-p.4)*
- **Follow-up:** Continued dataset expansion and improved future releases are planned. *(p.4)*

## Methodology
The ontology was built from a web-scale lexical seed list rather than a researcher-selected domain list. The authors applied a modified Hearst-pattern approach to identify sound hyponyms in terms of the form "X sounds", "X and Y", "X, Y, and other sounds", etc. They then ranked terms by overall frequency and by how exclusively they were identified as sound hyponyms. Terms were resolved to Freebase/Knowledge Graph MIDs as stable identifiers. *(p.2)*

The initial manually assembled hierarchy was refined against existing event lists and taxonomies. The authors removed or changed classes that were too specific, context-dependent, not readily identifiable, or better represented as broader sound classes. The final ontology has 632 categories and at most 6 levels. Example path: Sounds of things -> Vehicle -> Motor vehicle -> Emergency vehicle -> Siren -> Ambulance (siren). *(p.2)*

The JSON ontology record for each category includes `id`, `name`, `description`, `citation-uri`, `examples`, `children`, and `restrictions`. The paper illustrates a full record for "Bird vocalization, bird call, bird song" with child nodes corresponding to "Tweet", "Chirp", and "Squawk". *(p.3)*

The dataset consists of CSV rows with YouTube video identifier, start time, end time, and one or more labels. Segments are 10 seconds long unless the video itself is shorter. Each segment can carry multiple ontology labels. *(p.3)*

Human raters saw 10-second segments containing video and audio but not titles or metadata. For each segment, raters independently marked one or more labels as present, not present, or unsure. Each segment received three ratings, and a majority vote established the overall label; for speed, a third rating was not collected when the first two raters agreed for all labels. *(p.3)*

Candidate segments were selected from automatic video-level annotations, title/metadata keyword search, and content-similarity approaches. Automatic annotation was the strongest candidate source among included labels, while metadata keyword search had lower but still useful yield. Temporal segment selection was usually arbitrary 30 seconds into a video to avoid branding/intro material; for some data it used content analysis such as nearest-neighbor search to manually verified class examples. *(p.4)*

The release contains only positive "present" labels. The construction procedure tries to maximize balance across labels while also preventing multiple segments from the same source video, reducing correlated examples. Candidate segments are iteratively added for least-represented classes, preferring segments with many labels; maximally balanced train/test subsets from disjoint videos are provided. *(p.4)*

For the benchmark, the authors trained a shallow fully connected classifier on top of embeddings from a deep network trained on large-scale generic video-topic labels. They applied the classifier to 1-second frames from each test segment, averaged scores, ranked all segments by category score, and computed average precision, AUC, and d-prime. *(p.4)*

## Key Equations / Statistical Models

No formal equations are presented. The benchmark is specified algorithmically as frame-level classifier scoring followed by segment-level score averaging and category-wise ranking for AP, AUC, and d-prime. *(p.4)*

## Parameters

| Name | Symbol | Units | Default | Range | Page | Notes |
|------|--------|-------|---------|-------|------|-------|
| Ontology class count | C | classes | 632 | - | 1,4 | Structured hierarchical classes. |
| Ontology maximum depth | - | levels | 6 | 1-6 | 2,4 | Designed to remain scannable for human annotators. |
| First/second-level ontology nodes shown | - | nodes | 50 | - | 2-3 | Figure 1 shows top two layers. |
| Categories appearing in multiple places | - | categories | 33 | - | 2 | Non-strict hierarchy; nodes may occur in several places. |
| Starting lexical terms | - | terms | over 3000 | - | 2 | Generated from modified Hearst-pattern mining. |
| Blacklisted categories | - | categories | 56 | - | 3 | Not exposed to labelers because too obscure. |
| Abstract categories | - | categories | 22 | - | 3 | Structural categories not expected as direct labels. |
| Segment duration | - | seconds | 10 | 0-10 | 3 | Full shorter video used if less than 10 seconds. |
| Raters per segment-label | - | raters | 3 | 2-3 | 3 | Third rating skipped when first two agree for all labels. |
| Rater unanimity | - | percent of votes | 76.2 | - | 3 | Unanimous across raters. |
| Unsure response rate | - | percent | 0.5 | - | 3 | Rare unsure judgments. |
| Two-to-one majority decisions | - | percent | 23.6 | - | 3 | Remainder after unanimity and unsure. |
| Released segment count | N | segments | 1789621 | - | 4 | Positive present labels only. |
| Released audio duration | - | hours | 4971 | - | 4 | Total duration of released segments. |
| Classes with at least 100 instances | - | classes | 485 | - | 4 | Used for benchmark. |
| Unbalanced train set size | - | segments | 1771873 | - | 4 | Release train set. |
| Evaluation set size | - | segments | 17748 | - | 4 | Release evaluation/test set. |
| Mean labels per segment | - | labels/segment | 2.7 | - | 4 | Multiple labels allowed. |
| Music prevalence | - | percent of segments | 56 | - | 4 | Music is particularly common. |
| Top class count, Music | - | examples | 1006882 | - | 4 | Figure 3. |
| Speech class count | - | examples | 893911 | - | 4 | Figure 3. |
| Vehicle class count | - | examples | 80422 | - | 4 | Figure 3. |
| Musical Instrument class count | - | examples | 74729 | - | 4 | Figure 3. |
| Guitar class count | - | examples | 30466 | - | 4 | Figure 3. |
| Low-count examples in Fig. 3 | - | examples | 121-127 | 121-127 | 4 | Screech 121, Slap/Zing 123/126, Shatter/Squeak 126/127. |
| Benchmark frame duration | - | seconds | 1 | - | 4 | Classifier applied to 1-second frames. |
| Benchmark evaluated categories | - | categories | 485 | - | 4 | Categories with enough examples. |
| Baseline mAP | mAP | dimensionless | 0.314 | - | 4 | Mean AP across 485 categories. |
| Baseline AUC | AUC | dimensionless | 0.959 | - | 4 | Average AUC across 485 categories. |
| Baseline d-prime | d' | dimensionless | 2.452 | - | 4 | Corresponding class separation. |

## Effect Sizes / Key Quantitative Results

| Outcome | Measure | Value | CI | p | Population/Context | Page |
|---------|---------|-------|----|---|--------------------|------|
| Rater unanimity | percent | 76.2 | - | - | Human rating decisions | 3 |
| Unsure responses | percent | 0.5 | - | - | Human rating decisions | 3 |
| Majority split decisions | percent | 23.6 | - | - | Two-to-one decisions | 3 |
| Automatic annotation candidate yield | present rate | 49% | - | - | Included audio classes | 4 |
| Metadata keyword candidate yield | present rate | 41% | - | - | Metadata-based selection | 4 |
| Metadata yield for classes outside automatic annotations | present rate | 36% | - | - | Non-automatic classes | 4 |
| Released dataset size | segments | 1789621 | - | - | Full released corpus | 4 |
| Released dataset size | hours | 4971 | - | - | Full released corpus | 4 |
| Benchmark mean AP | mAP | 0.314 | - | - | 485 categories | 4 |
| Benchmark mean AUC | AUC | 0.959 | - | - | 485 categories | 4 |
| Benchmark d-prime | d' | 2.452 | - | - | 485 categories | 4 |
| Best AP category | AP/AUC/d' | 0.896 / 0.951 / 2.34 | - | - | Music after light prior correction | 4 |
| Worst AP category | AP/AUC/d' | 0.020 / 0.796 / 1.168 | - | - | Rattle | 4 |

## Methods & Implementation Details
- Ontology categories should be comprehensive, intuitive to a listener, distinguishable by a typical listener, based on sound rather than visual/context clues, and arranged in a hierarchy shallow enough for rapid scanning. *(p.2)*
- Use stable MIDs as primary ontology identifiers; a display name alone is not sufficient because some names can be ambiguous outside their ancestor path. *(p.2-p.3)*
- Keep category descriptions short, usually one or two sentences, and cite Wikipedia/WordNet or other definitions where appropriate. *(p.3)*
- Store example YouTube excerpts for categories when available, except abstract categories. *(p.3)*
- Keep immediate child MIDs in each node to encode the hierarchy. *(p.3)*
- Put "blacklisted" and "Abstract" status in the restrictions field. Blacklisted nodes are not exposed to labelers; Abstract nodes help organize the ontology but are not direct labels. *(p.3)*
- Represent the dataset as CSV with video id, start time, end time, and one or more labels. *(p.3)*
- For human annotation, hide title and metadata from raters to reduce non-audio cue leakage, but still present video and audio. *(p.3)*
- Use majority vote across three raters, with a two-rater early stop when both agree for all labels. *(p.3)*
- Do not include "not present" ratings in the release; the released labels are only positive present labels. *(p.4)*
- Avoid taking more than one segment from any given video when constructing balanced subsets. *(p.4)*
- Select candidate segments iteratively from the least-represented class, preferring candidate segments with more labels, to increase balance and label density. *(p.4)*
- Apply benchmark classifiers to 1-second frames, average frame scores over a segment, and rank all segments per class before computing AP/AUC/d-prime. *(p.4)*

## Figures of Interest
- **Fig. 1 (p.3):** Top two ontology layers, including Human sounds, Animal sounds, Natural sounds, Music, Sounds of things, Source-ambiguous sounds, and Channel/environment/background. This figure is a useful implementation checklist for top-level taxonomy coverage.
- **Fig. 2 (p.3):** Example JSON-like record for "Bird vocalization, bird call, bird song" showing `id`, `name`, `description`, `citation-uri`, `examples`, `children`, and `restrictions`.
- **Fig. 3 (p.4):** Highly imbalanced label-count histogram across 1,789,621 segments. Music and Speech dominate; long-tail categories can have only about 121-127 examples in the illustrated release.

## Results Summary
Audio Set releases a broad ontology and a 1.79M-segment corpus rather than a narrow detection benchmark. The ontology covers 632 categories, while the released data includes at least 100 instances for 485 audio event categories. *(p.1-p.4)* Human labels were relatively reliable for many categories, with unanimous rater agreement in 76.2% of votes and very rare unsure labels, but ambiguous or faint sounds caused errors. *(p.3)*

Candidate selection was essential because randomly sampling YouTube would be inefficient for rare events. Automatic annotations produced the best candidate yield for included categories, metadata search was also useful, and content similarity varied depending on exemplar quality. *(p.4)* The final data remains highly imbalanced because segments can carry multiple labels and common labels such as Music and Speech dominate. *(p.4)*

The simple baseline, trained on video-topic-network embeddings and a shallow fully connected classifier, achieved mAP 0.314 and average AUC 0.959 over 485 classes, indicating that the dataset supports broad audio-event learning but leaves room for better architectures. *(p.4)*

## Limitations
- The paper releases only positive "present" labels, so absence labels and uncertain labels are not part of the dataset. *(p.4)*
- Candidate-selection strategies are imperfect and depend on automatic video annotations, metadata, comments, links, engagement signals, or content-similarity examples. *(p.4)*
- Some categories could not be sufficiently populated and are excluded, blacklisted, abstract, or difficult for current approaches. *(p.3-p.4)*
- Label distribution is highly imbalanced; Music appears in 56% of segments. *(p.4)*
- Spot checks found labeling errors from confusing labels, human error, and faint/non-salient events. *(p.3)*
- Category design intentionally avoids overly expert distinctions, which can limit fine-grained specialized audio tasks. *(p.2)*

## Arguments Against Prior Work
- Prior image recognition had ImageNet-scale data, but audio lacked a comparable comprehensive dataset. *(p.1)*
- Earlier audio-event datasets were often narrow in domain, small in scale, limited in temporal precision, or not intended for hundreds of general sound categories. *(p.1)*
- Flat audio event lists are insufficient; hierarchy helps classifier backoff and human labeling, especially when sounds are ambiguous among subcategories. *(p.2)*
- Some existing taxonomies were too context-dependent or too specialized, such as city ambience labels or very specific clip examples, for a general-purpose audio event ontology. *(p.2)*

## Design Rationale
- Use a hierarchy rather than a flat label list so ambiguous fine-grained sounds can fall back to broader categories and annotators can find terms quickly. *(p.2)*
- Use typical-listener distinguishability so the dataset supports scalable human annotation rather than expert-only distinctions. *(p.2)*
- Use sound-only semantics and avoid categories that rely on visual or context cues, making the labels useful for audio-only recognition. *(p.2)*
- Use stable Knowledge Graph MIDs because display names can be ambiguous and may change. *(p.2-p.3)*
- Use YouTube segments because they provide scale and diversity for real-world audio events. *(p.1, p.3-p.4)*
- Use disjoint videos for train/test subsets to reduce leakage from correlated segments. *(p.4)*

## Testable Properties
- Ontology import code should accept nodes with multiple parents because the hierarchy is not strict and 33 categories appear more than once. *(p.2)*
- Direct training labels should exclude nodes marked blacklisted or Abstract in the restrictions field. *(p.3)*
- Dataset rows should support multi-label segments with an average of about 2.7 labels per segment. *(p.4)*
- Any Audio Set benchmark reproduction should compute segment scores by averaging 1-second frame classifier scores before category-wise ranking. *(p.4)*
- A sanity-check release count should be close to 1,789,621 segments, 4,971 hours, 1,771,873 train segments, and 17,748 evaluation segments. *(p.4)*
- Long-tail-aware code should not assume a balanced class distribution; Music has over 1,006,882 examples while illustrated tail labels can have close to 121 examples. *(p.4)*

## Relevance to Project
Audio Set is a foundational source for pre-trained audio embeddings used in many later audio representation papers. For audioprint, it is relevant both as a source ontology for semantic audio search and as background for models such as VGGish, YAMNet, PANNs, and other AudioSet-pretrained embeddings that might complement exact fingerprinting with event-level or semantic matching.

## Open Questions
- [ ] Does audioprint need Audio Set ontology IDs as metadata alongside exact fingerprint matches? *(p.2-p.3)*
- [ ] Which Audio Set classes are useful for fingerprint retrieval versus semantic filtering or reranking? *(p.3-p.4)*
- [ ] How should a local system handle positive-only labels when training or validating event recognizers? *(p.4)*
- [ ] Can AudioSet-pretrained embeddings improve retrieval for clips that are not exact matches but share scene, instrument, or event content? *(p.4)*

## Related Work Worth Reading
- Krizhevsky et al. 2012, ImageNet-style deep CNN classification inspiration. *(p.1, p.5)*
- Salamon, Jacoby, and Bello 2014, urban sound dataset/taxonomy. *(p.1-p.2, p.5)* -> NOW IN COLLECTION: [A Dataset and Taxonomy for Urban Sound Research](../Salamon_2014_DatasetTaxonomyUrbanSound/notes.md)
- Sager et al. 2016, Audiosentibank large-scale semantic ontology. *(p.1, p.5)*
- Stowell et al. 2015 and Mesaros et al. 2016, acoustic scene/event classification datasets and DCASE task lineage. *(p.1, p.5)*
- Hershey et al. 2017, CNN architectures for large-scale audio classification, a direct Audio Set benchmark successor. *(p.4-p.5)*

## Collection Cross-References

### Already in Collection
- [CNN Architectures for Large-Scale Audio Classification](../Hershey_2016_CNNArchitecturesLarge-ScaleAudio/notes.md) - cited as the direct baseline successor using Audio Set transfer and reporting the same 0.314 / 0.959 / 2.452 baseline numbers as the dataset paper.
- [A Dataset and Taxonomy for Urban Sound Research](../Salamon_2014_DatasetTaxonomyUrbanSound/notes.md) - cited as an urban sound dataset/taxonomy predecessor for AudioSet's broader ontology and labeled audio-event corpus.

### New Leads (Not Yet in Collection)
- Sager et al. (2016) - "Audiosentibank: Large-scale semantic ontology of acoustic concepts for audio content analysis" - neighboring semantic audio ontology.
- Stowell et al. (2015) and Mesaros et al. (2016) - acoustic-scene/event benchmark lineage.

### Now in Collection (previously listed as leads)
- [A Dataset and Taxonomy for Urban Sound Research](../Salamon_2014_DatasetTaxonomyUrbanSound/notes.md) - Provides the urban-sound taxonomy and UrbanSound/UrbanSound8K datasets that AudioSet recontextualizes as a smaller, domain-specific predecessor to a broad audio-event ontology.

### Supersedes or Recontextualizes
- (none)

### Cited By (in Collection)
- [Now Playing: Continuous Low-Power Music Recognition](../Arcas_2017_NowPlayingContinuousLow-power/notes.md) - cites Audio Set for detector/noise training data lineage and low-power recognition context.
- [Neural Audio Fingerprint for High-Specific Audio Retrieval Based on Contrastive Learning](../Chang_2020_NeuralAudioFingerprintHigh-specific/notes.md) - cites Audio Set as a background/noise source in robustness training.
- [Look, Listen, and Learn More: Design Choices for Deep Audio Embeddings](../Cramer_2019_LookListenLearnMore/notes.md) - cites Audio Set as the source dataset and ontology for L3-Net subset construction and embedding pretraining.
- [CLAP: Learning Audio Concepts From Natural Language Supervision](../Elizalde_2022_CLAPLearningAudioConcepts/notes.md) - cites Audio Set as the large audio ontology and source behind PANN pretraining.
- [Audio Fingerprinting with Holographic Reduced Representations](../Fujita_2024_AudioFingerprintingHolographicReduced/notes.md) - cites Audio Set in the learned audio fingerprinting background.
- [Unsupervised Learning of Semantic Audio Representations](../Jansen_2017_UnsupervisedLearningSemanticAudio/notes.md) - uses Audio Set as the training/evaluation corpus for semantic triplet embeddings.
- [PANNs: Large-Scale Pretrained Audio Neural Networks for Audio Pattern Recognition](../Kong_2019_PANNsLarge-ScalePretrainedAudio/notes.md) - uses Audio Set as the core pretraining dataset and label ontology.
- [Contrastive Learning of General-Purpose Audio Representations](../Saeed_2020_ContrastiveLearningGeneral-PurposeAudio/notes.md) - uses Audio Set-style pretraining as the basis for broad audio representation learning.
- [FSD50K: An Open Dataset of Human-Labeled Sound Events](../Fonseca_2021_FSD50KOpenDatasetHuman-labeled/notes.md) - cites AudioSet as the ontology and feature-only large-scale benchmark that FSD50K complements with open waveform distribution and exhaustive evaluation labels.
- [FMA: A Dataset for Music Analysis](../Defferrard_2016_FMADatasetMusicAnalysis/notes.md) - cites AudioSet as a large audio dataset comparator while contrasting FMA's directly redistributable music-audio benchmark design.

### Conceptual Links (not citation-based)
- [Transfer Learning and Bias Correction with Pre-trained Audio Embeddings](../Wang_2023_TransferLearningBiasCorrection/notes.md) - Strong connection: Wang et al. studies bias and cross-domain instability in AudioSet-derived fixed embeddings, making Audio Set's ontology design, positive-only labels, and long-tailed YouTube data important upstream context.
- [PANNs: Large-Scale Pretrained Audio Neural Networks for Audio Pattern Recognition](../Kong_2019_PANNsLarge-ScalePretrainedAudio/notes.md) - Strong connection: PANNs operationalizes Audio Set as a large supervised pretraining corpus with concrete CNN architectures, balancing, mixup, and downstream transfer.
- [Look, Listen, and Learn More: Design Choices for Deep Audio Embeddings](../Cramer_2019_LookListenLearnMore/notes.md) - Strong connection: Cramer et al. uses AudioSet subsets to test whether matching pretraining content to downstream tasks improves self-supervised embedding transfer.
- [CLAP: Learning Audio Concepts From Natural Language Supervision](../Elizalde_2022_CLAPLearningAudioConcepts/notes.md) - Moderate connection: CLAP shows that AudioSet-derived text/title/class pseudo-pairs can be noisy for audio-language training, complementing Audio Set's positive-label ontology focus.
- [FSD50K: An Open Dataset of Human-Labeled Sound Events](../Fonseca_2021_FSD50KOpenDatasetHuman-labeled/notes.md) - Strong connection: FSD50K reuses the AudioSet ontology but changes the benchmark contract by distributing waveforms, recording label provenance, and curating an exhaustive evaluation set.
