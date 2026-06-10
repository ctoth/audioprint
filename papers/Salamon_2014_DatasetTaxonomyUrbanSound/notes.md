---
title: "A Dataset and Taxonomy for Urban Sound Research"
authors: "Justin Salamon, Christopher Jacoby, Juan Pablo Bello"
year: 2014
venue: "ACM Multimedia"
doi_url: "https://doi.org/10.1145/2647868.2655045"
pages: 4
---
# A Dataset and Taxonomy for Urban Sound Research

## One-Sentence Summary
This paper introduces the Urban Sound Taxonomy, the UrbanSound dataset, and the UrbanSound8K short-clip benchmark, then studies dataset challenges with MFCC-based baseline classification experiments. *(p.1-p.4)*

## Problem Addressed
Urban sound research lacked both a common vocabulary/taxonomy and a sufficiently large, real-world, annotated dataset. Previous work used movie/TV tracks, specific environments such as elevators or offices, commercial/proprietary datasets, or small field-recording collections, making results hard to compare. *(p.1)* The paper addresses these barriers by defining an urban-source taxonomy and publishing UrbanSound plus UrbanSound8K. *(p.1-p.4)*

## Key Contributions
- Defines an urban sound taxonomy focused on sources rather than acoustic scenes, with four top-level groups: human, nature, mechanical, and music. *(p.1-p.2)*
- Builds the taxonomy from previous soundscape research and over 370,000 New York City 311 noise complaints from 2010 onward, emphasizing low-level source categories relevant to urban research. *(p.1-p.2)*
- Publishes UrbanSound: 1,302 Freesound field recordings totaling just over 27 hours, manually labeled with 3,075 sound occurrences and 18.5 hours of labeled audio. *(p.2)*
- Publishes UrbanSound8K: 8,732 labeled short slices totaling 8.75 hours across 10 classes and 10 folds for comparable classification experiments. *(p.2-p.3)*
- Reports baseline classification experiments showing slice duration, class timbre similarity, temporal dynamics, and background salience materially affect performance. *(p.3-p.4)*

## Study Design
- **Type:** Dataset and taxonomy paper with baseline classification experiments. *(p.1-p.4)*
- **Population:** Freesound field recordings containing urban sounds, especially classes selected from frequent 311 noise complaints and urban sound-source categories. *(p.2)*
- **Intervention(s):** Taxonomy design, Freesound search/download, manual audio and metadata review, Audacity labeling of sound occurrence start/end times and subjective salience, construction of UrbanSound and UrbanSound8K. *(p.2-p.3)*
- **Comparator(s):** MFCC-based classifiers compared across algorithms, slice durations, classes, and foreground/background salience. *(p.3-p.4)*
- **Primary endpoint(s):** Average 10-fold classification accuracy. *(p.3-p.4)*
- **Secondary endpoint(s):** Per-class accuracy, accuracy versus slice duration, class confusion patterns, and foreground/background salience effects. *(p.3-p.4)*
- **Follow-up:** The authors identify temporal-scale sensitivity, timbre-similarity confusions, and background interference as future research directions. *(p.4)*

## Methodology
The taxonomy is source-centered. It intentionally avoids classifying entire scenes such as street or park when the research target is source identity such as horn, engine idling, or bird tweet. Leaves are designed to be low-level and unambiguous, and some leaves can be shared by multiple higher-level classes where appropriate. The authors treat the taxonomy as a living resource because possible urban sound sources are effectively unbounded. *(p.1-p.2)*

For UrbanSound, the authors selected 10 low-level classes from the taxonomy: air conditioner, car horn, children playing, dog bark, drilling, engine idling, gun shot, jackhammer, siren, and street music. Children playing and gun shot were added for variety; the other classes were selected due to high frequency in urban noise complaints. *(p.2)*

The dataset workflow used Freesound search results for each class name. Initial downloads exceeded 3,000 recordings and about 60 hours. Manual listening and metadata inspection kept actual field recordings where the target sound was present, leaving 1,302 recordings totaling just over 27 hours. Audacity was then used to label start/end times of every target occurrence and a subjective salience label indicating foreground or background. This produced 3,075 labeled occurrences and 18.5 hours of labeled audio. *(p.2)*

UrbanSound8K was built for source identification. The authors used earlier evidence that 4-second clips were sufficient for human environmental sound identification and therefore limited maximum occurrence duration to 4 seconds. Longer occurrences were segmented into 4-second slices using a 2-second hop. To avoid class imbalance, they limited each class to 1,000 slices, producing 8,732 labeled slices and 8.75 hours. Slices were grouped into 10 folds so slices from the same Freesound recording remain in the same fold while the number of slices per class per fold remains balanced. *(p.2-p.3)*

## Key Equations / Statistical Models
No formal equations are presented. The baseline pipeline can be represented as:

$$
x = [s_1(MFCC), s_2(MFCC), \ldots, s_{15}(MFCC)] \in \mathbb{R}^{225}
$$

Where 15 summary statistics are computed over per-frame MFCC features: minimum, maximum, median, mean, variance, skewness, kurtosis, and mean/variance of first and second derivatives, yielding 225 features per slice. This equation is reconstructed from the implementation description. *(p.3)*

$$
\hat{y} = f(x), \quad f \in \{J48, kNN, RandomForest500, SVM_{RBF}, ZeroR\}
$$

Where \(f\) is one of five Weka classifiers evaluated with 10-fold cross-validation. The authors use default classifier parameter settings and correlation-based attribute selection within each fold. *(p.3)*

## Parameters
| Name | Symbol | Units | Default | Range | Page | Notes |
|------|--------|-------|---------|-------|------|-------|
| Top-level taxonomy groups | - | groups | 4 | - | p.1 | Human, nature, mechanical, music. |
| NYC 311 complaints examined | - | complaints | over 370000 | - | p.2 | Used to prioritize relevant sound sources. |
| Freesound recordings initially downloaded | - | recordings | over 3000 | - | p.2 | About 60 hours before filtering. |
| Freesound source repository size | - | recordings | over 160000 | - | p.2 | User-uploaded Creative Commons recordings. |
| UrbanSound recordings | N | recordings | 1302 | - | p.2 | Full-length field recordings. |
| UrbanSound total duration | T | hours | just over 27 | - | p.1-p.2 | Audio in the original Freesound format. |
| UrbanSound labeled occurrences | N | occurrences | 3075 | - | p.2 | Manual sound occurrence labels. |
| UrbanSound labeled duration | T | hours | 18.5 | - | p.1-p.2 | Labeled audio across occurrences. |
| UrbanSound classes | C | classes | 10 | - | p.2 | air conditioner, car horn, children playing, dog bark, drilling, engine idling, gun shot, jackhammer, siren, street music. |
| UrbanSound8K slices | N | slices | 8732 | - | p.3 | Short benchmark subset. |
| UrbanSound8K duration | T | hours | 8.75 | - | p.3 | Total sliced audio. |
| Maximum slice duration | T_max | seconds | 4 | 1-10 tested | p.3 | Longer occurrences split with 2 s hop. |
| Slice hop size | H | seconds | 2 | - | p.3 | Used for segmenting longer occurrences. |
| Class slice cap | - | slices/class | 1000 | - | p.3 | Avoids large class imbalance. |
| Cross-validation folds | K | folds | 10 | - | p.3 | Same Freesound recording assigned to one fold. |
| MFCC frame size | - | ms | 23.2 | - | p.3 | Per-frame extraction. |
| MFCC frame overlap | - | percent | 50 | - | p.3 | Per-frame extraction. |
| Mel bands | - | bands | 40 | - | p.3 | Between 0 and 22050 Hz. |
| MFCC coefficients retained | - | coefficients | 25 | - | p.3 | No pre-emphasis or liftering. |
| Feature dimension | d | features | 225 | - | p.3 | Summary statistics over MFCCs. |
| Random forest size | - | trees | 500 | - | p.3 | One classifier in evaluation. |
| k-NN neighbor count | k | neighbors | 5 | - | p.3 | One classifier in evaluation. |
| Statistical significance threshold | p | - | 0.001 | - | p.3 | Paired t-test for classifier differences. |

## Effect Sizes / Key Quantitative Results
| Outcome | Measure | Value | CI | p | Population/Context | Page |
|---------|---------|-------|----|---|--------------------|------|
| UrbanSound labeled audio | duration | 18.5 h | - | - | 3,075 occurrences | p.1-p.2 |
| UrbanSound8K benchmark | duration | 8.75 h | - | - | 8,732 slices | p.3 |
| Human 4-second identification from cited prior work | accuracy | 82% | - | - | Basis for 4 s slice duration | p.2 |
| Classifier differences except top two | paired t-test | significant | - | p < 0.001 | 5 classifiers | p.3 |
| SVM 6 s vs 4 s slice duration | difference | not statistically significant | - | - | Supports 4 s choice | p.3 |
| Below 4 s slice duration | accuracy trend | significantly lower | - | - | Accuracy decreases below 4 s | p.3 |

## Methods & Implementation Details
- Taxonomy leaves should name concrete sources such as car horn, engine, or jackhammer rather than broad scene labels. *(p.1-p.2)*
- Use complaint data or application-specific demand data to prioritize sound classes rather than purely aesthetic taxonomy construction. *(p.2)*
- Store occurrence-level labels with start time, end time, source class, and subjective salience foreground/background. *(p.2)*
- When slicing events into benchmark clips, keep all slices from the same source recording in one fold to avoid inflated accuracy from train/test leakage. *(p.3)*
- Generate folds while balancing slices per fold for each class. *(p.3)*
- Use MFCCs from Essentia, 23.2 ms windows, 50% overlap, 40 Mel bands from 0 to 22050 Hz, 25 MFCCs, no pre-emphasis, no liftering, and 15 summary statistics for 225-dimensional vectors. *(p.3)*
- Use Weka with correlation-based attribute selection inside each fold and default classifier parameters for J48, k-NN, random forest, RBF SVM, and ZeroR. *(p.3)*
- Interpret errors by class-pair timbre similarity and temporal dynamics, not just aggregate accuracy. *(p.4)*

## Figures of Interest
- **Fig. 1 (p.2):** Urban Sound Taxonomy. Important as a schema for source-level acoustic categories and shared leaves.
- **Fig. 2 (p.3):** Per-class UrbanSound8K occurrence duration and slice counts split by foreground/background salience.
- **Fig. 3 (p.3):** Classification accuracy versus maximum slice duration, by classifier and by class for SVM.
- **Fig. 4 (p.4):** SVM accuracy by salience, showing foreground/background labels materially affect class performance.

## Results Summary
The paper validates 4-second clips as a practical UrbanSound8K duration. Performance remains stable from 10 seconds to 6 seconds and starts decreasing afterward; for the top SVM classifier, 6 seconds versus 4 seconds is not statistically significant, while below 4 seconds becomes significantly worse. Different classes respond differently to slice duration: gun shot and siren can be identified at short temporal scales, while street music and children playing degrade monotonically, suggesting multi-scale temporal analysis is useful. *(p.3-p.4)*

The SVM confusion matrix shows three main confused class pairs: air conditioners versus idling engines, jackhammers versus drills, and children versus street music. The paper attributes these to timbre similarity, harmonic tones, and complex audio mixtures. It argues that MFCC bag-of-frames representations fail especially on wide-band and noise-like continuous sounds, motivating future models that better capture temporal dynamics of energy and timbre. *(p.4)*

Foreground/background salience affects performance. Foreground-labeled slices generally score better than background-labeled slices, except sirens, likely because siren frequency content is designed to avoid overlap with most sources. The salience result highlights real background noise as an important urban-sound recognition challenge. *(p.4)*

## Limitations
- UrbanSound has only 10 classes in its first iteration, because manual labeling is costly. *(p.2)*
- The taxonomy is explicitly incomplete and expected to evolve with community input. *(p.2)*
- UrbanSound audio is provided in its original Freesound format, so sample rates, codecs, and recording quality can vary. *(p.2)*
- The paper does not search for optimal classifier parameters; defaults are used to study dataset characteristics. *(p.3)*
- The salience experiment cannot quantify interference effects exactly because salience labels are subjective. *(p.4)*
- MFCC bag-of-frames baselines are weak for temporal dynamics and wide-band/noise-like continuous sounds. *(p.4)*

## Arguments Against Prior Work
- Scene-level environmental labels such as street or park are too broad when the goal is identifying sound sources such as car horn, engine idling, or bird tweet. *(p.1)*
- Prior urban-sound datasets were small, proprietary, or tied to non-field-recording sources, limiting large-scale comparative research. *(p.1)*
- Broad soundscape taxonomies only partially address urban sound-source analysis needs. *(p.1)*
- Static MFCC summaries do not adequately model temporal dynamics or distinguish timbre-similar noisy sources. *(p.4)*

## Design Rationale
- Taxonomy construction uses four top-level groups and low-level leaves to make labels comparable and avoid ambiguous semantic levels. *(p.1-p.2)*
- NYC 311 complaints ground the class choices in real urban nuisance and monitoring applications. *(p.2)*
- Freesound provides field recordings under Creative Commons licenses and enough scale for real-world acoustic diversity. *(p.2)*
- UrbanSound8K uses 4-second clips because prior human recognition results suggested 4 seconds sufficed, and the paper's experiments showed 4 seconds is not significantly worse than 6 seconds for SVM. *(p.2-p.3)*
- The 10-fold split is part of the dataset release so future results can be compared without leakage or custom split artifacts. *(p.3)*

## Testable Properties
- UrbanSound should contain 1,302 full recordings, 3,075 labeled occurrences, and 18.5 hours of labeled audio. *(p.2)*
- UrbanSound8K should contain 8,732 slices, 8.75 hours, 10 classes, and 10 folds. *(p.3)*
- UrbanSound8K class labels should include air conditioner, car horn, children playing, dog bark, drilling, engine idling, gun shot, jackhammer, siren, and street music. *(p.2)*
- All slices from a single Freesound source recording must be assigned to the same fold. *(p.3)*
- A baseline feature vector should have dimension 225 when using the described MFCC statistics. *(p.3)*
- SVM accuracy should show class-pair confusions for air conditioner/engine idling, jackhammer/drilling, and children/street music. *(p.4)*
- Foreground salience should usually improve accuracy relative to background salience, with siren as a plausible exception. *(p.4)*

## Relevance to Project
UrbanSound8K is a standard environmental/urban audio benchmark used by many modern audio embeddings. For audioprint, it is useful for testing whether learned representations or retrieval/reranking layers preserve source identity under short clips, background interference, and timbre-similar confusion pairs. The fold design is also a concrete warning for avoiding leakage when source recordings yield multiple query/database slices.

## Open Questions
- [ ] Should audioprint treat UrbanSound8K as semantic classification, query-by-example retrieval, or both?
- [ ] Can an exact or near-exact fingerprinting system distinguish the known timbre-confusion pairs without semantic labels?
- [ ] Should salience labels be used to build foreground/background robustness tests?
- [ ] Do modern pretrained embeddings still degrade below 4-second clip durations on these classes?

## Related Work Worth Reading
- Piczak (2015), ESC: another public environmental-sound dataset directly referenced by later embedding papers. *(p.1-p.4)*
- Brown, Kang, and Gjestland (2011): soundscape preference standardization background for taxonomy. *(p.4)*
- Schaffer (1993), The Soundscape: conceptual source for soundscape taxonomy work. *(p.4)*
- Bogdanov et al. (2013), Essentia: feature extraction library used for the baseline. *(p.3-p.4)*
- Hall et al. (2009), Weka: classifier toolkit used for baseline experiments. *(p.3-p.4)*

## Collection Cross-References

### Already in Collection
- (none found among cited references)

### New Leads (Not Yet in Collection)
- Bogdanov et al. (2013) - "ESSENTIA: an open-source library for sound and music analysis" - feature extraction toolkit used for the MFCC baseline.
- Hall et al. (2009) - "The WEKA data mining software: an update" - classifier toolkit used for baseline evaluation.
- Giannoulis et al. (2013) - "A database and challenge for acoustic scene classification and event detection" - related acoustic scene/event challenge dataset context.

### Cited By (in Collection)
- [Audio Set: An Ontology and Human-Labeled Dataset for Audio Events](../Gemmeke_2017_AudioSetOntologyHuman-labeled/notes.md) - cites UrbanSound as an urban-sound taxonomy/dataset predecessor.
- [Look, Listen, and Learn More: Design Choices for Deep Audio Embeddings](../Cramer_2019_LookListenLearnMore/notes.md) - uses UrbanSound8K as a downstream benchmark for L3-Net design choices.
- [BYOL for Audio: Self-Supervised Learning for General-Purpose Audio Representation](../Niizumi_2021_BYOLAudioSelf-SupervisedLearning/notes.md) - evaluates BYOL-A transfer on UrbanSound8K.
- [AudioCLIP: Extending CLIP to Image, Text and Audio](../Guzhov_2021_AudioCLIPExtendingCLIPImage/notes.md) - reports supervised, zero-shot, and text-audio querying results on UrbanSound8K.
- [CLAP: Learning Audio Concepts From Natural Language Supervision](../Elizalde_2022_CLAPLearningAudioConcepts/notes.md) - reports UrbanSound8K zero-shot classification.
- [Large-Scale Contrastive Language-Audio Pretraining with Feature Fusion and Keyword-to-Caption Augmentation](../Wu_2022_Large-scaleContrastiveLanguage-AudioPretraining/notes.md) - reports UrbanSound8K zero-shot classification.
- [Zero-Shot Audio Classification via Semantic Embeddings](../Xie_2020_Zero-ShotAudioClassificationSemantic/notes.md) - cites UrbanSound as an audio-classification dataset reference.

### Supersedes or Recontextualizes
- (none)

### Conceptual Links (not citation-based)
- [ESC: Dataset for Environmental Sound Classification](../Piczak_2015_ESCDatasetEnvironmentalSound/notes.md) - strong dataset-design link: both are short public Freesound-derived environmental sound benchmarks with leakage-aware folds and simple MFCC-family baselines.
- [Audio Set: An Ontology and Human-Labeled Dataset for Audio Events](../Gemmeke_2017_AudioSetOntologyHuman-labeled/notes.md) - strong ontology/dataset link: AudioSet scales the taxonomy-and-dataset idea to hundreds of classes and YouTube segments, while UrbanSound focuses on urban source-level taxonomy and hand-labeled occurrences.
- [Look, Listen, and Learn More: Design Choices for Deep Audio Embeddings](../Cramer_2019_LookListenLearnMore/notes.md) - moderate benchmark link: Cramer uses UrbanSound8K to test learned audio embeddings and confirms that representation design choices materially affect downstream environmental sound accuracy.
- [AudioCLIP: Extending CLIP to Image, Text and Audio](../Guzhov_2021_AudioCLIPExtendingCLIPImage/notes.md) - moderate benchmark link: AudioCLIP uses UrbanSound8K to evaluate supervised, zero-shot, and text-audio querying behavior for a multimodal embedding model.
