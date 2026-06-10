---
title: "ESC: Dataset for Environmental Sound Classification"
authors: "Karol J. Piczak"
year: 2015
venue: "ACM Multimedia"
doi_url: "https://doi.org/10.1145/2733373.2806390"
pages: 4
---
# ESC: Dataset for Environmental Sound Classification

## One-Sentence Summary
This paper introduces the ESC family of environmental-sound datasets, with balanced labeled clips for 50 classes, a smaller 10-class benchmark, a large unlabeled Freesound-derived companion set, and baseline human and classical-feature classifier results. *(p.1-p.4)*

## Problem Addressed
Environmental sound classification lagged speech and music research partly because public datasets were scarce, fragmented, small, overly specific, or proprietary, making reproducible comparison difficult. *(p.1)* The paper addresses this by publishing a unified dataset, estimating human classification accuracy, benchmarking simple MFCC/zero-crossing classifiers, and providing a Jupyter notebook plus source code for replicating the analysis. *(p.1)*

## Key Contributions
- Defines ESC-50: 2,000 labeled 5-second clips, 50 balanced classes, 40 clips per class, grouped into 5 major categories. *(p.2)*
- Defines ESC-10: a simpler 10-class proof-of-concept subset selected from ESC-50 and grouped into transient/percussive, harmonic, and unstructured/noise/soundscape categories. *(p.2)*
- Defines ESC-US: 250,000 unlabeled 5-second Freesound field-recording excerpts intended for unsupervised pretraining, generative modeling, clustering, manifold learning, and weak supervision. *(p.2)*
- Reports human reference accuracy of 95.7% on ESC-10 and 81.3% on ESC-50 from crowd classifications. *(p.2)*
- Reports baseline machine classification using zero-crossing rate and MFCC summary features with k-NN, random forest, and linear SVM, including per-fold and per-class behavior. *(p.3-p.4)*

## Study Design
- **Type:** Dataset paper with crowd-labeling validation and baseline supervised classification experiments. *(p.1-p.4)*
- **Population:** Publicly available Freesound recordings selected for 50 environmental sound classes; the labeled corpus contains 2,000 clips. *(p.1-p.2)*
- **Intervention(s):** Manual search, individual author evaluation/verification, event annotation, extraction of 5-second clips, format normalization, and 5-fold split construction. *(p.2)*
- **Comparator(s):** Human crowd accuracy versus k-NN, random forest, and SVM baselines using hand-designed audio features. *(p.2-p.4)*
- **Primary endpoint(s):** Classification accuracy on ESC-10 and ESC-50. *(p.2-p.4)*
- **Secondary endpoint(s):** Per-class recall, per-fold variability, qualitative difficulty groups, and impact of dataset/class ambiguity. *(p.3-p.4)*
- **Follow-up:** The paper points to a newer CNN-based evaluation by the author and suggests expanding ESC-US and deeper model experiments. *(p.4)*

## Methodology
The labeled dataset was built from Freesound recordings. For target classes, search results were manually evaluated, the author annotated audio fragments containing the target event, 5-second event clips were extracted with shorter events padded with silence, and all samples were normalized to 44.1 kHz mono Ogg Vorbis at 192 kbit/s. Clips from the same original source file were kept in the same cross-validation fold to reduce leakage. *(p.2)*

For human accuracy, crowd workers classified sound clips from the labeled datasets by choosing among 10 or 50 labels. Participants were paid a flat fee per 10 classifications; CrowdFlower prescreening and random quality-control questions were used, potential outliers were assessed manually, and a small number of entries were removed. About 4,000 judgments were collected for each dataset, averaging around a dozen human entries per individual clip for ESC-10 and two for ESC-50. *(p.2)*

For machine baselines, the paper extracted zero-crossing rate and MFCCs per clip. MFCCs were computed with librosa defaults, giving 11.6 ms frames. The 0th MFCC was discarded; the first 12 MFCCs and zero-crossing rate were summarized with mean and standard deviation across frames. The resulting feature vectors were used with k-nearest neighbors, random forest, and linear-kernel SVM under 5-fold cross-validation. *(p.3)*

## Key Equations / Statistical Models
No formal equations are presented. The main implicit model is a supervised multiclass classification pipeline:

$$
\hat{y} = f(\mu(zcr), \sigma(zcr), \mu(mfcc_1), \sigma(mfcc_1), \ldots, \mu(mfcc_{12}), \sigma(mfcc_{12}))
$$

Where \(f\) is k-NN, random forest, or linear SVM; \(zcr\) is frame-level zero-crossing rate; and \(mfcc_i\) are the first 12 nonzero MFCC coefficients after discarding coefficient 0. This is reconstructed from the implementation description rather than written as an equation by the author. *(p.3)*

## Parameters
| Name | Symbol | Units | Default | Range | Page | Notes |
|------|--------|-------|---------|-------|------|-------|
| ESC-50 labeled clips | N | clips | 2000 | - | p.1-p.2 | Main labeled corpus. |
| ESC-50 classes | C | classes | 50 | - | p.1-p.2 | 40 clips per class. |
| ESC-50 clips per class | - | clips/class | 40 | - | p.2 | Strict class balance was maintained. |
| ESC major categories | - | groups | 5 | - | p.2 | animal, natural/water, human non-speech, interior/domestic, exterior/urban. |
| ESC-10 classes | C | classes | 10 | - | p.2 | Selected from ESC-50 as a simpler proof-of-concept benchmark. |
| ESC-US unlabeled excerpts | N | clips | 250000 | - | p.2 | 5-second clips from Freesound recordings tagged field recording. |
| Clip duration | T | seconds | 5 | - | p.2 | Shorter events padded with silence for labeled clips. |
| Audio sample rate | fs | kHz | 44.1 | - | p.2 | Unified output format. |
| Audio channels | - | channels | 1 | - | p.2 | Single-channel audio. |
| Audio codec bitrate | - | kbit/s | 192 | - | p.2 | Ogg Vorbis compression. |
| Cross-validation folds | K | folds | 5 | - | p.2-p.3 | Source-file grouping enforced. |
| Human judgments per dataset | - | judgments | about 4000 | - | p.2 | For ESC-10 and ESC-50 human validation. |
| MFCC frame length | - | ms | 11.6 | - | p.3 | librosa default settings. |
| MFCC coefficient 0 | c0 | - | discarded | - | p.3 | First 12 remaining MFCCs used. |
| MFCC coefficients used | - | coefficients | 12 | - | p.3 | Summarized by mean and standard deviation. |
| Feature statistics per coefficient | - | statistics | 2 | - | p.3 | Mean and standard deviation. |

## Effect Sizes / Key Quantitative Results
| Outcome | Measure | Value | CI | p | Population/Context | Page |
|---------|---------|-------|----|---|--------------------|------|
| Human ESC-10 classification | accuracy | 95.7% | - | - | CrowdFlower participants | p.2 |
| Human ESC-50 classification | accuracy | 81.3% | - | - | CrowdFlower participants | p.2 |
| ESC-50 recall range | recall | 34.1% to almost 100% | - | - | Washing machine noise to crying babies | p.2 |
| ESC-10 k-NN baseline | accuracy | 66.7% | - | - | 5-fold CV | p.3 |
| ESC-10 random forest baseline | accuracy | 72.7% | - | - | 5-fold CV | p.3 |
| ESC-10 SVM baseline | accuracy | 67.5% | - | - | 5-fold CV | p.3 |
| ESC-50 random forest baseline | accuracy | 44.3% | - | - | 5-fold CV | p.4 |
| ESC-50 SVM baseline | accuracy | 39.6% | - | - | 5-fold CV | p.4 |
| ESC-50 k-NN baseline | accuracy | 32.2% | - | - | 5-fold CV | p.4 |

## Methods & Implementation Details
- Build class-balanced labeled data by manually searching Freesound, verifying candidate recordings, annotating target events, and extracting 5-second clips. *(p.2)*
- Preserve evaluation hygiene by placing clips from the same initial source file in a single fold. *(p.2)*
- Use ESC-10 when starting with a lower-ambiguity benchmark; use ESC-50 when evaluating broad environmental sound robustness. *(p.2)*
- Treat ESC-US as noisy weak/unlabeled data: metadata is not author-verified and depends on Freesound tags/descriptions and crowd moderation. *(p.2)*
- For a simple baseline, compute zero-crossing rate plus 12 MFCCs, aggregate each by mean and standard deviation, and train k-NN, random forest, or linear SVM with 5-fold CV. *(p.3)*
- Expect performance to vary strongly by class; soundscape/background classes and mechanical noises are harder than distinct events such as siren, water drops, breaking glass, or many human/animal sounds. *(p.3-p.4)*

## Figures of Interest
- **Fig. 1 (p.3):** Per-fold classification accuracy for k-NN, random forest, and SVM on ESC-10 and ESC-50. Random forest is generally strongest, with clearer degradation on ESC-50.
- **Fig. 2 (p.3):** Per-class recall for humans and machine baselines across 50 classes. Useful for selecting easy/hard class subsets and expected confusion regions.

## Results Summary
Human listeners perform very well on ESC-10 and moderately well on ESC-50, but the 50-class setup approaches the limit of what untrained participants can reliably distinguish. The author groups classes into easy, average, and difficult categories; easy classes include many distinct human, animal, and event sounds, while difficult classes are mostly soundscapes and mechanical noises. *(p.2-p.3)*

Classical bag-of-frame baselines perform far below humans. ESC-10 reaches about 67-73% accuracy depending on classifier, while ESC-50 is much lower, with random forest at 44.3%, SVM at 39.6%, and k-NN at 32.2%. The larger dataset appears to require more complex models, and the paper explicitly points to convolutional neural networks as a more robust follow-up. *(p.3-p.4)*

## Limitations
- ESC-50 has only 40 clips per class, limiting complex knowledge discovery and representation learning from the labeled portion alone. *(p.2)*
- Strict class balance required manual selection decisions and may limit rare or exotic event coverage. *(p.2)*
- Field recordings are not sterile; some clips contain background overlap despite attempts to keep foreground events exposed. *(p.2)*
- ESC-US is not hand-annotated or individually verified by the author; it should be treated as noisy metadata-derived data. *(p.2)*
- Baseline classifiers are deliberately rudimentary and not intended as state-of-the-art models. *(p.4)*

## Arguments Against Prior Work
- Prior datasets were often too specific, small, semi-proprietary, or hard to access, weakening reproducibility and comparison. *(p.1)*
- Environmental-sound research lacked de facto standard baselines comparable to MNIST and CIFAR in vision. *(p.1)*
- Simple bag-of-frame classifiers do not close the gap to human performance and likely miss dependencies that larger/more ambiguous datasets require. *(p.3-p.4)*

## Design Rationale
- Five-second clips balance event capture and simple downstream classification; short events are padded rather than variable-length in the labeled set. *(p.2)*
- Class balance makes benchmark accuracy easier to interpret, even though it limits inclusion of rare event types. *(p.2)*
- ESC-10 exists as a lower-barrier benchmark because the full ESC-50 task may favor different models and introduce greater ambiguity. *(p.2)*
- ESC-US exists because labeled data volume is too small for unsupervised pretraining or generative modeling, but Freesound metadata can still support weakly supervised exploration. *(p.2)*

## Testable Properties
- A dataset implementation should contain exactly 2,000 ESC-50 clips, 50 classes, 40 clips per class, and 5 folds. *(p.1-p.2)*
- Clips derived from the same original source recording must be assigned to a single fold. *(p.2)*
- Labeled audio files should be 44.1 kHz mono Ogg Vorbis at 192 kbit/s. *(p.2)*
- Human reference accuracy should be roughly 95.7% on ESC-10 and 81.3% on ESC-50 if the same validation protocol is repeated. *(p.2)*
- A simple zero-crossing/MFCC random-forest baseline should be in the neighborhood of 72.7% on ESC-10 and 44.3% on ESC-50. *(p.3-p.4)*

## Relevance to Project
ESC-50 is a compact but widely reused benchmark for learned audio embeddings and environmental-sound classifiers. For audioprint, it is most useful as a semantic robustness and transfer benchmark around exact fingerprinting: a model that clusters or retrieves environmental sounds can be checked against ESC-50 labels, while ESC-US provides a noisy unlabeled pretraining source for representation learning.

## Open Questions
- [ ] Does the local project want exact audio fingerprinting of environmental clips, semantic class retrieval, or both?
- [ ] Should ESC-US be used as noisy pretraining data despite unverified labels?
- [ ] Which ESC-50 classes behave like confusable acoustic fingerprints rather than semantic categories?
- [ ] Can modern embeddings reproduce the human-easy/human-hard class split?

## Related Work Worth Reading
- Salamon, Jacoby, and Bello (2014): UrbanSound taxonomy and dataset predecessor cited by Piczak. *(p.1, p.4)*
- Piczak (2015): CNN follow-up for environmental sound classification. *(p.4)*
- Font, Roma, and Serra (2013): Freesound technical demo underlying data access. *(p.4)*
- Ballan et al. (2009), Chu et al. (2009), and Giannoulis et al. (2013): prior environmental/acoustic event classification baselines. *(p.4)*

## Collection Cross-References

### Already in Collection
- [A Dataset and Taxonomy for Urban Sound Research](../Salamon_2014_DatasetTaxonomyUrbanSound/notes.md) - cited as the newly available urban-sound dataset/taxonomy that helped move environmental sound research toward public benchmarks.

### New Leads (Not Yet in Collection)
- Piczak (2015) - "Environmental sound classification with convolutional neural networks" - author follow-up that evaluates CNNs on ESC-50.
- Font, Roma, and Serra (2013) - "Freesound technical demo" - data-source/API background for reproducing ESC data construction.

### Cited By (in Collection)
- [Look, Listen, and Learn More: Design Choices for Deep Audio Embeddings](../Cramer_2019_LookListenLearnMore/notes.md) - uses ESC-50 as one of the downstream environmental sound benchmarks for L3-Net design choices.
- [PANNs: Large-Scale Pretrained Audio Neural Networks for Audio Pattern Recognition](../Kong_2019_PANNsLarge-ScalePretrainedAudio/notes.md) - uses ESC-50 as a transfer benchmark for AudioSet-pretrained neural networks.
- [AudioCLIP: Extending CLIP to Image, Text and Audio](../Guzhov_2021_AudioCLIPExtendingCLIPImage/notes.md) - reports supervised and zero-shot ESC-50 results.
- [Zero-Shot Audio Classification via Semantic Embeddings](../Xie_2020_Zero-ShotAudioClassificationSemantic/notes.md) - uses ESC-50 for zero-shot class-fold evaluation.
- [Large-Scale Contrastive Language-Audio Pretraining with Feature Fusion and Keyword-to-Caption Augmentation](../Wu_2022_Large-scaleContrastiveLanguage-AudioPretraining/notes.md) - uses ESC-50 as a zero-shot audio classification benchmark.
- [Masked Autoencoders that Listen](../Huang_2022_MaskedAutoencodersListen/notes.md) - reports ESC-50 transfer results from audio-only masked autoencoder pretraining.
- [BEATs: Audio Pre-Training with Acoustic Tokenizers](../Chen_2022_BEATsAudioPre-TrainingAcoustic/notes.md) - reports ESC-50 results and an ESC-50 tokenizer-clustering visualization.

### Supersedes or Recontextualizes
- (none)

### Conceptual Links (not citation-based)
- [A Dataset and Taxonomy for Urban Sound Research](../Salamon_2014_DatasetTaxonomyUrbanSound/notes.md) - strong dataset-design link: both papers construct public Freesound-derived environmental/urban sound benchmarks, use source-file-aware fold construction, and benchmark simple MFCC-family baselines.
- [Audio Set: An Ontology and Human-Labeled Dataset for Audio Events](../Gemmeke_2017_AudioSetOntologyHuman-labeled/notes.md) - moderate dataset-scale link: AudioSet generalizes the public audio-event dataset idea to a much larger ontology and weak-label YouTube setting, while ESC-50 is small, balanced, and manually curated.
- [CLAP: Learning Audio Concepts From Natural Language Supervision](../Elizalde_2022_CLAPLearningAudioConcepts/notes.md) - moderate benchmark link: CLAP reports ESC-50 supervised and zero-shot performance, turning Piczak's labeled benchmark into a testbed for language-audio representation learning.
