---
title: "Content-based Identification of Audio Material Using MPEG-7 Low Level Description"
authors: "Eric Allamanche; Jurgen Herre; Oliver Hellmuth; Bernhard Froba; Thorsten Kastner; Markus Cremer"
year: 2001
venue: "ISMIR 2001"
doi_url: null
pages: 8
---

# Content-based Identification of Audio Material Using MPEG-7 Low Level Description

## One-Sentence Summary
Allamanche et al. present a compact audio-identification system that extracts MPEG-7-compatible low-level spectral features, trains one vector-quantized codebook per known item, and identifies unknown excerpts by nearest-codebook matching, with reported 15,000-song robustness above 98% for severe distortions when using spectral flatness/crest features and advanced temporal matching. *(p.1, p.5, p.6, p.7)*

## Problem Addressed
The paper targets identification of audio content when metadata is unavailable, detached from the content, self-made, or not commercially present in a lookup service such as CD TOC databases. The system must identify incoming audio by matching signal-derived fingerprints against registered works, using only a few seconds of audio, while staying robust to filtering, dynamic range processing, perceptual coding, cropping, acoustic-channel transmission, and large databases. *(p.1, p.2, p.3, p.4)*

## Key Contributions
- Frames audio identification as a general pattern-recognition pipeline with two modes: training generates a condensed fingerprint for each registered item, and classification compares unknown feature sequences against the stored class database. *(p.2)*
- Uses MPEG-7 Low Level Descriptors as an open feature vocabulary, especially descriptors related to spectral flatness and tone-like quality across frequency bands. *(p.1, p.6, p.7)*
- Implements compact class models with vector quantization: each audio item is represented by a codebook of representative feature vectors produced by k-means-like clustering under an RMSE criterion. *(p.3)*
- Evaluates feature candidates under a distortion suite covering time shift, cropping, volume change, MP3/MPEG-1/2 Layer 3 coding, equalization, bandlimiting, dynamic range compression, white/pink noise at 20-25 dB SNR, and loudspeaker-microphone transmission. *(p.4)*
- Reports that loudness and simple SFM features are inadequate in several 1,000-item distortion cases, while SFM/SCF with more bands and temporal matching scales to a 15,000-item database with strong top-1/top-10 accuracy. *(p.5, p.6)*

## Study Design
- **Type:** Engineering prototype and benchmark study. *(p.5, p.6)*
- **Population:** 1,000-item and 15,000-item music databases; selected test items are mostly rock/pop, with MPEG-compressed stereo material in the 1,000-item setup. *(p.5, p.6)*
- **Intervention(s):** Signal distortions applied to query/test audio: cropping, MP3/MPEG-1/2 Layer 3 coding at 96 kbit/s, equalization, dynamic range compression, loudspeaker/microphone acoustic transmission, and combined coding plus cropping or acoustic-chain plus cropping. *(p.4, p.5, p.6)*
- **Comparator(s):** Different feature families and matchers: loudness versus SFM in the 1,000-item setup; SFM versus SCF, standard VQ matching versus advanced temporal matching in the 15,000-item setup. *(p.5, p.6)*
- **Primary endpoint(s):** Top-1 and top-10 identification rates, reported as percentage correctly identified or placed in the first ten matches. *(p.5)*
- **Secondary endpoint(s):** Classification time per item and real-time speed factor. *(p.5, p.7)*
- **Follow-up:** Not applicable; this is not a longitudinal study.

## Methodology
The system preprocesses incoming audio into a fixed target format: common downmix to mono, and if needed resampling to 44.1 kHz. Each analysis window is transformed by DFT into a spectrum, then psychoacoustic low-level features are extracted into a feature vector at discrete time instants. The paper states that features are normalized component-wise to unit variance; mean removal is unnecessary because classification only uses distances between unknown feature vectors and stored reference/fingerprint vectors. Subsequent time-step features are grouped into higher-dimensional composite feature vectors, and feature statistics can be estimated. *(p.2, p.3)*

Training uses vector quantization per class/audio item. Each item's training feature vectors are approximated by a codebook that minimizes RMSE. The number of code vectors depends on the maximum permitted RMSE, with an optional upper limit. During classification, each query vector is approximated by all stored class codebooks under a standard distance metric; approximation errors are accumulated per class, and the item with the smallest accumulated error is selected. A later version uses feature statistics and short-time temporal dependencies instead of raw features, increasing recognition performance and reducing processing time. *(p.3)*

## Key Equations / Statistical Models

No explicit mathematical equations are printed. The implementable scoring model is an accumulated nearest-codebook approximation error:

$$
\hat{c} = \arg\min_c \sum_t d(x_t, Q_c)^2
$$

Where `x_t` is the unknown feature or grouped feature vector at time step `t`, `Q_c` is the codebook/fingerprint for class `c`, and `d(x_t, Q_c)` is the minimum distance from `x_t` to any code vector in `Q_c`. The paper describes this model in prose as approximating each vector by all stored codebooks, accumulating approximation errors, and choosing the class with the smallest accumulated approximation error. *(p.3)*

## Parameters

| Name | Symbol | Units | Default | Range | Page | Notes |
|------|--------|-------|---------|-------|------|-------|
| Input sampling frequency after preprocessing | - | Hz | 44100 | - | 2 | Audio is converted to mono and resampled to 44.1 kHz if necessary. |
| Feature extractor block size | - | samples | 1024 | - | 5 | Used in 1,000-item setup. |
| Loudness/SFM frequency bands in 1,000-item setup | - | bands | 4 | - | 5 | Both loudness and SFM used four frequency bands. |
| Processed test length in 1,000-item setup | - | seconds | 20 | - | 5 | Classification uses only an excerpt. |
| Training length in 1,000-item setup | - | seconds | 30 | - | 5 | Training data per item was limited to 30 seconds. |
| Classification time in 1,000-item setup | - | seconds/item | 1 | - | 5 | Measured on Pentium III 500 MHz PC. |
| 1,000-item source bitrate | - | kbit/s | 192 | - | 5 | Database items stored as compressed MPEG-1/2 Layer 3 stereo. |
| Perceptual coding test bitrate | - | kbit/s | 96 | - | 4, 5, 6 | Used for general MP3/MPEG-1/2 Layer 3 robustness tests. |
| Noise robustness SNR | - | dB | - | 20-25 | 4 | White or pink noise added at constant level. |
| Equalization test gains | - | dB | - | -6 to +6 | 4 | Octave-band EQ with adjacent bands alternating -6 dB and +6 dB. |
| Loudspeaker-microphone distance | - | cm | 10 | - | 4 | Small PC speakers and PC microphone, directed toward speakers at about 10 cm. |
| Database size in first setup | N | items | 1000 | - | 5 | Initial compressed music setup. |
| Database size in large setup | N | items | 15000 | - | 5, 6 | More demanding real-world-like setup. |
| SFM/SCF bands in large setup | - | bands | 16 | - | 5 | Increased from four to sixteen frequency bands. |
| Standard matching classification time | - | seconds/item | 7.5 | - | 6 | 15,000-item setup. |
| Advanced matching classification time | - | seconds/item | 2.5 | - | 6 | 15,000-item setup; includes temporal relation between subsequent vectors. |
| Real-time performance factor | - | x real time | 80 | - | 7 | System runs about 80 times real time on Pentium III 500 MHz class PC. |

## Effect Sizes / Key Quantitative Results

| Outcome | Measure | Value | CI | p | Population/Context | Page |
|---------|---------|-------|----|---|--------------------|------|
| Loudness, no distortion | Top-1 / Top-10 | 100.0% / 100.0% | - | - | 1,000-item setup | 5 |
| SFM, no distortion | Top-1 / Top-10 | 100.0% / 100.0% | - | - | 1,000-item setup | 5 |
| Loudness, 15 s cropping | Top-1 / Top-10 | 51.0% / 75.5% | - | - | 1,000-item setup | 5 |
| SFM, 15 s cropping | Top-1 / Top-10 | 92.3% / 99.6% | - | - | 1,000-item setup | 5 |
| Loudness, equalization | Top-1 / Top-10 | 99.6% / 100.0% | - | - | 1,000-item setup | 5 |
| SFM, equalization | Top-1 / Top-10 | 14.1% / 29.8% | - | - | 1,000-item setup | 5 |
| Loudness, dynamic range compression | Top-1 / Top-10 | 89.5% / 94.9% | - | - | 1,000-item setup | 5 |
| SFM, dynamic range compression | Top-1 / Top-10 | 99.0% / 99.3% | - | - | 1,000-item setup | 5 |
| Loudness, MPEG-1/2 Layer 3 at 96 kbit/s | Top-1 / Top-10 | 19.0% / 33.3% | - | - | 1,000-item setup | 5 |
| SFM, MPEG-1/2 Layer 3 at 96 kbit/s | Top-1 / Top-10 | 90.0% / 98.6% | - | - | 1,000-item setup | 5 |
| Loudness, loudspeaker/microphone chain | Top-1 / Top-10 | 38.3% / 61.7% | - | - | 1,000-item setup | 5 |
| SFM, loudspeaker/microphone chain | Top-1 / Top-10 | 27.2% / 59.7% | - | - | 1,000-item setup | 5 |
| SFM, standard matching, no distortion | Top-1 / Top-10 | 100.0% / 100.0% | - | - | 15,000-item setup | 6 |
| SCF, standard matching, no distortion | Top-1 / Top-10 | 100.0% / 100.0% | - | - | 15,000-item setup | 6 |
| SFM, standard matching, cropping | Top-1 / Top-10 | 100.0% / 100.0% | - | - | 15,000-item setup | 6 |
| SCF, standard matching, cropping | Top-1 / Top-10 | 100.0% / 100.0% | - | - | 15,000-item setup | 6 |
| SFM, standard matching, MPEG coding | Top-1 / Top-10 | 96.1% / 97.2% | - | - | 15,000-item setup | 6 |
| SCF, standard matching, MPEG coding | Top-1 / Top-10 | 99.4% / 99.6% | - | - | 15,000-item setup | 6 |
| SFM, standard matching, MPEG coding and cropping | Top-1 / Top-10 | 92.2% / 94.3% | - | - | 15,000-item setup | 6 |
| SCF, standard matching, MPEG coding and cropping | Top-1 / Top-10 | 98.8% / 99.3% | - | - | 15,000-item setup | 6 |
| SFM, advanced matching, MPEG coding | Top-1 / Top-10 | 99.6% / 99.8% | - | - | 15,000-item setup | 6 |
| SCF, advanced matching, MPEG coding | Top-1 / Top-10 | 100.0% / 100.0% | - | - | 15,000-item setup | 6 |
| SFM, advanced matching, MPEG coding and cropping | Top-1 / Top-10 | 97.9% / 99.9% | - | - | 15,000-item setup | 6 |
| SCF, advanced matching, MPEG coding and cropping | Top-1 / Top-10 | 99.7% / 100.0% | - | - | 15,000-item setup | 6 |
| SFM, advanced matching, loudspeaker/microphone chain and cropping | Top-1 / Top-10 | 98.0% / 99.0% | - | - | 15,000-item setup | 6 |
| SCF, advanced matching, loudspeaker/microphone chain and cropping | Top-1 / Top-10 | 98.8% / 99.5% | - | - | 15,000-item setup | 6 |

## Methods & Implementation Details
- Preprocess every input to a fixed target format before feature extraction: mono conversion and 44.1 kHz resampling if necessary. *(p.2)*
- Segment audio with an analysis window; compute a DFT spectrum for each window before feature extraction. *(p.2)*
- Extract psychoacoustic low-level features from each spectrum, giving one elementary feature vector per discrete time instant. *(p.2)*
- Normalize feature dimensions to unit variance; because matching uses feature-vector differences against reference vectors, no mean removal is required. *(p.3)*
- Group normalized features from subsequent time steps into composite higher-dimensional vectors before classification. *(p.3)*
- Train one codebook per audio item/class using vector quantization; codebook size is governed by a maximum permitted RMSE, with possible upper bound on number of code vectors. *(p.3)*
- Store the codebook with descriptive metadata such as title and composer. *(p.3)*
- For classification, generate the unknown feature sequence and compare it with every stored codebook; accumulate approximation errors and pick the class with smallest accumulated error. *(p.3)*
- Prefer features invariant to time shift and level change; delta features or post-processing may be needed for level-sensitive features such as energy envelopes/loudness. *(p.4)*
- Avoid relying on excerpt duration as a class feature because arbitrary crops or short excerpts must still identify the full song. *(p.4)*
- For robust production use, benchmark feature candidates against a reference distortion suite instead of relying on clean-signal recognition. *(p.4)*
- For larger databases, increase frequency-band resolution and exploit MPEG-7 LLD timing/window/DFT-shift conventions; use temporal dependencies and feature statistics to improve both accuracy and speed. *(p.5, p.6)*

## Figures of Interest
- **Fig. 1 (p.2):** System architecture: audio input flows through signal preprocessing, feature extraction, and feature processing; training sends processed features to clustering and class database; classification compares against class database and returns identification result.
- **Fig. 2 (p.3):** Example of a two-dimensional feature set approximated by six code vectors, illustrating VQ compression of training vectors into a compact fingerprint.
- **Fig. 3 (p.3):** RMSE versus number of code vectors for training data, MP3 96 kbit/s data, and loudspeaker-microphone data. Training approximation error approaches zero as code vectors approach training-vector count; distorted versions saturate above zero, showing mismatch under distortions.

## Results Summary
The 1,000-item experiment shows that clean-data accuracy is not predictive of robustness: loudness and SFM both reach 100% top-1/top-10 without distortion, but loudness collapses under cropping, MPEG coding, and acoustic-channel transmission, while SFM collapses under equalization and also performs poorly in the loudspeaker/microphone chain. The 15,000-item setup substantially improves performance through 16-band SFM/SCF features, MPEG-7-aligned extraction, and temporal matching. SCF is consistently strongest in the reported tables, reaching 99.7% top-1 and 100.0% top-10 under MPEG coding plus cropping and 98.8% top-1 / 99.5% top-10 under loudspeaker/microphone chain plus cropping with advanced matching. *(p.5, p.6)*

## Limitations
The authors state that automatic recognition performance still has a long way to go before matching human listener performance. The tested distortion list is useful but not exhaustive. Early loudness and four-band SFM configurations fail badly under several distortions, and even the improved setup is reported as at a saturation level that motivates additional tests with more items and robustness requirements. The paper also does not specify all implementation details of the advanced temporal matching algorithm, leaving exact reproduction underspecified. *(p.4, p.5, p.6, p.7)*

## Arguments Against Prior Work
- Metadata-only retrieval fails when audio is delivered without reliable metadata, when the content format does not carry metadata, or when metadata is not available or commercially present. *(p.1, p.6)*
- CD TOC-based services identify discs rather than arbitrary audio signals and fail for self-made compilations or unavailable CDs. *(p.1)*
- Branding/watermarking would require special processing of transmitted material, whereas this system identifies unmodified or previously distributed content from signal features. *(p.6)*
- Proprietary descriptors limit interoperability; MPEG-7 LLDs provide a published feature format that search engines and content providers can share. *(p.7)*

## Design Rationale
- Use compact signal-derived fingerprints so identification does not depend on embedded metadata or a particular delivery medium. *(p.1, p.6)*
- Use low-level features with psychoacoustic background because these can be robust to common distortions and can align with MPEG-7 for interoperability. *(p.2, p.7)*
- Use VQ codebooks because they reduce large training-vector sets to compact representative models while preserving class discrimination under a nearest-neighbor style rule. *(p.3)*
- Normalize feature dimensions to unit variance so component scales do not dominate distances; mean removal is skipped because only differences against references matter. *(p.3)*
- Select features by distortion robustness rather than clean recognition alone; a feature sensitive to time shift, level change, or coding is unsuitable for real-world identification. *(p.4)*
- Use MPEG-7 AudioSpectrumFlatness-like descriptors because their standardized syntax/semantics and scalable series representation support an open interoperable platform while allowing internal compressed representations for storage. *(p.6, p.7)*

## Testable Properties
- A reproduction should preprocess audio to mono 44.1 kHz before feature extraction. *(p.2)*
- A 1,000-item reproduction using the described setup should use 1,024-sample blocks and four frequency bands for loudness/SFM. *(p.5)*
- Feature extraction should be faster than real time because it is independent of classification scheme and database size. *(p.4)*
- In the reported 1,000-item setup, SFM should outperform loudness under 15 s cropping and 96 kbit/s MPEG coding, but perform much worse under equalization. *(p.5)*
- In the reported 15,000-item setup, SCF with advanced matching should reach at least 98% top-1 under MPEG coding plus cropping and loudspeaker/microphone chain plus cropping. *(p.6)*
- Advanced matching should be faster than standard matching in the reported 15,000-item setup: 2.5 seconds per item versus 7.5 seconds per item. *(p.6)*
- A practical implementation should be able to operate around 80x real time on Pentium III 500 MHz class hardware if it matches the reported configuration. *(p.7)*

## Relevance to Project
This paper is directly relevant to `audioprint` as a classical MPEG-7-inspired audio fingerprint baseline. It gives concrete feature-selection lessons: clean accuracy is insufficient, loudness is fragile, spectral flatness/crest features are stronger under coding and cropping, and acoustic-channel recognition must be tested explicitly. It also provides an alternate indexing/modeling direction from hash-table fingerprints: per-track codebooks with nearest-codebook or temporal sequence matching.

## Open Questions
- [ ] What exact advanced temporal matching algorithm produced the Table 3 speed and robustness gains? *(p.6)*
- [ ] Which MPEG-7 AudioSpectrumFlatness parameterization corresponds to the 16-band implementation? *(p.6, p.7)*
- [ ] How many code vectors per song were used in the 1,000-item and 15,000-item setups? *(p.3, p.5, p.6)*
- [ ] What training/test split and crop selection protocol produced the reported recognition rates? *(p.5, p.6)*
- [ ] How does codebook matching compare against Haitsma-style binary subfingerprint lookup at larger library sizes and shorter queries? *(p.3, p.6)*

## Related Work Worth Reading
- Jain, Duin, and Mao, "Statistical Pattern Recognition: A Review" for the general classifier framework used by the system. *(p.2, p.8)*
- ISO/IEC MPEG-7 audio committee draft and MPEG-7 introduction for the standardized descriptor definitions. *(p.1, p.7, p.8)*
- Scheirer and Slaney; Aarts and Dekkers; El-Maleh et al. for prior speech/music discrimination features and classifiers. *(p.1, p.8)*
- Content-based audio retrieval and classification work by Wold et al. and Pye for neighboring audio-analysis tasks. *(p.1, p.8)*

## Extraction Provenance
Read from page images `pngs/page-000.png` through `pngs/page-007.png` converted from `paper.pdf`; no PDF text extraction was used as the basis for these notes.

## Collection Cross-References

### Already in Collection
- (none of this paper's cited references were found as exact collected papers)

### New Leads (Not Yet in Collection)
- Scheirer and Slaney (1997) - "Construction and evaluation of a robust multifeature speech music discriminator" - relevant for prior robust speech/music discrimination features.
- Jain, Duin, and Mao (2000) - "Statistical Pattern Recognition: A Review" - relevant for the general pattern-recognition and classifier framework used by the system.
- ISO/IEC MPEG-7 Audio Committee Draft (2000) - relevant for the standardized low-level descriptor definitions behind the paper's MPEG-7-compatible feature choices.
- Jayant and Noll (1984) - "Digital Coding of Waveforms" - relevant for spectral flatness and digital coding background.

### Supersedes or Recontextualizes
- (none)

### Cited By (in Collection)
- [A Review of Audio Fingerprinting](../Cano_2005_ReviewAudioFingerprinting/notes.md) - cites this paper as a concrete MPEG-7 low-level descriptor audio-identification system in the broader fingerprinting survey.
- [Panako - A Scalable Acoustic Fingerprinting System Handling Time-Scale and Pitch Modification](../Six_2014_PanakoScalableAcousticFingerprinting/notes.md) - cites this paper as an early content-based audio identification baseline before shifting to Constant-Q triplet hashing for pitch and time-scale robustness.

### Conceptual Links (not citation-based)
- [A Highly Robust Audio Fingerprinting System](../Haitsma_2002_RobustAudioFingerprinting/notes.md) - strong connection: both are early industrial audio-identification systems, but Allamanche uses MPEG-7 spectral flatness/crest codebooks while Haitsma uses compact binary bark-band subfingerprints, BER thresholds, and hash-table candidate lookup.
- [A Review of Audio Fingerprinting](../Cano_2005_ReviewAudioFingerprinting/notes.md) - strong connection: the review's front-end/model/search taxonomy generalizes this paper's feature-extraction, VQ class-model, and robustness-test design.
- [Distortion Discriminant Analysis for Audio Fingerprinting](../Burges_2003_DistortionDiscriminantAnalysis/notes.md) - moderate connection: both focus on choosing robust feature representations under distortions; Allamanche uses hand-designed MPEG-7 spectral descriptors while Burges learns distortion-suppressing projections from training data.
- [An Industrial-Strength Audio Search Algorithm](../Wang_2003_IndustrialStrengthAudioSearch/notes.md) - moderate connection: both solve content identification from short distorted audio, but Wang uses sparse peak landmark hashes and offset voting rather than per-track codebooks.
- [Waveprint: Efficient wavelet-based audio fingerprinting](../Baluja_2008_WaveprintEfficientWavelet-basedAudio/notes.md) - moderate connection: both compress spectrogram-derived evidence for robust matching; Waveprint replaces MPEG-7 codebooks with sparse wavelet signatures, MinHash, and LSH.
