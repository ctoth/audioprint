---
title: "A Novel Audio Fingerprinting Method Robust to Time Scale Modification and Pitch Shifting"
authors: "Bilei Zhu, Wei Li, Zhurong Wang, Xiangyang Xue"
year: 2010
venue: "Proceedings of the 18th ACM International Conference on Multimedia"
doi_url: "https://doi.org/10.1145/1873951.1874130"
pages: "987-990"
---

# A Novel Audio Fingerprinting Method Robust to Time Scale Modification and Pitch Shifting

## One-Sentence Summary
This paper turns audio into a spectrogram image, extracts SIFT local descriptors, and matches audio clips by nearest-neighbor descriptor agreement to gain robustness to time-scale modification and pitch shifting without adding transformed database copies. *(p.987-p.990)*

## Problem Addressed
Classic audio fingerprinting systems are vulnerable to time-scale modification and pitch shifting: Haitsma and Kalker-style 32-bit subfingerprints degrade under pitch shift and only handle modest stretching, and earlier time-scale-invariant methods either ignore pitch shift or require expanded databases/multiple queries. *(p.987-p.988)* The paper asks whether computer-vision local image descriptors can treat TSM as image stretch and pitch shifting as image translation in the spectrogram plane. *(p.988-p.989)*

## Key Contributions
- Proposes an audio fingerprinting pipeline based on computer-vision image features rather than purely spectral or tempo features: transform each audio signal into a 2-D auditory image, then extract robust local descriptors from that image. *(p.987-p.989)*
- Frames TSM as stretch along the spectrogram time axis and pitch shift as translation along the frequency axis, making local image descriptors a direct robustness mechanism. *(p.988-p.989)*
- Uses SIFT descriptors over spectrograms and a ratio-test nearest-neighbor rule to match descriptors between query and reference clips. *(p.989)*
- Reports high identification rates under severe TSM from 65% to 150%, pitch shifts from -50% to +100%, and other distortions including background noise, MPEG compression, equalization, and echo. *(p.990)*

## Study Design

## Methodology
The method builds an "auditory image" from each 1-D audio signal by computing a Short-Time Fourier Transform spectrogram. The spectrogram power is measured over 97 logarithmically spaced frequency bands, using 2048-sample windows and 50% overlap. *(p.988)* TSM changes the spectrogram mainly by stretching/compressing along the time axis; pitch shifting changes it mainly by translating components along the frequency axis. *(p.988-p.989)*

After image construction, the system extracts local image descriptors from the spectrogram. The authors choose local descriptors over global descriptors because query clips are randomly cut from references with unknown time offsets, and because local descriptors avoid the large adjacent-frame overlap required by some TSM-robust subfingerprint methods. *(p.989)* They use SIFT because it is robust to affine transformation, scale changes, rotation, blur, JPEG compression, and illumination changes in image tasks. SIFT candidate points are found as scale-space Difference-of-Gaussian peaks, each feature is localized by stability measures, and orientations are assigned using local image-gradient directions. *(p.989)*

For matching, every feature pair between two audio signals is compared by Euclidean distance between their 128-dimensional SIFT descriptors. For each query feature, the reference feature is accepted as a match only if its descriptor distance is smaller than a threshold multiple of the distance to the second-closest reference feature. The audio database item with the largest number of matched features is chosen as the identification result. *(p.989-p.990)*

## Key Equations / Statistical Models

$$
D(a,b) < Th \cdot D(a,b')
$$

Where `a` is a SIFT feature from audio A, `b` is the closest feature to `a` in audio B, `b'` is the second-closest feature in audio B, `D(x,y)` is Euclidean distance between the 128-dimensional descriptors of features `x` and `y`, and `Th` is a ratio-test threshold set to 0.6 in the experiment. If the inequality holds, `a` and `b` are treated as matched. *(p.989)*

## Parameters

| Name | Symbol | Units | Default | Range | Page | Notes |
|------|--------|-------|---------|-------|------|-------|
| Spectrogram frequency bands | - | bands | 97 | - | p.988 | Logarithmically spaced bands for auditory-image construction. |
| STFT window length | - | samples | 2048 | - | p.988 | Used to compute the time-frequency representation. |
| STFT overlap | - | percent | 50 | - | p.988 | Window overlap for spectrogram construction. |
| SIFT descriptor dimensionality | - | dimensions | 128 | - | p.989 | Descriptor used for local image/audio features. |
| Nearest-neighbor ratio threshold | Th | dimensionless | 0.6 | - | p.989 | Match accepted if closest distance is below `Th` times second-closest distance. |
| Database size | - | music pieces | 1241 | - | p.990 | Various genres. |
| Reference clip length | - | seconds | 60 | - | p.990 | Mono audio pieces in fingerprint database. |
| Sampling rate | - | kHz | 44.1 | - | p.990 | Original sampling rate for database music. |
| Query length | - | seconds | 10 | - | p.990 | Randomly cut excerpts from selected database pieces. |
| Number of queries | - | queries | 100 | - | p.990 | Randomly chosen queries for distortion tests. |
| Time-stretch factors tested | - | percent of original length | - | 65-150 | p.990 | Results reported in Table 1. |
| Pitch-shift factors tested | - | percent | - | -50-+100 | p.990 | Results reported in Table 2. |
| Background noise SNR | SNR | dB | 18 | - | p.990 | Noise distortion test in Table 3. |
| MPEG bitrate | - | kbit/s | 32 | - | p.990 | Compression distortion test in Table 3. |
| Echo gain | - | dB | -6 | - | p.990 | Echo distortion condition. |
| Echo delay | - | ms | 500 | - | p.990 | Echo distortion condition. |

## Effect Sizes / Key Quantitative Results

| Outcome | Measure | Value | CI | p | Population/Context | Page |
|---------|---------|-------|----|---|--------------------|------|
| Identification under 65% time stretch | ID rate | 80% | - | - | 10 s queries, 1241-song database | p.990 |
| Identification under 70% time stretch | ID rate | 95% | - | - | 10 s queries, 1241-song database | p.990 |
| Identification under 80% time stretch | ID rate | 100% | - | - | 10 s queries, 1241-song database | p.990 |
| Identification under 90% time stretch | ID rate | 100% | - | - | 10 s queries, 1241-song database | p.990 |
| Identification under 100% time stretch | ID rate | 100% | - | - | 10 s queries, 1241-song database | p.990 |
| Identification under 110% time stretch | ID rate | 100% | - | - | 10 s queries, 1241-song database | p.990 |
| Identification under 120% time stretch | ID rate | 100% | - | - | 10 s queries, 1241-song database | p.990 |
| Identification under 130% time stretch | ID rate | 100% | - | - | 10 s queries, 1241-song database | p.990 |
| Identification under 140% time stretch | ID rate | 95% | - | - | 10 s queries, 1241-song database | p.990 |
| Identification under 150% time stretch | ID rate | 90% | - | - | 10 s queries, 1241-song database | p.990 |
| Identification under -50% pitch shift | ID rate | 92% | - | - | One octave down relative to original pitch | p.990 |
| Identification under -25% pitch shift | ID rate | 97% | - | - | Pitch-shifted 10 s queries | p.990 |
| Identification under 0% pitch shift | ID rate | 100% | - | - | Unshifted queries | p.990 |
| Identification under +50% pitch shift | ID rate | 98% | - | - | Pitch-shifted 10 s queries | p.990 |
| Identification under +100% pitch shift | ID rate | 100% | - | - | One octave up relative to original pitch | p.990 |
| Identification under 18 dB background noise | ID rate | 94% | - | - | Distorted 10 s queries | p.990 |
| Identification under MPEG 32 kbit/s | ID rate | 98% | - | - | Distorted 10 s queries | p.990 |
| Identification under bass-boost equalization | ID rate | 100% | - | - | Distorted 10 s queries | p.990 |
| Identification under echo | ID rate | 99% | - | - | -6 dB, 500 ms delay | p.990 |

## Methods & Implementation Details
- Convert audio to a spectrogram/auditory image using STFT over 97 logarithmically spaced frequency bands, 2048-sample windows, and 50% overlap. *(p.988)*
- Treat TSM as horizontal spectrogram scaling: a 10 s excerpt becomes shorter under 80% time stretch and longer under 120% stretch while preserving corresponding local time-frequency structures. *(p.988)*
- Treat pitch shifting as vertical spectrogram translation: a -50% pitch shift and +50% pitch shift move corresponding components along the frequency axis while preserving time locations. *(p.988-p.989)*
- Extract SIFT local descriptors from the spectrogram; the descriptor set contains hundreds of features per audio piece, each with a 128-dimensional descriptor. *(p.989-p.990)*
- For a query/reference pair, compare every descriptor pair using Euclidean distance, apply the ratio test with `Th = 0.6`, count accepted matches, and rank database items by matched-feature count. *(p.989-p.990)*
- The paper does not describe a speed-up index; exhaustive matching was used and is identified as the experiment's biggest bottleneck. *(p.990)*

## Figures of Interest
- **Fig 1 (p.988):** Shows spectrograms of a 10 s original excerpt, 80% and 120% time-stretched versions, and -50% and +50% pitch-shifted versions; visually motivates horizontal stretch and vertical translation assumptions.
- **Fig 2 (p.989):** Shows local SIFT descriptors extracted from a spectrogram, with descriptor vector notation `des(d1, d2, ..., d128)`.
- **Fig 3 (p.989):** Illustrates nearest and second-nearest descriptor matching for a query feature.
- **Fig 4 (p.989):** Shows matched feature lines between original/stretched and original/pitch-shifted clips; horizontal matches correspond to TSM, oblique matches to pitch shift.

## Results Summary
The method achieves 100% identification for most TSM settings from 80% through 130%, remains at 80% even under 65% shortening, and reaches 90% under 150% lengthening. *(p.990)* It identifies pitch-shifted queries at 92%-100% across -50% to +100%, showing that the spectrogram-image/SIFT framing handles both octave-down and octave-up shifts without database expansion. *(p.990)* It also reports 94%-100% identification under background noise, MPEG compression, bass boost, and echo. *(p.990)*

## Limitations
The authors explicitly state that exhaustive matching without any speed-up method is the biggest bottleneck of the system in the experiment. *(p.990)* They also note that only a subset of the hundreds of extracted features are successfully matched, although enough remain for identification. *(p.990)* The evaluation uses 100 randomly chosen 10 s query excerpts from a 1241-song database, so scale and query diversity are limited relative to industrial audio search. *(p.990)*

## Arguments Against Prior Work
- Haitsma and Kalker-style subfingerprints are said to have promising precision only for audio stretched from 96% to 104%; robustness against larger TSM is limited by large adjacent-frame overlap, and pitch shift can significantly reduce performance. *(p.987)*
- Baluja and Covell's two pitch-shift remedies, adding pitch-shifted database copies or issuing multiple shifted queries, are criticized as inefficient because one increases memory and the other increases computation. *(p.987)*
- Bardeli and Kurth's time-scale approach handles scaling factors from 85% to 115% but is reported to suffer significant recognition-rate decreases under compression or noise. *(p.987-p.988)*
- Prior computer-vision music-identification work and Waveprint did not report a breakthrough on TSM/pitch shifting; Waveprint is only reported robust for time-stretching from 90% to 110%. *(p.988)*

## Design Rationale
- Use a 2-D spectrogram because the target distortions map to familiar geometric image transformations: TSM to horizontal stretch and pitch shift to vertical translation. *(p.988-p.989)*
- Use local descriptors instead of global descriptors because query clips are random local excerpts with unknown time offsets. *(p.989)*
- Use SIFT because it is robust to image transformations and because local descriptors reduce dependence on heavily overlapping adjacent frames. *(p.989)*
- Use matched-feature count as the final score because the method expects only part of the extracted feature set to survive distortion and matching. *(p.990)*

## Testable Properties
- A valid implementation must compute spectrogram features from 97 logarithmically spaced bands with 2048-sample windows and 50% overlap. *(p.988)*
- SIFT descriptor vectors must be 128-dimensional, and feature matching must compare descriptor Euclidean distances. *(p.989)*
- With `Th = 0.6`, a descriptor match is accepted only when the closest distance is below 60% of the second-closest distance. *(p.989)*
- Database ranking is by number of matched local descriptors; the maximum-count database item is the predicted identity. *(p.990)*
- On the paper's setup, a robust reproduction should remain near-perfect from 80% to 130% time stretch and above 90% for -50% to +100% pitch shift. *(p.990)*

## Relevance to Project
This is a compact classical baseline for audioprint work where robustness to time scale and pitch shift matters more than neural embedding semantics. It provides a concrete distortion model, extraction pipeline, and ratio-test matching rule that can be implemented as a SIFT-on-spectrogram baseline or used to design regression tests for pitch/tempo robustness.

## Open Questions
- [ ] The paper does not define the exact logarithmic band edges or STFT magnitude scaling used for the 97-band auditory image. *(p.988)*
- [ ] The paper does not specify SIFT implementation details such as contrast threshold, octave count, descriptor normalization, or whether the spectrogram image is log-amplitude normalized. *(p.989)*
- [ ] The exhaustive all-pairs descriptor comparison is not scalable; an implementation needs an ANN or inverted-file substitute. *(p.990)*
- [ ] The evaluation does not report false positives, runtime, memory, or behavior when the correct song is absent from the database. *(p.990)*

## Related Work Worth Reading
- Baluja and Covell, "Waveprint: efficient wavelet-based audio fingerprinting," for wavelet/MinHash robustness and the pitch-shift workaround criticized here. *(p.990)*
- Haitsma and Kalker, "A highly robust audio fingerprinting system," for the 32-bit subfingerprint baseline. *(p.990)*
- Bardeli and Kurth, "Robust identification of time-scaled audio," for tempo-related time-scale invariance. *(p.990)*
- Lowe, "Distinctive image features from scale-invariant keypoints," for the SIFT descriptor used as the audio feature. *(p.990)*

## Collection Cross-References

### Already in Collection
- [Waveprint: Efficient wavelet-based audio fingerprinting](../Baluja_2008_WaveprintEfficientWavelet-basedAudio/notes.md) - cited as the strongest related wavelet/spectrogram-image baseline and criticized for handling pitch shift by expanding the database or issuing multiple shifted queries.
- [A Highly Robust Audio Fingerprinting System](../Haitsma_2002_RobustAudioFingerprinting/notes.md) - cited as the classic 32-bit subfingerprint system whose time-stretch and pitch-shift robustness limits motivate this paper.
- [A Review of Audio Fingerprinting](../Cano_2005_ReviewAudioFingerprinting/notes.md) - cited as the general audio-fingerprinting review framing the feature-extraction, matching, and robustness problem.

### New Leads (Not Yet in Collection)
- Bardeli and Kurth (2004) - "Robust identification of time-scaled audio" - time-scaled audio identification baseline.
- Ke, Hoiem, and Sukthankar (2005) - "Computer vision for music identification" - spectrogram image descriptors using pairwise boosting.
- Lowe (2004) - "Distinctive image features from scale-invariant keypoints" - primary SIFT descriptor reference.
- Mikolajczyk and Schmid (2005) - "A performance evaluation of local descriptors" - local descriptor evaluation background.

### Cited By (in Collection)
- [Panako - A Scalable Acoustic Fingerprinting System Handling Time-Scale and Pitch Modification](../Six_2014_PanakoScalableAcousticFingerprinting/notes.md) - cites Zhu et al. as a time-scale and pitch-shift robust image-processing approach, while criticizing the need to iterate the whole dataset.
- [Landmark-Based Audio Fingerprinting for DJ Mix Monitoring](../Sonnleitner_2016_Landmark-BasedAudioFingerprinting/notes.md) - cites Zhu et al. as a spectrogram/SIFT local-descriptor approach in the computer-vision lineage of robust audio identification.

### Supersedes or Recontextualizes
- (none)

### Now in Collection (previously listed as leads)
- [The Cyclic Beat Spectrum: Tempo-Related Audio Features for Time-Scale Invariant Audio Identification](../Kurth_2006_CyclicBeatSpectrum/notes.md) - tempo/rhythm/meter feature approach to time-scale-invariant identification; complements Zhu's spectrogram/SIFT method by targeting beat-period invariance rather than pitch-shift geometry.

### Conceptual Links (not citation-based)
- [Panako - A Scalable Acoustic Fingerprinting System Handling Time-Scale and Pitch Modification](../Six_2014_PanakoScalableAcousticFingerprinting/notes.md) - strong connection: both exploit the fact that pitch shifts become vertical translations in a time-frequency representation, but Zhu uses SIFT descriptor matching over spectrogram images while Panako uses Constant-Q peak triplet hashes to make the same invariance scalable.
- [Robust Quad-Based Audio Fingerprinting](../Sonnleitner_2016_RobustQuad-BasedAudioFingerprinting/notes.md) - strong connection: both target speed/tempo/pitch robustness using geometric structure in spectrogram space; Zhu shows the image-descriptor idea on a small database, while the quad method turns geometric invariance into a large-collection near-neighbor and verification pipeline.
- [Audio fingerprinting based on normalized spectral subband centroids](../Seo_2005_AudioFingerprintingNormalizedSpectral/notes.md) - moderate connection: both report robustness to time/speed modification using compact spectral evidence, but Seo uses normalized centroid vectors and stochastic thresholding rather than local image descriptors.
