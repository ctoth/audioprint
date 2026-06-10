---
title: "The Cyclic Beat Spectrum: Tempo-Related Audio Features for Time-Scale Invariant Audio Identification"
authors: "Frank Kurth; Thorsten Gehrmann; Meinard Muller"
year: 2006
venue: "ISMIR 2006"
doi_url: null
pages: 6
source_pdf: "papers/Kurth_2006_CyclicBeatSpectrum/paper.pdf"
page_images_read: "papers/Kurth_2006_CyclicBeatSpectrum/pngs/page-000.png through page-005.png"
---

# The Cyclic Beat Spectrum: Tempo-Related Audio Features for Time-Scale Invariant Audio Identification

## One-Sentence Summary
The paper defines cyclic beat spectrum features that collapse beat-spectrum tempi into modular tempo classes, then combines local beat period, rhythm, and meter descriptors into a feature-set matcher that remains robust under substantial time scaling, compression, noise, and microphone recording. *(p.1-p.6)*

## Problem Addressed
Existing audio retrieval features often focus on local spectral or harmonic content and therefore fail for excerpts whose identity is better characterized by tempo, rhythm, or meter, such as monotonous harmonic progressions, slowly changing harmony, or percussive passages. The paper addresses time-scale invariant audio identification, especially broadcast-like cases where playback speed changes by up to roughly +/-20% and additional degradations such as lossy compression, analog transmission, and noise are present. *(p.1)*

## Key Contributions
- Introduces the cyclic beat spectrum (CBS), a local tempo-class representation that groups tempo values related by powers of two so tempo doubling, halving, and other beat-level harmonic/subharmonic confusions map to the same class. *(p.1-p.3)*
- Defines an extraction pipeline from lowpass/downsampled audio through STFT magnitude novelty, recursive comb-filter resonance, beat spectrogram smoothing, tempo-octave folding, and CBS summation. *(p.2-p.3)*
- Defines local beat period `P(t)`, rhythm feature `R(t)`, and 6D meter feature `M(t)` at detected beat positions. *(p.3-p.5)*
- Extends a feature-set audio identification method to time-scaled audio by adding a feature component `s` for local time scale and using scaled query features `S . F[q] + T`. *(p.5)*
- Reports high identification and top-5 rates over 300 generated 30-second queries from a 7-hour, 100-piece database under time scaling from 79% to 126%, and under combined time scaling, MPEG compression, and additive noise. *(p.5-p.6)*

## Study Design

*Non-clinical algorithm paper with empirical robustness experiments on time-scaled and degraded audio queries.*

## Methodology
The method constructs tempo-related feature sets rather than frame-regular feature sequences. Audio is preprocessed into a novelty curve, transformed into a comb-filter beat spectrogram, folded into the CBS, and then used to estimate tempo classes and beat positions. Features are attached only to beat positions: the beat period captures local tempo/time scale, the rhythm feature captures relative distance to the next significant beat-like event, and the meter feature samples local onset strength around beat subdivisions. Query matching uses a feature-set containment/overlap approach inherited from prior robust identification work, extended with scale and shift parameters for time-scaled query features. *(p.2-p.5)*

## Key Equations / Statistical Models

Positive novelty curve:

$$
N[x](t) := \sum_{k=0}^{M/2-1}\max(|X(t+1,k)|-|X(t,k)|,0)
$$

Where `X(t,k)` is the `k`th spectral component of frame `t` in the STFT feature sequence; only positive spectral changes are accumulated. *(p.2)*

Comb-filter recursion:

$$
y_p(t) := (1-\alpha)N[x](t) + \alpha y_p(t-p)
$$

Where each recursive filter `y_p` is parameterized by resonance period `p` and fixed resonance factor `alpha`; the paper uses `alpha = 0.5`. *(p.2)*

Beat spectrogram:

$$
B(t,p) := \sum_{\tau=-r}^{r}|y_p(t+\tau)|^2
$$

Where `B(t,p)` is resonance energy for resonance period `p` in a neighborhood of `2r+1` novelty samples around time `t`; the experiments use `r = 2300`, about 20 seconds. *(p.2)*

Tempo-octave sampling:

$$
\nu_i := 2^{(i-1)/L}\nu_1
$$

Where `nu_i` is the `i`th logarithmically spaced tempo, `nu_1` is the lower tempo bound, `L` is the number of samples per tempo octave, and `A = LK` is the total number of sampled tempi across `K` octaves. *(p.3)*

Cyclic beat spectrum component:

$$
c(t,\ell) := \sum_{k=0}^{K-1}B(t,p_{\ell+kL})
$$

Where all beat-spectrogram intensities in the same tempo class are summed across tempo octaves; in the experiments `nu_1 = 40`, `L = 30`, `A = 90`, and `K = 3`, covering 40-320 BPM. *(p.3)*

Cyclic tempo estimate:

$$
\nu'(t) := \arg\max_{\ell} c(t,\ell)
$$

Where `nu'(t)` is a tempo class rather than a concrete tempo because of the modular octave folding. *(p.4)*

Representative concrete tempo:

$$
\nu(t) := 80 \cdot 2^{\nu'(t)/L}
$$

Where the representative tempo octave is chosen in the 80-160 BPM range because many true musical tempi fall in that range. *(p.4)*

Local beat period:

$$
P(t) := \frac{1}{\nu(t)}
$$

Where `P(t)` is the reciprocal of the representative local tempo. *(p.4)*

Beat-position significance score:

$$
m(t) := \min\left(\frac{k_{\ell}}{\theta_1}, \frac{k_r}{\theta_1}, \frac{\kappa_{\ell}}{\theta_2}, \frac{\kappa_r}{\theta_2}, \frac{k_c}{\theta_3}, \frac{k_r}{\theta_3}\right)
$$

Where the six significance values come from local, global, and windowed maxima criteria on both left and right intervals around a local maximum; a maximum at position `t` is significant if and only if `m(t)` exceeds the beat period `P(t)`. *(p.4)*

Rhythm feature:

$$
R(t) := \frac{|\tau-t|}{P(t)}
$$

Where `tau` is the position of the next significant maximum and `P(t)` is the local beat period. *(p.5)*

Meter feature:

$$
M(t) := (N(t+\operatorname{round}(kP(t)/4)))^5_{k=0}
$$

Where six samples of the novelty curve around `t` at quarter-beat-period intervals define a local 6D meter feature; the sampling positions are rounded to the nearest novelty-curve sample. *(p.5)*

Feature-set matching:

$$
F[q] + T := \{[t+T, f] \mid [t,f] \in F[q]\}
$$

Where a query match to document `D` is represented by a shift parameter `T` such that the shifted query features are contained in a database feature set. *(p.5)*

Time-scaled feature-set matching:

$$
S \cdot F[q] + T := \{[St+T, Ss+T, f] \mid [t,s,f] \in F[q]\}
$$

Where `S` is the scaling parameter and `s` is a feature component reflecting the time-scale of a particular feature. *(p.5)*

Final audio feature set:

$$
F[x_i] := \{(t, P(t), [R(t), M(t)]) \mid t \text{ beat pos. of } N[x_i]\}
$$

Where each feature is attached to a detected beat position of the signal's novelty curve. *(p.5)*

## Parameters

| Name | Symbol | Units | Default | Range | Page | Notes |
|------|--------|-------|---------|-------|------|-------|
| Lowpass cutoff | - | Hz | 7350 | - | 2 | Preprocessing before downsampling. |
| Downsampled audio rate | - | kHz | 14.7 | - | 2 | Restricts signal content to fundamental frequencies and removes timbre information. |
| STFT step size | - | ms | 4.4 | - | 2 | Used to generate spectral vector sequence. |
| STFT window size | `M` | samples | 1024 | - | 2 | Spectral vector dimension is indexed up to `M/2 - 1`. |
| Comb-filter resonance factor | `alpha` | - | 0.5 | - | 2 | Fixed for all recursive filters. |
| Tempo range for comb filters | `nu` | BPM | 40-320 | 40-320 | 2, 3 | Beat spectrogram covers this range in experiments. |
| Beat-spectrogram smoothing radius | `r` | novelty samples | 2300 | - | 2 | Corresponds to about 20 seconds. |
| Tempo class lower bound | `nu_1` | BPM | 40 | - | 3 | Lower bound for CBS experiments. |
| Samples per tempo octave | `L` | samples/octave | 30 | - | 3 | Each tempo octave is sampled at 30 tempi. |
| Sampled tempi | `A` | tempi | 90 | - | 3 | `A = LK`. |
| Tempo octaves | `K` | octaves | 3 | - | 3 | Covers 40-320 BPM with `nu_1=40`. |
| Representative tempo octave | - | BPM | 80-160 | 80-160 | 4 | Used to convert tempo class to concrete representative tempo. |
| Local significance threshold | `theta_1` | beat periods | 1/16 | - | 4 | Eliminates small local maxima from noisy parts. |
| Global significance threshold | `theta_2` | beat periods | 1/2 | - | 4 | Enforces minimum inter-onset interval. |
| Windowed significance threshold | `theta_3` | beat periods | 3/2 | - | 4 | Avoids assigning significance to smaller peaks in noise-like passages. |
| Meter feature dimension | `M(t)` | samples | 6 | - | 5 | Samples novelty at `kP(t)/4` for `k=0..5`. |
| Meter quantization classes | - | classes | 32 | - | 5 | Continuous 6D meter features are quantized for index-based identification. |
| Test database size | - | pieces | 100 | - | 5 | Various genres. |
| Test database duration | - | h | 7 | - | 5 | Produces about 50,000 features. |
| Query count | - | queries | 300 | - | 6 | Three 30-second random excerpts per audio file: beginning, middle, end. |
| Query duration | - | s | 30 | - | 6 | Used in test generation. |
| Scaling factors tested | - | percent | 79-126 | 79-126 | 5, 6 | Tables report identification under several time-scale factors. |

## Effect Sizes / Key Quantitative Results

| Outcome | Measure | Value | CI | p | Population/Context | Page |
|---------|---------|-------|----|---|--------------------|------|
| Feature count | features | about 50,000 | - | - | 100 pieces, 7 hours | 6 |
| Query generation | queries | 300 | - | - | 30 s excerpts from beginning/middle/end of each audio | 6 |
| Time scaling 79% | ID / top-5 rate | 87% / 90% | - | - | Table 1 | 5 |
| Time scaling 84% | ID / top-5 rate | 95% / 97% | - | - | Table 1 | 5 |
| Time scaling 89% | ID / top-5 rate | 98% / 99% | - | - | Table 1 | 5 |
| Time scaling 94% | ID / top-5 rate | 98% / 99% | - | - | Table 1 | 5 |
| Time scaling 97% | ID / top-5 rate | 98% / 99% | - | - | Table 1 | 5 |
| Time scaling 103% | ID / top-5 rate | 99% / 99% | - | - | Table 1 | 5 |
| Time scaling 106% | ID / top-5 rate | 98% / 99% | - | - | Table 1 | 5 |
| Time scaling 112% | ID / top-5 rate | 98% / 99% | - | - | Table 1 | 5 |
| Time scaling 119% | ID / top-5 rate | 94% / 96% | - | - | Table 1 | 5 |
| Time scaling 126% | ID / top-5 rate | 90% / 93% | - | - | Table 1 | 5 |
| Combined scaling/compression/noise at 84% | ID / top-5 rate | 81% / 87% | - | - | 32 kbps MPEG and 6 dB SNR | 6 |
| Combined scaling/compression/noise at 100% | ID / top-5 rate | 100% / 100% | - | - | Undistorted center case | 6 |
| Combined scaling/compression/noise at 119% | ID / top-5 rate | 82% / 87% | - | - | 32 kbps MPEG and 6 dB SNR | 6 |
| Background noise 18 dB | ID rate | 98% | - | - | Unscaled query | 6 |
| Background noise 6 dB | ID rate | 92% | - | - | Unscaled query | 6 |
| MPEG 128 kbps | ID rate | 100% | - | - | Unscaled query | 6 |
| MPEG 32 kbps | ID rate | 96% | - | - | Unscaled query | 6 |
| Microphone recording at 30 cm | ID rate | 91% | - | - | Unscaled query | 6 |
| Microphone recording at 30 cm, 60 s query | ID rate | 97% | - | - | Longer query improves microphone case | 6 |

## Methods & Implementation Details
- Preprocess input audio with a 7350 Hz lowpass and downsample to 14.7 kHz to suppress timbre information and focus the signal content on fundamental frequencies. *(p.2)*
- Compute STFT frames every 4.4 ms with `M=1024`, then derive the positive novelty curve by summing only increases in magnitude spectrum bins. *(p.2)*
- Run a recursive comb-filter bank over the novelty curve for resonance periods corresponding to 40-320 BPM; smooth squared comb outputs over a 20-second neighborhood to form the beat spectrogram. *(p.2)*
- Fold the beat spectrogram into tempo octaves: tempi `nu_1` and `2^k nu_1` share tempo class membership, analogous to pitch-chroma classes. *(p.3)*
- Estimate local cyclic tempo class with `argmax_l c(t,l)` and choose a concrete representative tempo in the 80-160 BPM octave. *(p.4)*
- Detect beat positions by requiring local, global, and windowed significance criteria; local maxima are accepted only when the minimum normalized significance exceeds the local beat period. *(p.4)*
- Compute rhythm feature `R(t)` from the normalized distance from a beat position to the next significant maximum, using beat period for scale normalization. *(p.5)*
- Compute meter feature `M(t)` as six novelty samples at quarter-beat-period offsets and quantize it into 32 meter classes for index-based identification. *(p.5)*
- Construct audio features only at beat positions as `(t, P(t), [R(t), M(t)])`, using `P(t)` as the local time-scale feature and `R/M` as time-scale invariant local descriptors. *(p.5)*

## Figures of Interest
- **Fig. 1 (p.2):** Novelty curve, beat spectrogram, and local beat spectrum for the first 30 seconds of Britney Spears "Baby one more time"; illustrates resonance rows and local tempo spectrum.
- **Fig. 2 (p.3):** CBS calculation for two superposed periodic click sequences; shows tempo harmonics/subharmonics and the summed cyclic representation.
- **Fig. 3 (p.3):** Eight tempo octaves stacked as closed curves; the bold CBS curve is the sum over all tempo octaves.
- **Fig. 4 (p.4):** Local, global, and windowed significance criteria combined to yield significant maxima in a novelty curve.
- **Fig. 5 (p.4):** Rhythm feature extraction as normalized distance from beat position `t` to the next significant maximum `tau`.
- **Fig. 6 (p.5):** Six-dimensional meter feature extraction around a beat position by sampling the novelty curve over a beat period.

## Results Summary
On time-scaled 30-second queries, the method maintains first-rank identification at 87-99% and top-5 identification at 90-99% across 79-126% scaling. Performance is strongest near the original scale and declines at the most severe scale factors, especially under combined scaling, low-bitrate MPEG, and low SNR noise. For unscaled degradation-only tests, the tempo features remain strong under MPEG compression and noise, but the authors note that existing spectral local-feature methods may outperform them for some unscaled distorted cases. *(p.5-p.6)*

## Limitations
- CBS tempo classes are modular and therefore intentionally identify tempo classes rather than exact concrete tempo; representative tempo selection is a heuristic in the 80-160 BPM octave. *(p.4)*
- The paper says details of the time-scale identification indexing technique are beyond scope and points to prior work for the fast index. *(p.5)*
- For unscaled degraded audio, the authors acknowledge that existing methods using local spectral features can provide better results in some cases. *(p.6)*
- The proposed tempo/rhythm/meter features are intended to complement, not replace, chroma/harmonic features for broader classes of music. *(p.6)*

## Arguments Against Prior Work
- Spectral flatness, short-time Fourier, and chroma features can miss excerpts that lack salient harmonic progression or are dominated by temporal/rhythmic structure. *(p.1)*
- Prior time-scale invariant identification work improves robustness to scaling but may lack robustness against signal distortions; this paper uses tempo-related features as an additional signal family. *(p.2)*
- Simple beat-spectrum peak picking can confuse fundamental tempi with harmonics or subharmonics because beat spectra emphasize tempo multiples and fractions. *(p.3)*

## Design Rationale
- The cyclic construction is modeled after pitch chroma: just as notes separated by octaves share a pitch class, tempi related by powers of two share a tempo class. *(p.2-p.3)*
- Beat-position features are sparse and event-attached rather than frame-regular, matching the indexing approach inherited from robust audio identification. *(p.5)*
- Rhythm and meter descriptors are normalized by local beat period, making them invariant to time scaling by construction while beat period itself supplies the scale feature. *(p.5)*
- The conclusion explicitly positions CBS as complementary to chroma-based harmonic features for extending audio matching beyond harmonically salient music. *(p.6)*

## Testable Properties
- The novelty curve must ignore negative spectral changes by applying `max(|X(t+1,k)|-|X(t,k)|, 0)` before summation. *(p.2)*
- The comb-filter bank must cover 40-320 BPM in the reported experiments. *(p.2-p.3)*
- With `nu_1=40`, `L=30`, and `K=3`, the CBS must have 30 tempo classes and aggregate 90 sampled tempi across three octaves. *(p.3)*
- A local maximum is a beat position only if all three significance criteria jointly yield `m(t) > P(t)`. *(p.4)*
- Meter features should be 6D and quantized into 32 classes before index-based identification. *(p.5)*
- In Table 1 conditions, 112% scaling should still identify 98% at rank 1 and 99% in top 5. *(p.5)*
- Under severe combined 84% scaling, 32 kbps MPEG, and 6 dB SNR noise, ID rate should drop to about 81% and top-5 rate to about 87%. *(p.6)*

## Relevance to Project
This paper is a practical complement to chroma and spectral fingerprints in audioprint: it supplies a tempo/rhythm/meter feature family for robust identification under time-scale changes, especially where harmonic features are weak or where speed changes break frame-regular spectral matching.

## Open Questions
- [ ] How should CBS features be indexed in the current project without reproducing the prior closed-form indexing machinery from Bardeli and Kurth? *(p.5)*
- [ ] What weighting should combine CBS tempo/rhythm/meter evidence with chroma or landmark fingerprints for mixed harmonic/percussive catalogs? *(p.6)*
- [ ] Are the 40-320 BPM, `L=30`, `K=3`, and 20-second smoothing defaults suitable for short clips shorter than 30 seconds? *(p.2-p.6)*

## Related Work Worth Reading
- Muller, Kurth, and Clausen (2005) for chroma-based statistical features that the conclusion suggests combining with CBS. *(p.6)*
- Bardeli and Kurth (2004) for robust identification of time-scaled audio and indexing details beyond this paper's scope. *(p.5-p.6)*
- Scheirer (1998) for tempo and beat analysis with comb-filter methods. *(p.2, p.6)*
- Foote, Cooper, and Nam (2002) for audio retrieval by rhythmic similarity. *(p.2, p.6)*
- Bartsch and Wakefield (2005) for chroma-based audio thumbnailing and the pitch-chroma analogy used by CBS. *(p.3, p.6)*

## Collection Cross-References

### Already in Collection
- [Audio Matching via Chroma-Based Statistical Features](../Muller_2005_AudioMatchingChroma/notes.md) - cited as the chroma/harmonic matching feature family that CBS can complement with tempo, rhythm, and meter information.
- [Content-based Identification of Audio Material Using MPEG-7 Low Level Description](../Allamanche_2001_Content-BasedIdentificationAudio/notes.md) - cited through AudioID as an audio-identification baseline.
- [A Review of Audio Fingerprinting](../Cano_2005_ReviewAudioFingerprinting/notes.md) - cited as an overview of audio-identification and fingerprinting techniques.

### New Leads (Not Yet in Collection)
- Bardeli and Kurth (2004) - "Robust Identification of Time-Scaled Audio" - prior time-scaled identification and indexing details used by this paper.
- Scheirer (1998) - "Tempo and beat analysis of acoustic musical signals" - comb-filter tempo-analysis foundation.
- Kirovski and Attias (2002) - "Beat-ID: Identifying Music via Beat Analysis" - beat-analysis fingerprinting comparator.
- Foote, Cooper, and Nam (2002) - "Audio Retrieval by Rhythmic Similarity" - rhythmic-similarity retrieval background.
- Bartsch and Wakefield (2005) - "Audio thumbnailing of popular music using chroma-based representations" - pitch-chroma analogy and harmonic-feature complement.
- Goto (2003) - "A chorus-section detecting method for musical audio signals" - tempo/rhythm-related music structure feature background.
- Alonso, David, and Richard (2003) - "A study of tempo tracking algorithms from polyphonic music signals" - tempo tracking background.

### Supersedes or Recontextualizes
- (none)

### Cited By (in Collection)
- [A Novel Audio Fingerprinting Method Robust to Time Scale Modification and Pitch Shifting](../Zhu_2010_NovelAudioFingerprintingMethod/notes.md) - lists CBS as a tempo/time-scale-invariant alternative to compare against, while moving to spectrogram/SIFT local descriptors for pitch and time-scale robustness.
- [SIFT-based local spectrogram image descriptor: a novel feature for robust music identification](../Zhang_2015_SIFT-basedLocalSpectrogramImage/notes.md) - cites CBS as a tempo-related feature approach in the time-scale robust identification lineage.
- [Landmark-Based Audio Fingerprinting for DJ Mix Monitoring](../Sonnleitner_2016_Landmark-BasedAudioFingerprinting/notes.md) - cites CBS in its related work on time-scale invariant audio identification and robust monitoring.

### Conceptual Links (not citation-based)
- [Audio Matching via Chroma-Based Statistical Features](../Muller_2005_AudioMatchingChroma/notes.md) - strong connection: CBS directly complements CENS by adding tempo/rhythm/meter evidence for cases where harmonic progression alone is weak.
- [A Novel Audio Fingerprinting Method Robust to Time Scale Modification and Pitch Shifting](../Zhu_2010_NovelAudioFingerprintingMethod/notes.md) - moderate connection: both target time-scale invariance, but CBS uses tempo-class/rhythm/meter descriptors while Zhu uses local spectrogram image descriptors that also handle pitch shift.
- [SIFT-based local spectrogram image descriptor: a novel feature for robust music identification](../Zhang_2015_SIFT-basedLocalSpectrogramImage/notes.md) - moderate connection: Zhang gives a later scalable SIFT/LSH route to time-scale and pitch robustness, whereas CBS supplies sparse beat-position features and tempo-class invariance.
- [Panako - A Scalable Acoustic Fingerprinting System Handling Time-Scale and Pitch Modification](../Six_2014_PanakoScalableAcousticFingerprinting/notes.md) - moderate connection: both treat playback-speed/time-scale changes as first-class distortions; CBS uses tempo-related beat features, while Panako uses Constant-Q peak triplet hashes that can recover scale changes.
