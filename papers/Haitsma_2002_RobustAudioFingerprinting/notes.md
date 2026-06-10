---
title: "A Highly Robust Audio Fingerprinting System"
authors: "Jaap Haitsma; Ton Kalker"
year: 2002
venue: "ISMIR 2002"
doi_url: null
pages: 9
---

# A Highly Robust Audio Fingerprinting System

## One-Sentence Summary
Haitsma and Kalker specify a compact, robust audio fingerprinting pipeline that converts audio into 32-bit subfingerprints every 11.6 ms, groups 256 subfingerprints into a roughly 3-second identification block, and searches a large database through candidate positions generated from exact or reliability-expanded subfingerprint matches. *(p.1, p.4, p.6, p.7)*

## Problem Addressed
The paper targets practical identification of unknown audio clips against large music databases under perceptual-preserving degradations such as MP3 compression, GSM/mobile-phone transmission, equalization, filtering, resampling, D/A-A/D conversion, and noise. The key problem is not mathematical equality of waveforms, but high-probability matching of perceptually similar signals while keeping false positives, storage, and search latency low. *(p.1, p.2, p.4, p.5)*

## Key Contributions
- Defines audio fingerprinting as perceptual hashing: similar audio objects should produce similar fingerprints and dissimilar objects should produce dissimilar fingerprints, with a threshold `T` separating matches from non-matches. *(p.1, p.2)*
- Identifies five system design parameters: robustness, reliability, fingerprint size, granularity, and search speed/scalability, and explains their tradeoffs. *(p.2)*
- Gives an implementable extraction scheme: mono downsampled 5 kHz audio, 2048-sample frames, Hanning windows, 31/32 overlap, Fourier magnitude spectra, 33 log-spaced non-overlapping frequency bands from 300 Hz to 2000 Hz, band energies, and 32 bits from time-frequency energy-difference signs. *(p.4)*
- Gives a statistical false-positive analysis using bit-error rate (BER), normal/binomial approximations, and an experimentally corrected BER standard deviation. *(p.4, p.5)*
- Gives a scalable two-phase search design: first use 32-bit subfingerprint lookup/hash tables to propose candidate database positions, then perform full fingerprint-block BER comparisons only for candidates. *(p.6, p.7)*
- Adds soft-decoding candidate expansion by ranking bit reliabilities, enabling matching when no exact subfingerprint occurs among the 256 query subfingerprints. *(p.7, p.8)*

## Study Design

*Non-clinical algorithm paper with empirical robustness and search experiments.*

## Methodology
The authors design a stream-oriented fingerprint, measure robustness on four 44.1 kHz 16-bit stereo excerpts from different genres, apply a set of controlled signal degradations, compute BER between original and degraded fingerprint blocks, model false positive rates under random-bit assumptions adjusted for temporal correlation, and evaluate whether candidate-generation search finds matching database positions. *(p.4, p.5, p.8)*

## Key Equations / Statistical Models

Audio fingerprint function goal:

$$
\left|F(X)-F(Y)\right| \le T \quad \text{for similar } X,Y
$$

$$
\left|F(X)-F(Y)\right| > T \quad \text{for dissimilar } X,Y
$$

Where `F` maps an audio object to a fingerprint and `T` is the matching threshold. *(p.2)*

Subfingerprint bit definition:

$$
F(n,m)=
\begin{cases}
1, & \text{if } E(n,m)-E(n,m+1)-\left(E(n-1,m)-E(n-1,m+1)\right)>0\\
0, & \text{if } E(n,m)-E(n,m+1)-\left(E(n-1,m)-E(n-1,m+1)\right)\le 0
\end{cases}
$$

Where `E(n,m)` is the energy of band `m` in frame `n`; each bit compares the sign of the temporal change in the energy difference between adjacent frequency bands. *(p.4)*

Random-block false positive probability:

$$
P_f(\alpha)=\frac{1}{\sqrt{2\pi}}\int_{(1-2\alpha)\sqrt{n}}^{\infty} e^{-x^2/2}\,dx
=\frac{1}{2}\operatorname{erfc}\left(\frac{(1-2\alpha)\sqrt{n}}{\sqrt{2}}\right)
$$

Where `alpha` is BER, `n` is the number of fingerprint-block bits, and the model assumes i.i.d. bits approximated by a normal distribution. *(p.5)*

Correlation model for a symmetric binary source:

$$
E[x_i x_{i+k}]=a^{|k|}
$$

Where `a = 2q - 1` and `q` is the probability that adjacent symbols are the same. *(p.5)*

Exclusive-or correlation after comparing two sources:

$$
E[z_i z_{i+k}]=a^{2|k|}
$$

Where `Z` is the exclusive-or of two binary sequences. *(p.5)*

Approximate standard deviation of averaged correlated bit errors:

$$
\sqrt{\frac{1+a^2}{N(1-a^2)}}
$$

Where `N` is the number of consecutive samples being averaged. *(p.5)*

Correlation-factor increase in BER standard deviation:

$$
\sqrt{\frac{1+a^2}{1-a^2}}
$$

Where `a` is the correlation factor between subsequent fingerprint bits. *(p.5)*

Empirically corrected false positive probability:

$$
P_f(\alpha)=\frac{1}{2}\operatorname{erfc}\left(\frac{(1-2\alpha)\sqrt{n}}{3\sqrt{2}}\right)
$$

Where the divisor 3 accounts for the measured BER distribution standard deviation being about three times the i.i.d. expectation. *(p.5)*

Average exact subfingerprint list length in a 10,000-song database:

$$
0.058=\frac{250\cdot 10^6}{2^{32}}
$$

Where the database contains roughly 250 million subfingerprints and each 32-bit subfingerprint value is assumed equally likely. *(p.7)*

Average exact-search comparisons per query block:

$$
15 = 0.058 \times 256
$$

Where a query block contains 256 subfingerprints. In practice non-uniformity increases this to about 300 comparisons. *(p.7)*

## Parameters

| Name | Symbol | Units | Default | Range | Page | Notes |
|------|--------|-------|---------|-------|------|-------|
| Audio sample rate after preprocessing | - | Hz | 5000 | Frequencies below 2000 retained | p.4 | Input is downsampled to mono at 5 kHz after low-pass filtering. |
| Relevant spectral range | - | Hz | - | 300-2000 | p.4 | Frequency bands lie in this range, chosen for human auditory relevance. |
| Frame length | - | samples | 2048 | - | p.4 | FFT is computed per frame. |
| Frame duration at 5 kHz | - | s | 0.4096 | - | p.4 | Implied by 2048 samples at 5 kHz. |
| Window type | - | - | Hanning | - | p.4 | Frames are weighted by a Hanning window. |
| Frame overlap factor | - | - | 31/32 | - | p.4 | Produces one subfingerprint every 11.6 ms. |
| Subfingerprint period | - | ms | 11.6 | - | p.4, p.9 | One 32-bit subfingerprint per interval. |
| Number of frequency bands | - | bands | 33 | - | p.4 | Non-overlapping log-spaced bands. |
| Bits per subfingerprint | - | bits | 32 | - | p.4 | Produced from adjacent-band temporal energy-difference signs. |
| Subfingerprints per fingerprint block | - | count | 256 | - | p.4, p.9 | Basic matching unit. |
| Bits per fingerprint block | n | bits | 8192 | 32 x 256 | p.5 | Used in BER/false-positive analysis. |
| Fingerprint block granularity | - | s | 3 | Approximately 3 | p.4, p.9 | Basic audio duration used to identify a song. |
| BER threshold | alpha | - | 0.35 | Less than 2867 errors out of 8192 | p.5 | Used experimentally as the match threshold. |
| False positive rate at alpha = 0.35 | Pf | probability | 3.6e-20 | - | p.5, p.9 | From corrected BER model. |
| BER database sample size | - | songs | 10000 | - | p.5 | Used to measure distribution from random fingerprint-block pairs. |
| Random BER pair count | - | pairs | 100000 | - | p.5 | Used for measured BER distribution. |
| Measured BER standard deviation | sigma | - | 0.0148 | - | p.5 | About 3x the i.i.d. expectation of 0.0055. |
| Moderate database size in examples | - | songs | 10000 | - | p.6, p.7 | Average song length 5 minutes. |
| Subfingerprints in 10,000-song database | - | count | 250000000 | - | p.6, p.7 | Search-scale example. |
| Brute-force comparison rate | - | comparisons/s | 200000 | - | p.6 | Modern PC estimate in paper. |
| Brute-force search time | - | minutes | 20 | - | p.6 | For 250 million fingerprint block comparisons. |
| Exact subfingerprint lookup average list size | - | positions | 0.058 | - | p.7 | Under uniform 32-bit subfingerprint distribution. |
| Practical exact-search comparisons | - | comparisons/query | 300 | - | p.7 | Non-uniform distribution inflates candidate count by about 20x. |
| Practical exact-search time | - | ms | 1.5 | - | p.7 | Modern PC estimate. |
| Search speedup versus brute force | - | factor | 800000 | - | p.7 | Lookup/hash candidate generation before full BER. |
| Hamming-distance-1 candidate expansion | - | factor | 33 | - | p.7 | Original subfingerprint plus one toggled bit among 32. |
| Hamming-distance-3 naive expansion | - | factor | 5489 | - | p.7 | Unacceptable for mobile-phone settings if blindly toggling bits. |
| Reliability-ranked expansion for 3 unreliable bits | - | candidates/subfingerprint | 8 | 2^3 | p.8 | Toggles least reliable bits only. |
| Most-probable candidates per subfingerprint in robust search | - | count | 1024 | - | p.8 | Used for heavily distorted audio. |
| Equalizer frequency points | - | Hz | - | 31, 62, 125, 250, 500, 1k, 2k, 4k, 8k, 16k | p.5 | 10-band equalization experiment. |
| Equalizer gains | - | dB | - | Alternating -3, +3 | p.5 | Applied at listed frequencies. |
| Band-pass cutoff frequencies | - | Hz | - | 100 and 6000 | p.5 | Second-order Butterworth filter. |
| Time-scale modification | - | percent | - | +4 and -4 | p.5 | Tempo changes, pitch unaffected. |
| Linear speed change | - | percent | - | +1, -1, +4, -4 | p.6 | Pitch and tempo both change. |
| Noise addition magnitude | - | quantization steps | 512 | - | p.6 | Uniform white noise. |
| Resampling rates | - | kHz | - | 22.05 and 44.10 | p.6 | Downsample then upsample. |

## Effect Sizes / Key Quantitative Results

| Outcome | Measure | Value | CI | p | Population/Context | Page |
|---------|---------|-------|----|---|--------------------|------|
| MP3 128 kbps robustness | BER | 0.078-0.085 | - | - | Four excerpts: Orff, Sinead, Texas, AC/DC | p.6 |
| MP3 32 kbps robustness | BER | 0.096-0.174 | - | - | Four excerpts | p.6 |
| RealMedia 20 kbps robustness | BER | 0.138-0.210 | - | - | Four excerpts | p.6 |
| GSM full-rate robustness | BER | 0.144-0.181 | - | - | Four excerpts | p.6 |
| GSM C/I 4 dB robustness | BER | 0.247-0.324 | - | - | Four excerpts; still below 0.35 threshold | p.6 |
| All-pass filtering robustness | BER | 0.015-0.027 | - | - | Four excerpts | p.6 |
| Amplitude compression robustness | BER | 0.052-0.113 | - | - | Four excerpts | p.6 |
| Equalization robustness | BER | 0.045-0.066 | - | - | Four excerpts | p.6 |
| Echo addition robustness | BER | 0.139-0.157 | - | - | Four excerpts | p.6 |
| Band-pass filter robustness | BER | 0.024-0.038 | - | - | Four excerpts | p.6 |
| Time-scale +4 percent | BER | 0.055-0.206 | - | - | Four excerpts | p.6 |
| Time-scale -4 percent | BER | 0.044-0.207 | - | - | Four excerpts | p.6 |
| Linear speed +4 percent | BER | 0.355-0.472 | - | - | Four excerpts; exceeds threshold | p.6 |
| Linear speed -4 percent | BER | 0.431-0.467 | - | - | Four excerpts; exceeds threshold | p.6 |
| Resampling | BER | 0.000 | - | - | All four excerpts | p.6 |
| Exact-candidate hits, resampling | hits | 254-256 | - | - | Nearly all subfingerprints generate database hits | p.8 |
| Exact-candidate hits, linear speed ±4 percent | hits | 0 or 1 | - | - | Large speed change breaks matching without prescaling | p.8 |
| Robust candidate hits with 1024 candidates, GSM C/I 4 dB | hits | 0-12 | - | - | Better but still sometimes no useful hits because BER can exceed threshold | p.8 |

## Methods & Implementation Details
- Audio is treated as a stream, producing a stream of 32-bit subfingerprints; a single subfingerprint is not intended to identify a clip, but a block of 256 subfingerprints is. *(p.4)*
- Use only magnitude spectra, not Fourier phase, because the human auditory system is relatively insensitive to phase and phase is sensitive to frame boundaries. *(p.4)*
- Compute 33 band energies on a logarithmic frequency scale, then derive 32 bits by thresholding temporal changes of adjacent-band energy differences. *(p.4)*
- The large frame overlap makes subfingerprints similar and slowly varying in time, which improves robustness to frame-boundary mismatch but introduces correlation that must be accounted for in false-positive analysis. *(p.4, p.5)*
- Candidate generation via exact 32-bit subfingerprint lookup can be implemented as a hash table rather than an infeasible dense `2^32` lookup table. *(p.7)*
- After candidate positions are generated, compare the full 256-subfingerprint block against database blocks from approximately `p-255` to `p`, and accept if BER is below 0.35. *(p.8)*
- If exact candidate positions fail, generate probable alternatives by toggling bits with the lowest reliability rankings; ranking 1 means least reliable and ranking 32 most reliable. *(p.7, p.8)*
- Large linear speed changes mainly fail because of frame timing and spectral scaling misalignment; appropriate prescaling, potentially exhaustive search over scale factors, can solve that class of degradation. *(p.6, p.8)*

## Figures of Interest
- **Fig 1 (p.4):** Fingerprint extraction block diagram: framing, Fourier transform, absolute value, band division, energy computation, delay, temporal-frequency energy-difference derivation, and thresholding into bits.
- **Fig 2 (p.4):** 256 x 32 fingerprint-block visualizations for original and MP3-compressed audio, with bit errors in black and BER = 0.078.
- **Fig 3 (p.5):** Measured BER log-PDF versus normal distribution; measured standard deviation is 0.0148.
- **Fig 4 (p.6):** Bit errors per subfingerprint for MP3 128 kbps "O Fortuna" showing some error-free subfingerprints.
- **Fig 5 (p.6):** Bit errors per subfingerprint and most reliable erroneous bit, supporting reliability-ranked expansion.
- **Fig 6 (p.7):** Fingerprint database layout with a 32-bit lookup/hash table pointing to song/time positions.

## Results Summary
Most tested degradations remain below the BER threshold of 0.35, including MP3 compression down to 32 kbps, RealMedia 20 kbps, GSM, GSM with 4 dB carrier-to-interference ratio, filtering, amplitude compression, equalization, echo addition, noise, resampling, and D/A-A/D conversion. Large linear speed changes of ±4 percent exceed the threshold and require prescaling. Exact subfingerprint candidate generation is extremely fast for mild degradations, while reliability-expanded candidates help heavily distorted examples but cannot rescue cases whose BER already exceeds threshold. *(p.6, p.8)*

## Limitations
The algorithm is sensitive to large linear speed changes unless a prescaling/search-over-scale mechanism is added. Dense exact `2^32` lookup tables are often infeasible on limited-memory systems, requiring sparse hash-table implementations. Blind Hamming-neighborhood expansion quickly becomes too expensive: distance-1 costs 33x and distance-3 costs 5489x, so reliability information is necessary for practical robust expansion. Some heavily degraded fingerprint blocks do not generate hits even with 1024 probable candidates per subfingerprint. *(p.7, p.8)*

## Arguments Against Prior Work
- Cryptographic hashes are inappropriate because perceptually similar signals can be mathematically different, and one bit of object difference can completely change a cryptographic hash. *(p.2)*
- Mathematical equality of fingerprints cannot model perceptual similarity because perceptual similarity is not transitive. *(p.2)*
- Semantic features such as genre, beats-per-minute, and mood are harder to compute, can be ambiguous, may drift over time, and are not universally applicable. *(p.3)*
- File-name based filtering is unreliable because users can intentionally misspell names; Napster's early filename filter is presented as an example. *(p.3)*
- Brute-force database search is not viable at realistic database sizes: about 250 million fingerprint-block comparisons would take about 20 minutes at 200,000 comparisons/s. *(p.6)*

## Design Rationale
- Bit-string fingerprints are chosen over real-valued vectors to reduce search complexity and permit bit-count/Hamming-distance comparisons. *(p.3)*
- The fingerprint is intentionally allowed to contain thousands of bits per block because exact reconstruction or every-bit robustness is not required; reliable identification is possible even when a fraction of bits are wrong. *(p.3, p.4)*
- Streaming subfingerprints solve granularity problems: any 3-second interval can be matched instead of requiring whole-file identification. *(p.3, p.4)*
- Log-spaced frequency bands are chosen because the auditory system is approximately logarithmic in frequency. *(p.4)*
- Large temporal overlap improves robustness to frame-boundary mismatch at the cost of correlated errors. *(p.4, p.5)*
- Candidate generation from subfingerprint lookup drastically reduces search from brute-force block comparisons to a small set of likely time positions. *(p.6, p.7)*

## Testable Properties
- A conforming extraction implementation should output one 32-bit subfingerprint approximately every 11.6 ms. *(p.4, p.9)*
- A fingerprint block should contain 256 subfingerprints and therefore 8192 bits. *(p.4, p.5)*
- A match should be accepted experimentally when BER is below 0.35, i.e. fewer than 2867 bit errors in 8192 bits. *(p.5)*
- MP3 128 kbps versions of the four tested excerpts should produce BER below 0.09. *(p.6)*
- Resampling down to 22.05 kHz and back to 44.10 kHz should produce BER 0.000 in the reported setup. *(p.6)*
- Linear speed changes of ±4 percent should exceed the default BER threshold without prescaling. *(p.6)*
- Exact subfingerprint lookup over a 10,000-song database should require on the order of hundreds of candidate block comparisons per query, not millions. *(p.7)*
- Reliability-ranked expansion should consider `2^k` candidates when toggling the `k` least reliable bits of a subfingerprint. *(p.8)*

## Relevance to Project
This paper is a direct implementation target for an audio-fingerprinting project: it gives concrete frame geometry, feature extraction, bit derivation, matching threshold, BER model, candidate-generation database layout, and robustness tests that can become unit tests and benchmark fixtures.

## Open Questions
- [ ] The paper does not specify the exact 33 band boundaries beyond 300-2000 Hz and logarithmic spacing. *(p.4)*
- [ ] The reliability metric for each bit is described conceptually but not fully formalized in an equation. *(p.7, p.8)*
- [ ] The prescaling strategy for large linear speed changes is suggested but not specified as a complete algorithm. *(p.6, p.8)*
- [ ] The paper reports a 16-tap FIR low-pass filter but does not provide coefficients. *(p.4)*

## Related Work Worth Reading
- Allamanche et al., "AudioID: Towards Content-Based Identification of Audio Material," 2001, for a contemporary industrial audio identification approach. *(p.9)*
- Haitsma, Kalker, and Oostveen, "Robust Audio Hashing for Content Identification," 2001, for the authors' prior related hash work. *(p.9)*
- Oostveen, Kalker, and Haitsma, "Feature Extraction and a Database Strategy for Video Fingerprinting," 2002, for related database strategy ideas. *(p.9)*
- Logan, "Mel Frequency Cepstral Coefficients for Music Modeling," 2000, for MFCC background. *(p.9)*

## Collection Cross-References

### Already in Collection
- (none cited directly in this paper)

### New Leads (Not Yet in Collection)
- Allamanche et al. (2001) — "AudioID: Towards Content-Based Identification of Audio Material" — relevant as another content-based audio identification system.
- Haitsma, Kalker, and Oostveen (2001) — "Robust Audio Hashing for Content Identification" — relevant as prior work by the same authors on robust audio hashing.
- Oostveen, Kalker, and Haitsma (2002) — "Feature Extraction and a Database Strategy for Video Fingerprinting" — relevant for related large-scale fingerprint database design.
- Logan (2000) — "Mel Frequency Cepstral Coefficients for Music Modeling" — relevant for alternative audio feature extraction.

### Cited By (in Collection)
- [An Industrial-Strength Audio Search Algorithm](../Wang_2003_IndustrialStrengthAudioSearch/notes.md) — cites this paper as a directly comparable robust audio fingerprinting system.
- [Waveprint: Efficient wavelet-based audio fingerprinting](../Baluja_2008_WaveprintEfficientWavelet-basedAudio/notes.md) - cites this paper as the compact BFCC/subfingerprint baseline that Waveprint extends with longer wavelet-based signatures and MinHash/LSH retrieval.
- [A Review of Audio Fingerprinting](../Cano_2005_ReviewAudioFingerprinting/notes.md) - cites this paper as a concrete robust audio fingerprinting system using bark-band binary subfingerprints and inverted lookup.
- [Neural Audio Fingerprint for High-Specific Audio Retrieval Based on Contrastive Learning](../Chang_2020_NeuralAudioFingerprintHigh-specific/notes.md) - cites this paper as a classic robust audio fingerprinting baseline that learned segment embeddings aim to surpass for high-specific retrieval.
- [Panako - A Scalable Acoustic Fingerprinting System Handling Time-Scale and Pitch Modification](../Six_2014_PanakoScalableAcousticFingerprinting/notes.md) - cites this paper as a robust fingerprinting predecessor while targeting the larger speed/pitch-scale failure mode that Haitsma leaves to prescaling.
- [Distortion Discriminant Analysis for Audio Fingerprinting](../Burges_2003_DistortionDiscriminantAnalysis/notes.md) - cites Haitsma/Kalker as robust audio hashing work and provides a learned DDA/OPCA alternative for distortion-trained feature extraction.
- [Audio Fingerprinting: Nearest Neighbor Search in High Dimensional Binary Spaces](../Miller_2005_AudioFingerprintingNearestNeighbor/notes.md) - assumes Haitsma/Kalker-style 8192-bit fingerprints and focuses on scalable Hamming-space nearest-neighbor search.
- [Audio fingerprinting based on normalized spectral subband centroids](../Seo_2005_AudioFingerprintingNormalizedSpectral/notes.md) - cites this paper as a robust audio fingerprinting baseline before proposing normalized spectral subband centroids and squared-Euclidean thresholding as an alternative feature/matching design.

### Supersedes or Recontextualizes
- (none)

### Conceptual Links (not citation-based)
- [An Industrial-Strength Audio Search Algorithm](../Wang_2003_IndustrialStrengthAudioSearch/notes.md) — strong connection: both solve short-query music identification at large database scale, but Haitsma uses dense BER over 256 32-bit subfingerprint blocks while Wang uses sparse spectrogram-peak landmark hashes and offset-histogram voting.
- [Waveprint: Efficient wavelet-based audio fingerprinting](../Baluja_2008_WaveprintEfficientWavelet-basedAudio/notes.md) - strong connection: Waveprint keeps the same short-query robust identification problem but replaces BFCC frame-difference subfingerprints with longer spectrogram-image wavelet signatures, MinHash, and LSH candidate retrieval.
- [Panako - A Scalable Acoustic Fingerprinting System Handling Time-Scale and Pitch Modification](../Six_2014_PanakoScalableAcousticFingerprinting/notes.md) - strong connection: Panako attacks the linear speed and pitch-scale robustness gap that Haitsma identifies as requiring prescaling or scale search, using Constant-Q triplet hashes and alignment checks instead of BER block matching.
- [Audio Fingerprinting: Nearest Neighbor Search in High Dimensional Binary Spaces](../Miller_2005_AudioFingerprintingNearestNeighbor/notes.md) - strong connection: Miller uses this paper's 8192-bit binary fingerprint representation as the input to a probabilistic byte-trie Hamming-search backend.
- [Perceptual Audio Hashing Functions](../Ozer_2005_PerceptualAudioHashingFunctions/notes.md) - strong connection: both define robust perceptual hashes for audio identification, but Ozer et al. use real-valued periodicity and SVD-MFCC sequences while Haitsma uses binary bark-band energy-difference subfingerprints and BER matching.
- [Robust Audio Hashing for Audio Identification](../Ozer_2004_RobustAudioHashingAudioIdentification/notes.md) - strong connection: this short Ozer report explores the same robust audio hashing problem with periodicity/SVD-MFCC features instead of Haitsma's bark-band binary hash stream.
