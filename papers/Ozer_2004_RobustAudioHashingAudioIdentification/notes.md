---
title: "Robust Audio Hashing for Audio Identification"
authors: "Hamza Ozer, Bulent Sankur, Nasir Memon"
year: 2004
venue: "EUSIPCO"
doi_url: null
pages: "2091-2094"
---

# Robust Audio Hashing for Audio Identification

Extraction provenance: read page images `pngs/page-000.png` through `pngs/page-003.png`.

## One-Sentence Summary
This short EUSIPCO paper proposes and evaluates three perceptual audio hashes for audio identification: LSPE periodicity, correlation peak periodicity, and SVD-compressed MFCCs.

## Problem Addressed
The paper seeks robust hashes for content identification, not cryptographic data authentication: hashes should be insensitive to nonmalicious audio processing such as filtering, compression, A/D-D/A conversion, and similar operations, but sensitive enough to distinguish different audio content. *(p.2091)*

## Key Contributions
- Proposes three concise audio hash functions based on frame-level time-frequency characteristics. *(p.2091)*
- Defines two desiderata: robustness against acceptable signal manipulations and uniqueness/randomness across distinct audio documents. *(p.2091)*
- Presents two periodicity-based hashes: parametric LSPE and nonparametric correlation peak estimation. *(p.2091-p.2092)*
- Presents an SVD-MFCC hash that summarizes the time course of MFCCs by singular values. *(p.2092-p.2093)*
- Reports robustness against 11 attack types and uniqueness over 200 same-speaker utterances. *(p.2093-p.2094)*

## Study Design

## Methodology
The input signal is split into frames, windowed, preprocessed to emphasize periodic structure, and then transformed into either periodicity sequences or an MFCC/SVD signature. Periodicity estimates are smoothed by a seven-tap moving average to reduce desynchronization effects. Hash similarity is measured by normalized correlation between original and test hash sequences. *(p.2091-p.2093)*

## Key Equations / Statistical Models

$$
s(i)=s_0(i)+n(i), \quad i=1,2,\ldots,N
$$
Where `s(i)` is the input signal, `s_0(i)` is the periodic component, `n(i)` is the nonperiodic component, and `N` is the frame length. *(p.2092)*

$$
\hat{s}_0(i)=\sum_{h=0}^{K_0}\frac{s(i+h\hat{P}_0)}{K_0},\quad 1\le i\le\hat{P}_0,\quad P_{min}\le\hat{P}_0\le P_{max}
$$
Where `P_min` and `P_max` delimit the allowable period range and `K_0=[(N-i)/P_0]+1` is the number of periods in the analysis frame. *(p.2092)*

$$
R_1(\hat{P}_0)=\frac{I_0(\hat{P}_0)-I_1(\hat{P}_0)}{\sum_{i=1}^{N}s^2(i)-I_1(\hat{P}_0)}
$$
Where `R_1` is the normalized periodicity measure. The estimated period is the argument maximizing `R_1`. *(p.2092)*

$$
I_1(\hat{P}_0)=\sum_{i=1}^{\hat{P}_0}\sum_{h=0}^{K_0}\frac{s(i+h\hat{P}_0)^2}{K_0}
$$
Where `I_1` represents the diagonal energy contribution used in the normalized periodicity measure. *(p.2092)*

$$
I_0(\hat{P}_0)=\sum_{i=1}^{\hat{P}_0}\frac{\left[\sum_{h=0}^{K_0}s(i+h\hat{P}_0)\right]^2}{K_0}
$$
Where `I_0` represents the folded periodic component energy. *(p.2092)*

$$
A=UDV^T
$$
Where `A` is the `F x M` MFCC-feature matrix, `D` contains singular values, and the first few diagonal elements of `D` summarize the time-frequency landscape. *(p.2093)*

## Parameters

| Name | Symbol | Units | Default | Range | Page | Notes |
|------|--------|-------|---------|-------|------|-------|
| Input sampling rate | - | kHz | 16 | - | 2093 | Experimental utterances sampled at 16 kHz. |
| Frame length | - | ms | 25 | - | 2093 | Periodicity frame length. |
| Frame overlap | - | percent | 50 | - | 2093 | Used for periodicity hashes. |
| LSPE minimum period | `P_min` | samples | 40 | - | 2093 | Equivalent to 400 Hz at 16 kHz. |
| LSPE maximum period | `P_max` | samples | 320 | - | 2093 | Equivalent to 50 Hz at 16 kHz. |
| Frequency range | - | Hz | 50-400 | 50-400 | 2093 | Admissible periods for the 16 kHz-sampled signal. |
| Low-pass cutoff | - | Hz | 900 | - | 2093 | Preprocessing before LPC inverse filter. |
| LPC inverse filter order | - | taps | 4 | - | 2093 | Used after low-pass filtering. |
| Postprocessing smoother | - | taps | 7 | - | 2092 | Moving average for desynchronization robustness. |
| Correlation periodicity threshold | `R` | dimensionless | 0.5 | 0-1 | 2092 | Below threshold, frame is declared aperiodic. |
| MFCC coefficients | - | features/frame | 13 | - | 2093 | Creates `F x 13` feature matrix. |
| Singular values retained | - | count | 1 | 1-3 | 2093 | One singular value judged adequate; 1-3 were tested. |
| EPM hash rate | - | samples/s | 79 | - | 2093 | Estimation-based periodicity method. |
| CPM hash rate | - | samples/s | 79 | - | 2093 | Correlation-based periodicity method. |
| SVDM hash rate | - | samples/s | 26 | 26, 52, 78 | 2093 | 1, 2, or 3 eigenvalues/singular values. |
| Speech database size | - | utterances | 200 | - | 2093 | Same-speaker 3-4 s distinct utterances. |
| Utterance length | - | s | 3-5 | 3-5 | 2093 | Audio database utterances. |

## Effect Sizes / Key Quantitative Results

| Outcome | Measure | Value | CI | p | Population/Context | Page |
|---------|---------|-------|----|---|--------------------|------|
| Robustness minimum similarities | min correlation | CPM 0.80, EPM 0.85, SVDM 0.95 | - | - | All considered attacks | 2093 |
| Uniqueness worst-case maxima | max distinct-object similarity | EPM 0.51, CPM 0.56, SVDM 0.70 | - | - | 200 same-speaker utterances | 2093-p.2094 |
| Robustness gap | min attacked same-object minus max distinct-object | EPM 0.34, CPM 0.24, SVDM 0.25 | - | - | From reported minima/maxima | 2094 |
| Attack NsyA | correlation | EPM 0.96, CPM 0.95, SVDM 0.99 | - | - | Noise addition 20 dB SNR | 2093-p.2094 |
| Attack Pdec | correlation | EPM 0.88, CPM 0.91, SVDM 0.98 | - | - | Lower pitch 1% | 2093-p.2094 |
| Attack Tcomp | correlation | EPM 0.88, CPM 0.80, SVDM 0.99 | - | - | Time compression 4% | 2093-p.2094 |

## Methods & Implementation Details
- Periodicity methods preprocess frames by band-pass-like LPC filtering to remove short-term dependencies, estimate frame frequencies, and then smooth the time series with a seven-tap moving average. *(p.2092)*
- LSPE computes the period value for each frame by maximizing Friedman's normalized periodicity measure. *(p.2092)*
- Correlation peak estimation uses the lag of the first autocorrelation peak in the LPC-filtered signal and is cheaper than mean-square estimation. *(p.2092)*
- MFCC extraction uses short-time Fourier transform, log magnitude spectrum, mel-spaced smoothing, and a time-domain transform such as DCT. *(p.2093)*
- The SVD method forms an `F x M` matrix from per-frame MFCC vectors, decomposes it, and uses one to three singular values as the signature. *(p.2093)*
- Eleven attack types are tested: 3:1 compression below 10 dB, downsampling to 8 kHz, upsampling to 44.1 kHz, 20 dB SNR noise, denoising after noise, denoising clean signal, pitch raise 1%, pitch lower 1%, time compression 4%, random crop total 8%, and telephone filtering 135-3700 Hz. *(p.2093)*

## Figures of Interest
- **Fig. 1 (p.2092):** Periodicity estimator block diagram with LSPE and correlation branches.
- **Fig. 2 (p.2094):** Similarity histograms for EPM, CPM, and SVDM; distinct objects are solid and attacked same-object hashes are dashed.
- **Table 1 (p.2094):** Robustness correlations for all 11 attack labels.

## Results Summary
SVDM is the most robust method in this short paper, with minimum same-object attacked similarity 0.95 across attacks. EPM and CPM are less robust but more unique by the paper's worst-case distinct-object maxima: 0.51 and 0.56 versus 0.70 for SVDM. The conclusion states that all three methods work satisfactorily, with SVDM more robust, and that future work should focus on quantization and encoding schemes. *(p.2093-p.2094)*

## Limitations
- The speech uniqueness experiment uses same-speaker utterances, which is a worst case for confounding but still a small 200-utterance setting. *(p.2093)*
- SVDM is more robust but less unique in the reported maximum distinct-object similarity. *(p.2093-p.2094)*
- The paper does not provide a full database search backend or binarized representation. *(p.2094)*
- Future work is explicitly needed on quantization and encoding schemes. *(p.2094)*

## Arguments Against Prior Work
- Cryptographic authentication hashes are too fragile for audio identification because robust audio identification must tolerate signal-processing operations that leave perceptual content intact. *(p.2091)*
- Existing audio fingerprinting methods include PCA, MFCC, adaptive quantization, and channel coding; this paper positions periodicity and SVD-MFCC as alternative concise signatures. *(p.2091)*

## Design Rationale
- Periodicity is used because speech, music, and many environmental sounds exhibit inherent periodic structure. *(p.2091-p.2092)*
- LPC filtering is used to remove short-term dependencies and bring forward periodicity. *(p.2092)*
- The 0.5 confidence threshold prevents pitchless/unvoiced/silence frames from contributing unreliable periods. *(p.2092)*
- SVD is used to reduce an `F x M` MFCC matrix into a small invertible square summary, preserving robustness while compressing the signature. *(p.2093)*

## Testable Properties
- With 16 kHz audio and the paper's 25 ms / 50% overlap framing, EPM and CPM should emit about 79 samples/s. *(p.2093)*
- SVDM using one, two, or three singular values should emit about 26, 52, or 78 samples/s. *(p.2093)*
- Frames with first autocorrelation peak confidence below 0.5 should be declared aperiodic. *(p.2092)*
- SVDM should keep correlations at or above 0.95 under the paper's 11 attack labels. *(p.2093-p.2094)*
- A same-speaker 200-utterance uniqueness test should show worst-case distinct-object similarities near 0.51 for EPM, 0.56 for CPM, and 0.70 for SVDM. *(p.2093-p.2094)*

## Relevance to Project
This paper is a compact implementation precursor to the 2005 journal paper and gives a small, reproducible classical baseline for `audioprint`: periodicity hashes, SVD-MFCC hashes, attack labels, expected hash rates, and separation margins.

## Open Questions
- [ ] How should these real-valued hash streams be quantized or encoded for fast lookup? *(p.2094)*
- [ ] How do the reported separation margins behave on larger and more diverse music libraries? *(p.2093-p.2094)*
- [ ] Can SVDM's robustness be retained while improving uniqueness? *(p.2093-p.2094)*

## Related Work Worth Reading
- Haitsma, Kalker, and Oostveen (2001) for robust audio hashing for content identification. *(p.2094)*
- Mihcak and Venkatesan (2001) for perceptual audio hashing and information hiding. *(p.2094)*
- Burges, Platt, and Jana (2003) for distortion discriminant analysis. *(p.2094)*
- Logan (2000) for MFCCs in music modeling. *(p.2094)*

## Collection Cross-References

### Already in Collection
- [A Perceptual Audio Hashing Algorithm: A Tool for Robust Audio Identification and Information Hiding](../Mihcak_2001_PerceptualAudioHashingAlgorithm/notes.md) - cited as a prior perceptual audio hash for robust identification and information hiding.
- [Distortion Discriminant Analysis for Audio Fingerprinting](../Burges_2003_DistortionDiscriminantAnalysis/notes.md) - cited as a distortion-aware audio fingerprinting baseline.

### New Leads (Not Yet in Collection)
- Haitsma, Kalker, and Oostveen (2001) - "Robust audio hashing for content identification" - direct robust audio hashing precursor.
- Kurth and Scherzer (2003) - "Robust real-time identification of PCM audio sources" - real-time PCM-source identification baseline.
- Sukittanon and Atlas (2002) - "Modulation frequency features for audio fingerprinting" - modulation-frequency feature baseline.
- Logan (2000) - "Mel frequency cepstral coefficients for music modeling" - MFCC feature reference.
- Irwin (1979) - "Periodicity estimation in the presence of noise" - source for the LSPE periodicity estimator.
- Friedman (1978) - "Pseudo-maximum-likelihood speech pitch extraction" - source for normalized periodicity estimation.

### Supersedes or Recontextualizes
- (none)

### Cited By (in Collection)
- [Perceptual Audio Hashing Functions](../Ozer_2005_PerceptualAudioHashingFunctions/notes.md) - extended journal treatment of the same LSPE/CPE/SVD-MFCC method family.

### Conceptual Links (not citation-based)
- [Perceptual Audio Hashing Functions](../Ozer_2005_PerceptualAudioHashingFunctions/notes.md) - strong connection: the later journal paper expands this short report with more attacks, larger datasets, verification/identification ROC analysis, keyed hashing, broadcast monitoring, and speaker-variability analysis.
- [A Highly Robust Audio Fingerprinting System](../Haitsma_2002_RobustAudioFingerprinting/notes.md) - strong connection: both implement robust perceptual audio hashing for content identification, but Haitsma uses dense binary subfingerprints while Ozer et al. use real-valued periodicity and SVD-MFCC summaries.
- [A Perceptual Audio Hashing Algorithm: A Tool for Robust Audio Identification and Information Hiding](../Mihcak_2001_PerceptualAudioHashingAlgorithm/notes.md) - moderate connection: both are robust perceptual hashes for identification/information hiding, but Mihcak uses MCLT/randomized statistics while Ozer et al. use periodicity and MFCC/SVD.
- [Distortion Discriminant Analysis for Audio Fingerprinting](../Burges_2003_DistortionDiscriminantAnalysis/notes.md) - moderate connection: both address robust audio identification under distortions, with learned projections in Burges and hand-designed time-frequency summaries here.
