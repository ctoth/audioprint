---
title: "Perceptual Audio Hashing Functions"
authors: "Hamza Ozer, Bulent Sankur, Nasir Memon, Emin Anarim"
year: 2005
venue: "EURASIP Journal on Applied Signal Processing"
doi_url: "https://doi.org/10.1155/ASP.2005.1780"
pages: "1780-1793"
---

# Perceptual Audio Hashing Functions

Extraction provenance: read page images `pngs/page-000.png` through `pngs/page-013.png`.

## One-Sentence Summary
The paper defines and evaluates three perceptual audio hash functions, two based on frame-level periodicity and one based on MFCC matrices compressed by SVD, for robust content identification, verification, keyed hashing, and broadcast monitoring.

## Problem Addressed
Cryptographic hashes are too fragile for audio content because even a one-bit source change gives a different digest; robust audio hashes should survive nonmalicious processing such as compression, resampling, A/D-D/A conversion, sample jitter, clipping, filtering, and pitch/time changes while still changing for different content. *(p.1780-p.1781)*

## Key Contributions
- Defines robustness and uniqueness/randomness as the two desiderata for perceptual audio hashes: robustness means acceptable manipulations preserve the hash; uniqueness means distinct audio documents should give different, apparently random hash values and low collision probability. *(p.1781)*
- Proposes three hash families: LSPE periodicity, correlation peak estimation (CPE), and SVD-MFCC. *(p.1781-p.1784)*
- Evaluates robustness with 11 attack classes, often at multiple levels, and evaluates identification/verification over speech and music databases. *(p.1785-p.1789)*
- Shows SVD-MFCC is usually strongest under attacks and low-FAR verification, while LSPE/CPE are competitive and sometimes slightly better in specific music-only or high-FAR conditions. *(p.1787-p.1789)*
- Demonstrates keyed LSPE hashes through key-dependent random bases/permutations and shows different-key hashes of the same object are nearly as dissimilar as distinct-object hashes. *(p.1789-p.1790)*
- Demonstrates broadcast monitoring with sliding windows and observes that a 5-second target can be scanned in 1.25-second steps and still located. *(p.1790-p.1791)*

## Study Design

## Methodology
The implementation treats an audio object as a sequence of frame-level features, then compares hash sequences with normalized correlation or L2 distance. The time-domain methods extract a dominant periodicity profile per frame after low-pass plus inverse linear-prediction preprocessing and seven-tap FIR postprocessing. The transform-domain method computes MFCCs per frame, forms an `F x M` matrix, and keeps one to three singular values as compact descriptors. *(p.1781-p.1785)*

## Key Equations / Statistical Models

$$
s(i) = s_0(i) + n(i), \quad i = 1,2,\ldots,N
$$
Where `s(i)` is the input frame, `s_0(i)` is the periodic component, `n(i)` is the nonperiodic component, and `N` is the number of samples in the frame. *(p.1782)*

$$
\hat{s}_0(i) = \sum_{h=0}^{K_0}\frac{s(i+h\hat{P}_0)}{K_0}, \quad 1 \le i \le \hat{P}_0,\quad P_{min}\le \hat{P}_0 \le P_{max}
$$
Where `\hat{P}_0` is the candidate period and `K_0 = [(N-i)/\hat{P}_0] + 1` is the number of periods fitting in the analysis frame. *(p.1782)*

$$
R_1(\hat{P}_0)=\frac{I_0(\hat{P}_0)-I_1(\hat{P}_0)}{\sum_{i=1}^{N}s^2(i)-I_1(\hat{P}_0)}
$$
Where `R_1` is Friedman's normalized periodicity measure; maximizing it gives an unbiased period estimate. *(p.1782)*

$$
I_0(\hat{P}_0)=\sum_{i=1}^{\hat{P}_0}\frac{\left[\sum_{h=0}^{K_0}s(i+h\hat{P}_0)\right]^2}{K_0},\quad
I_1(\hat{P}_0)=\sum_{i=1}^{\hat{P}_0}\sum_{h=0}^{K_0}\frac{s^2(i+h\hat{P}_0)}{K_0}
$$
Where `I_0` is estimated weighted energy of the periodic component and `I_1` is the diagonal-term contribution subtracted before normalization. *(p.1782)*

$$
\hat{P}_0 =
\begin{cases}
\arg\max R(k), & k \ne 0 \text{ if } R(\hat{P}_0)\ge 0.5\\
0, & \text{if } R(\hat{P}_0)<0.5
\end{cases}
$$
Where frames with first autocorrelation peak below `0.5` are declared aperiodic. *(p.1783)*

$$
R(k)=\frac{(1/(N-k))\sum_{i=0}^{N-k}s(i)s(i+k)}{(1/N)\sum_{i=0}^{N}s^2(i)}
$$
Where `R(k)` is the normalized autocorrelation used by CPE. *(p.1783)*

$$
S(k)=\sum_{i=0}^{N-1}s(i)e^{-j2\pi ik/N},\quad 0\le k\le N-1
$$
Where `S(k)` is the DFT of a frame used before mel filtering. *(p.1784)*

$$
\Psi(k)=\ln\left[\sum_{k=0}^{N-1}|S(k)|^2H_m(k)\right],\quad 1\le m\le M
$$
Where `H_m(k)` is the `m`th triangular mel filter and `M` is the number of mel filters. *(p.1784)*

$$
c(n)=\sum_{m=0}^{M-1}\Psi(m)\cos\left(\frac{\pi n(m-0.5)}{M}\right),\quad 1\le n\le M
$$
Where `c(n)` is the DCT-derived MFCC coefficient. *(p.1784)*

$$
A = UDV^T
$$
Where `A` is the `F x M` MFCC matrix, `D` has `min(F,M)` diagonal singular values, and `U,V` are orthogonal matrices. The paper keeps only the first one to three singular values. *(p.1784-p.1785)*

$$
r=\left|\frac{N\sum_f X(f)Y(f)-\sum_fX(f)\sum_fY(f)}{\sqrt{\left[N\sum_fX^2(f)-(\sum_fX(f))^2\right]\left[N\sum_fY^2(f)-(\sum_fY(f))^2\right]}}\right|
$$
Where `X(f)` is the original hash sequence, `Y(f)` is the attacked/test hash sequence, and `r` is normalized correlation similarity in `(0,1)`. *(p.1785)*

$$
d=\frac{1}{N}\sqrt{\sum_f^N(X(f)-Y(f))^2}
$$
Where `d` is the L2 distance alternative used for comparison. *(p.1785)*

## Parameters

| Name | Symbol | Units | Default | Range | Page | Notes |
|------|--------|-------|---------|-------|------|-------|
| Frame length | - | ms | 25 | - | 1781, 1784 | Used for periodicity experiments with 50% overlap. |
| Frame overlap | - | percent | 50 | - | 1781, 1784 | 12.5 ms overlap for 25 ms frames. |
| Working dominant frequency range | - | Hz | 50-400 | 50-400 | 1782, 1784 | Chosen to cover most musical sounds and voice while reducing complexity. |
| LSPE minimum period | `P_min` | samples | 40 | - | 1784 | At 16 kHz, corresponds to 400 Hz. |
| LSPE maximum period | `P_max` | samples | 320 | - | 1784 | At 16 kHz, corresponds to 50 Hz. |
| Low-pass preprocessing cutoff | - | Hz | 900 | - | 1784 | First preprocessing stage before 4-tap LP inverse filtering. |
| Linear prediction inverse filter order | - | taps | 4 | - | 1781, 1784 | Used in periodicity preprocessing. |
| Periodicity confidence threshold | `R_1` / `R` | dimensionless | 0.5 | 0-1 | 1782-1783 | Values below 0.5 are labeled aperiodic. |
| Postprocessing smoother | - | taps | 7 | - | 1782 | FIR smoothing to reduce desynchronization effects. |
| Sampling rate | - | kHz | 16 | - | 1784 | Speech utterances digitized at 16 kHz. |
| Speech database size | - | utterances | 900 | - | 1784 | 3-4 s Turkish sentences by same speaker. |
| Music database size | - | clips | 650 | - | 1784 | 6 s music fragments from popular artists. |
| MFCC coefficients | `M` | features/frame | 13 | 24-40 typical | 1784 | The experiments use 13 MFCC features. |
| SVD singular values retained | - | count | 3 | 1-3 | 1784-1785 | Three used to match 78 samples/s; one often adequate. |
| LSPE hash rate | - | samples/s | 79 | - | 1786 | Periodicity method output rate. |
| CPE hash rate | - | samples/s | 79 | - | 1786 | Correlation method output rate. |
| SVD-MFCC hash rate | - | samples/s | 78 | 26, 52, 78 | 1785-1786 | 1, 2, or 3 singular values. |
| MP3 compression robustness test | - | kbps | 32 | - | 1785-1786 | Tested with CoolEdit compressor. |
| Broadcast monitoring scan step | `Delta T` | s | 1.25 | - | 1790-1791 | Sufficient for 5 s target records. |
| Broadcast target length example | `T` | s | 5 | 1-5 tested | 1790-1791 | Main lobe around `T/4`; at least 75% overlap recommended. |

## Effect Sizes / Key Quantitative Results

| Outcome | Measure | Value | CI | p | Population/Context | Page |
|---------|---------|-------|----|---|--------------------|------|
| MP3 robustness, CPE | min / avg correlation | 0.848 / 0.920 | - | - | 32 kbps MP3, 200 speech + 200 music | 1787 |
| MP3 robustness, LSPE | min / avg correlation | 0.828 / 0.911 | - | - | 32 kbps MP3, 200 speech + 200 music | 1787 |
| MP3 robustness, SVD-MFCC | min / avg correlation | 0.982 / 0.993 | - | - | 32 kbps MP3, 200 speech + 200 music | 1787 |
| Identification, original 1550 mixed | correct detection | LSPE 96%, CPE 95.6%, SVD-MFCC 96.7% | - | - | Original speech+music database | 1789 |
| Identification, attacked 1550 mixed | correct detection | LSPE 89.1%, CPE 88.3%, SVD-MFCC 90.2% | - | - | Average over attacks | 1789 |
| Search token 1 s | correct detection | LSPE 66.5%, CPE 75.1%, SVD-MFCC 76% | - | - | 2302 music documents | 1789 |
| Search token 3 s | correct detection | LSPE 95.5%, CPE 96.5%, SVD-MFCC 99% | - | - | 2302 music documents | 1789 |
| Search token 5 s | correct detection | 100% all methods | - | - | 2302 music documents | 1789 |
| Verification, FAR=FRR, 1550 mixed | correct detection | LSPE 97.1%, CPE 96.9%, SVD-MFCC 97.2% | - | - | Attacked speech+music | 1789 |
| Verification, FAR=1%, 1550 mixed | correct detection | LSPE 97.8%, CPE 97.7%, SVD-MFCC 98.1% | - | - | Attacked speech+music | 1789 |
| Reduced SVD-MFCC hash size | false rejection | under 2% | - | FAR=1% | Hash size reduced from 78 to 6 samples/s | 1789 |
| Speaker variability | recognition rate | drops to 0.77 from 0.98-1.0 | - | threshold 0.5 | Different utterances/speakers | 1791 |

## Methods & Implementation Details
- Periodicity hash pipeline: frame/window audio, preprocess, run LSPE or autocorrelation peak picker, then postprocess to produce estimation-based or correlation-based fingerprints. *(p.1782)*
- LSPE searches `P_min` to `P_max` and chooses the period maximizing `R_1`; frames below threshold are aperiodic and get score zero. *(p.1782-p.1783)*
- CPE uses first autocorrelation peak after LP-residue preprocessing; it is roughly three times cheaper than LSPE. *(p.1783)*
- MFCC pipeline: framing/windowing -> DFT -> log-amplitude spectrum -> mel scaling/smoothing -> DCT -> MFCC matrix. *(p.1783-p.1784)*
- SVD-MFCC uses the original audio, not the low-pass filtered signal used in periodicity methods. *(p.1783)*
- Robustness testing compares original and attacked hash sequences; uniqueness testing compares all inter-record pairs against intra-record attack pairs. *(p.1785-p.1787)*
- Inter-record comparisons: 1550 records yield `L(L-1)/2 = 619,970` distance values. Intra-record tests use 200 music and 200 speech records across 20 attack variants, giving 8000 intradistance values. *(p.1785)*
- Keyed hashing options: project hashes onto key-dependent random bases, random quantization, or random permutations of observation frames; the implemented LSPE variant permutes 25 ms/50% overlap frame windows. *(p.1789-p.1790)*
- Broadcast monitoring hashes a sliding captured window every `Delta T`, producing about `W/Delta T` comparisons for a `W`-second window. *(p.1790)*

## Figures of Interest
- **Fig. 1 (p.1782):** Two periodicity hash pipelines: LSPE path and autocorrelation peak path.
- **Fig. 2 (p.1783):** CPE and LSPE periodicity scores for speech, hard rock, and noise; noise stays below the 0.5 threshold.
- **Fig. 3 (p.1784):** MFCC extraction block diagram.
- **Fig. 4 (p.1786):** Original, telephone-filtered, and downsampled spectrogram examples.
- **Fig. 5-7 (p.1786-p.1787):** Similarity histograms separating distinct objects from distorted versions.
- **Fig. 8-9 (p.1788):** ROC plots showing SVD-MFCC advantage at low FAR and LSPE competitiveness at higher FAR.
- **Fig. 10 (p.1789):** Hash-size ROC curves showing SVD-MFCC can be reduced from 78 to 6 samples/s.
- **Fig. 11 (p.1790):** Keyed LSPE distributions: different keys for same object are nearly independent.
- **Fig. 12 (p.1791):** Broadcast monitoring scan with a single clear 5 s target peak in a 258.4 s stream.
- **Fig. 13 (p.1792):** Speaker variability histograms; interspeaker/intraspeaker variability degrades speech identification.

## Results Summary
All three methods are workable for robust content identification, but SVD-MFCC is the strongest general-purpose choice in this paper: it has the highest MP3 robustness, best or near-best identification on attacked mixed data, and best 1-3 s token recognition. LSPE and CPE are cheaper and competitive, with CPE especially close on music-only verification, but the periodicity methods are more exposed to pitch/speaker variability. The paper also shows practical real-time monitoring feasibility because the hash stream is much smaller than the original signal and can be scanned with a coarse sliding step. *(p.1787-p.1791)*

## Limitations
- The algorithms are not intended for speaker or speech recognition, and performance degrades when intra- and interspeaker variability is involved. *(p.1791)*
- Capacity in very large databases, tens of thousands of audio documents, remains future work. *(p.1792)*
- Hash values still need binarization and efficient quantization for storage and rapid search. *(p.1792)*
- The paper pushes some attacks past perceptual thresholds to stress-test worst cases, so "acceptable" attack severity is application-dependent. *(p.1785)*

## Arguments Against Prior Work
- Cryptographic hashes are inappropriate for robust audio authentication because any tiny source-data change creates a totally different digest. *(p.1780-p.1781)*
- Some earlier perceptual hashes focus on database search or watermarking but use different feature families; this paper argues periodicity and SVD-MFCC are compact, robust alternatives. *(p.1781)*
- MFCC/PCA fingerprinting prior work targets music, speech, and silence discrimination, while this work is tuned for robust content identity under attacks. *(p.1781)*

## Design Rationale
- The 50-400 Hz periodicity range balances broad musical/speech coverage against complexity. *(p.1782)*
- Seven-tap smoothing is included to mitigate desynchronization caused by random start/end positions when short clips are searched inside longer audio. *(p.1782)*
- SVD is used because only a few singular values summarize the MFCC matrix, producing compact hashes with a tunable uniqueness/robustness tradeoff. *(p.1784-p.1785)*
- Keyed hashes are needed so an attacker cannot preserve content while manipulating or colliding with the hash without knowing the secret key. *(p.1790)*
- The paper prefers subfingerprints over storing a full document hash because short excerpts can identify long documents without significant degradation. *(p.1791)*

## Testable Properties
- Noise-only frames should generally fall below the 0.5 periodicity threshold after LSPE/CPE. *(p.1783)*
- LSPE and CPE hashes should produce about 79 samples/s under the paper's 25 ms / 50% overlap framing. *(p.1786)*
- SVD-MFCC with 1, 2, and 3 singular values should produce about 26, 52, and 78 samples/s, respectively. *(p.1785-p.1786)*
- A 3 s music query over the paper's 2302-document setup should reach about 99% correct identification with SVD-MFCC. *(p.1789)*
- At FAR=1%, SVD-MFCC verification on attacked mixed speech+music should reach about 98.1% correct detection. *(p.1789)*
- Reducing SVD-MFCC hash size from 78 to 6 samples/s should keep false rejection under 2% at FAR=1%. *(p.1789)*
- For 5 s broadcast targets, a 1.25 s scan step should still detect the peak when at least about 75% of the target overlaps the search window. *(p.1790-p.1791)*

## Relevance to Project
This is directly relevant to `audioprint` as a classical perceptual-hash baseline with implementation-level extraction parameters, robustness tests, identification/verification metrics, and a path from real-valued hashes to keyed and broadcast-monitoring workflows.

## Open Questions
- [ ] Which binarization or vector-quantization scheme best preserves SVD-MFCC robustness while enabling fast lookup? *(p.1792)*
- [ ] How do the methods scale beyond 1550 or 2302 records into tens of thousands or millions of documents? *(p.1792)*
- [ ] Can speaker-variability sensitivity be reduced without turning the hash into a speaker-recognition feature? *(p.1791)*

## Related Work Worth Reading
- Haitsma, Kalker, and Oostveen (2001) for energy-difference robust audio hashing. *(p.1792)*
- Mihcak and Venkatesan (2001) for randomized robust audio hashing and quantization. *(p.1792)*
- Burges, Platt, and Jana (2003) for distortion discriminant analysis. *(p.1792)*
- Kurth and Scherzer (2003) for robust real-time PCM audio-source identification. *(p.1792)*
- Rabiner and Schafer (1978) for speech-processing foundations used in LPC/MFCC extraction. *(p.1793)*

## Collection Cross-References

### Already in Collection
- [A Perceptual Audio Hashing Algorithm: A Tool for Robust Audio Identification and Information Hiding](../Mihcak_2001_PerceptualAudioHashingAlgorithm/notes.md) - cited for randomized perceptual audio hashing, robust audio identification, and information-hiding use cases.
- [Distortion Discriminant Analysis for Audio Fingerprinting](../Burges_2003_DistortionDiscriminantAnalysis/notes.md) - cited as a compact audio fingerprinting method based on distortion-aware feature reduction.

### New Leads (Not Yet in Collection)
- Haitsma, Kalker, and Oostveen (2001) - "Robust audio hashing for content identification" - direct energy-difference audio hashing precursor.
- Kurth and Scherzer (2003) - "Robust real-time identification of PCM audio sources" - real-time PCM audio-source identification baseline.
- Sukittanon and Atlas (2002) - "Modulation frequency features for audio fingerprinting" - modulation-frequency feature alternative.
- Logan (2000) - "Mel frequency cepstral coefficients for music modeling" - MFCC feature reference.
- Venkatesan et al. (2000) - "Robust image hashing" - image-hashing source for random quantization/keying ideas.

### Supersedes or Recontextualizes
- [Robust Audio Hashing for Audio Identification](../Ozer_2004_RobustAudioHashingAudioIdentification/notes.md) - extended journal version: adds larger speech/music experiments, MP3 compression results, identification/verification ROC analysis, keyed hashing, broadcast monitoring, speaker-variability analysis, and future-work detail.

### Cited By (in Collection)
- (none found)

### Conceptual Links (not citation-based)
- [Robust Audio Hashing for Audio Identification](../Ozer_2004_RobustAudioHashingAudioIdentification/notes.md) - strong connection: this paper expands the same LSPE/CPE/SVD-MFCC method family from a four-page EUSIPCO report into a full journal evaluation.
- [A Highly Robust Audio Fingerprinting System](../Haitsma_2002_RobustAudioFingerprinting/notes.md) - strong connection: both define audio fingerprints as robust perceptual hashes, but Haitsma uses binary bark-band energy-difference subfingerprints while this paper uses real-valued periodicity and SVD-MFCC sequences.
- [A Perceptual Audio Hashing Algorithm: A Tool for Robust Audio Identification and Information Hiding](../Mihcak_2001_PerceptualAudioHashingAlgorithm/notes.md) - strong connection: both treat perceptual hashing as robust identification plus security/watermarking infrastructure, but Mihcak uses keyed randomized MCLT statistics while Ozer et al. use periodicity/SVD-MFCC and keyed frame permutations.
- [Distortion Discriminant Analysis for Audio Fingerprinting](../Burges_2003_DistortionDiscriminantAnalysis/notes.md) - moderate connection: both compress audio features for robust identification; Burges learns distortion-aware projections while Ozer et al. hand-design periodicity and SVD-MFCC summaries.
- [A Review of Audio Fingerprinting](../Cano_2005_ReviewAudioFingerprinting/notes.md) - moderate connection: the review supplies the architectural vocabulary for feature extraction, fingerprint modeling, similarity scoring, and hypothesis testing that this paper instantiates with periodicity and SVD-MFCC hashes.
