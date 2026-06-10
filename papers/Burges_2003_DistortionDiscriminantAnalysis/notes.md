---
title: "Distortion Discriminant Analysis for Audio Fingerprinting"
authors: "Christopher J. C. Burges, John C. Platt, and Soumya Jana"
year: 2003
venue: "IEEE Transactions on Speech and Audio Processing, 11(3):165-174"
doi_url: "https://doi.org/10.1109/TSA.2003.811538"
pages: 10
---

# Distortion Discriminant Analysis for Audio Fingerprinting

## One-Sentence Summary
This paper learns low-dimensional, distortion-robust audio fingerprints with layered oriented PCA/DDA projections, then evaluates them on stream audio fingerprinting at 500-clip and 239,369-clip scales. *(p.165)*

## Problem Addressed
Audio fingerprint extraction must reduce dimensionality, be robust to likely broadcast distortions, keep clips discriminable, and run efficiently on ordinary hardware; hand-crafted features such as mel cepstra, zero crossing rate, energy, spectral components, and derivatives may be nonoptimal or fragile. *(p.165)*

## Key Contributions
- Defines Distortion Discriminant Analysis (DDA) as a modified oriented PCA projection that maximizes signal variance while minimizing projected distortion energy via a generalized Rayleigh quotient. *(p.166)*
- Builds a multi-layer DDA (MDDA) feature extractor equivalent to a linear convolutional neural network, with later layers seeing wider temporal windows and enabling alignment-noise training. *(p.167)*
- Demonstrates single-layer robustness against trained and untrained distortions, with OPCA/DDA outperforming PCA and Bark-band averaging in mean weighted Euclidean distance. *(p.168)*
- Demonstrates large-scale stream audio fingerprinting over more than 10 days of audio against 239,369 fingerprints, reporting 12 false positives and 7 false negatives in the final test. *(p.171-p.172)*

## Study Design
- **Type:** Algorithm design plus empirical retrieval experiments. *(p.165-p.172)*
- **Training population:** For single-layer tests, 200 segments of 20 s from random clips, totaling 66.7 min; for full system, 20 s segments from the middle of 50 clips, totaling 16.7 min. *(p.168-p.169)*
- **Interventions:** Learned DDA/OPCA projections under explicit distortion sets and optional alignment-shift distortions. *(p.166-p.170)*
- **Comparators:** PCA, OPCA/DDA, Bark-band averaging for single-layer feature robustness; no-shift vs shift-trained DDA for alignment robustness. *(p.168-p.170)*
- **Primary endpoints:** Weighted Euclidean target/target and target/nontarget separation, false positives, false negatives, and runtime/compute. *(p.168-p.172)*

## Methodology
The method assumes clean training signals and one or more distorted versions. It forms noise vectors from distorted-minus-clean examples, estimates signal covariance and noise correlation matrices, and chooses projection directions by solving a generalized eigenproblem. The layered system first projects local spectral frames, concatenates a time sequence of first-layer outputs, and projects again to form a final compact trace. Stored traces are called fingerprints. In stream use, traces from incoming audio are compared against a database, with optional confirmation fingerprints after a tentative match. *(p.165-p.169)*

## Key Equations / Statistical Models

$$
q_0 = \frac{n' C_1 n}{n' C_2 n}
$$
Where `n` is a projection direction, `C_1` is signal covariance, and `C_2` is noise correlation/covariance in the original OPCA review. This preliminary ratio motivates the scale-insensitive DDA objective. *(p.166)*

$$
C = \frac{1}{m}\sum_i (x_i - E[x])(x_i - E[x])'
$$
Where `C` is empirical signal covariance, `x_i` is the clean signal vector, and `m` is the number of clean examples. *(p.166)*

$$
R = \frac{1}{mN}\sum_{i,k} z_i^k (z_i^k)'
$$
Where `R` is the empirical noise correlation matrix, `z_i^k = \tilde{x}_i^k - x_i` is a distortion/noise vector, and `N` is the number of distortions per clean example. *(p.166)*

$$
q = \frac{n' C n}{n' R n}
$$
Where the numerator is projected clean-signal variance and the denominator is projected mean squared distortion energy. *(p.166)*

$$
C n = q R n
$$
Where DDA projection directions are generalized eigenvectors; the highest generalized eigenvectors maximize the DDA quotient. *(p.166)*

$$
\tilde{R} = \Lambda^{-1/2} E' R E \Lambda^{-1/2} = I
$$
Where `E` contains normalized eigenvectors of `R`, `Lambda` contains eigenvalues, and whitening the noise converts the quotient into signal-variance maximization. *(p.172)*

$$
\tilde{q} = n' \tilde{C} n
$$
Where `\tilde{C} = \Lambda^{-1/2} E' C E \Lambda^{-1/2}` and `||n|| = 1`; in whitened coordinates DDA maximizes clean-signal variance. *(p.172)*

$$
i = \arg\min_j || n \cdot \tilde{s} - n \cdot s_j ||^2
$$
Where a noisy test vector is identified with the indexed signal point with minimum projected squared distance. *(p.172)*

$$
\theta > || n \cdot \tilde{s} - n \cdot s_i ||^2
$$
Where a match is accepted only if the projected distance to the chosen signal is below threshold `theta`. *(p.172)*

$$
F_{n,y_t}(x) = P_{n,y_t}(\rho \le x) = 1 - (1 - q_n(y_t,x))^k
$$
Where `rho` is the minimum distance from the target projection to `k` other database projections and `q_n(y_t,x)` is probability mass in the interval around `y_t`. *(p.173)*

$$
q_n(y,x) = F_n(y+x) - F_n(y-x) \approx 2x \frac{\partial F(y)}{\partial y}
$$
Where local probability mass around a projected point is approximated for small `x`. *(p.173)*

$$
P_n \approx 2kx \int_{-\infty}^{\infty} p_n(y)^2 dy
$$
Where expected false-positive probability is approximated from the squared density of signal projections. *(p.173)*

$$
S = 2kx \log \int_{-\infty}^{\infty} p_n(y)^2 dy
$$
Where `S` is proportional to second-order Renyi entropy; increasing projection variance decreases false-positive probability under the stated assumptions. *(p.173)*

## Parameters

| Name | Symbol | Units | Default | Range | Page | Notes |
|------|--------|-------|---------|-------|------|-------|
| Input dimensionality reduction factor | - | ratio | 8000 | - | 165 | Claimed reduction for the learned feature system. |
| Audio test clips in small stream task | - | clips | 500 | - | 165, 170 | Used for 36 h stream test and 500-fingerprint database. |
| Large database fingerprints | - | fingerprints | 240000 approx; 239369 exact | - | 165, 171 | Final large-scale database size. |
| False positive rate in abstract | - | per clip per fingerprint | 1.5e-8 | - | 165 | Abstract figure; final body reports 1.5e-8 after 12 false positives. |
| False negative rate in abstract | - | per clip | 0.2% | - | 165 | Final body reports 7/3444. |
| Clean audio sample rate | - | Hz | 11025 | - | 167 | Stereo converted to mono and downsampled. |
| Input segment for 64-dimensional fingerprint | - | s | 6 | - | 167 | Motivating dimensionality example. |
| Raw 6 s input dimension | d | samples | 66150 | - | 167 | 6 s at 11.025 kHz before feature reduction. |
| First-layer frame length | - | ms | 372 | - | 167 | Fixed-length frames overlap by half. |
| First-layer frame step | - | ms | 186 | - | 167 | Half-overlap frame step and trace generation cadence. |
| First-layer spectral coefficients | - | coefficients | 2048 | - | 167 | MCLT log-spectrum coefficients per frame. |
| First-layer output dimensions | - | dimensions | 64 | - | 167 | Top 64 projections retained. |
| Frames concatenated for second layer | - | frames | 32 | - | 167 | 32 first-layer vectors concatenate to 2048-dimensional second-layer input. |
| Second-layer window | - | s | 6.1 | - | 167 | Effective temporal support from 32 frames. |
| DCT equalization ramp zero point | - | component | 1st | 1st | 168 | First DCT component receives weight 0. |
| DCT equalization full weight point | - | component | 6th | 6th and higher | 168 | Sixth and higher DCT components receive weight 1. |
| Spectrum lowering after smoothing | - | dB | 6 | - | 168 | Smoothed approximation lowered before clipping. |
| Equalization clip floor | - | dB | -70 | - | 168 | Smooth approximation clipped at -70 dB. |
| Single-layer training clips | - | clips | 200 | - | 168 | 20 s segments from random clips. |
| Single-layer training audio | - | min | 66.7 | - | 168 | Total clean training duration. |
| Single-layer distortions | - | distortions | 9 | - | 168 | Used for training and train-distortion tests. |
| Untrained test distortions | - | distortions | 20 | - | 168-169 | Include MP3 rates, time compression, telephone bandpass, pitch shifts, and more. |
| Regularization on R | v | - | 0.001 lambda_max | - | 169 | Added to diagonal of R before generalized eigenvectors. |
| Fingerprint-to-other-clips normalization set | - | clips | 100 | - | 169 | Per-fingerprint scaling of Euclidean distance. |
| Alignment training shift | - | ms | 125 | - | 170 | Quarter-frame shift used as alignment distortion in training. |
| Output sampling interval comparison | - | ms | 186 and 372 | 186-372 | 170 | Halving lookup cadence has little adverse effect in test. |
| Large test clips | - | songs | 3444 | - | 171 | More than 10 days of audio, 9 h music. |
| Final false positives | - | cases | 12 | - | 172 | Counted even if same clip also generated a higher correct score. |
| Final false negatives | - | cases | 7 | - | 172 | 7 of 3444 clips. |
| Runtime CPU use | - | percent CPU | 5 | - | 172 | On 1.2 GHz Pentium 3 laptop, real-time against 240k fingerprints. |

## Effect Sizes / Key Quantitative Results

| Outcome | Measure | Value | CI | p | Population/Context | Page |
|---------|---------|-------|----|---|--------------------|------|
| OPCA vs PCA/Bark on trained distortions | Mean weighted Euclidean distance | OPCA 0.095 vs PCA 0.229 vs Bark 0.234 | - | - | Single-layer test using trained distortions | 168 |
| OPCA vs PCA/Bark on untrained distortions | Mean weighted Euclidean distance | OPCA 0.171 vs PCA 0.233 vs Bark 0.239 | - | - | Single-layer test using 20 distortions not used for training | 168 |
| 500-clip threshold gap | Max positive vs min negative score | 0.22 vs 0.36 | - | - | Alignment-only 500-clip experiment | 170 |
| 500-clip threshold 0.4 | False positive rate | 8e-6 per clip per fingerprint | - | - | Training and test distortions | 171 |
| 500-clip threshold 0.4 | False negative rate | 0.2% train distortions; 0.8% test distortions | - | - | Training/test distortion experiments | 171 |
| Large test false positives | False positive rate | 1.5e-8 per test clip per database fingerprint | - | - | 3444-song test against 239369-fingerprint database | 172 |
| Large test false negatives | False negative rate | 0.2% per clip | - | - | 7 false negatives among 3444 clips | 172 |

## Methods & Implementation Details
- Feature extraction can be implemented as a linear convolutional network whose weights are OPCA/DDA projections; no back-propagation is used in this paper. *(p.166-p.167, p.172)*
- DDA does not require additive or known-form noise. The required training input is distorted versions of training signals; this can include nonlinear distortions. *(p.166)*
- For high-dimensional audio, solve DDA in layers instead of directly solving a 66150-to-64 projection. First layer operates on local log spectra; second layer aggregates 32 first-layer frames over roughly 6.1 s. *(p.167)*
- Preprocessing converts stereo to mono, downsamples to 11.025 kHz, splits into half-overlapped 372 ms frames, applies MCLT, and takes log modulus of each coefficient. *(p.167)*
- De-equalization high-passes the log spectrum by DCT weighting: component 1 weight 0, component 6 and above weight 1, inverse DCT, subtract smoothed spectrum, floor negative differences to zero. *(p.168)*
- Perceptual masking preprocessing exponentiates the log spectrum, estimates a frequency-dependent perceptual threshold, and keeps only positive dB difference above threshold. *(p.168)*
- First-layer robustness experiment compares PCA, OPCA, and averaging over 10 Bark bands selected from 510 Hz to 2.7 kHz because previous experiments found those bands most robust to MP3 recoding and resampling. *(p.168)*
- Stored fingerprints are computed from approximately 6 s of audio about 30 s from the beginning of each clip, with a random deletion of up to 1 s to emulate alignment distortion; confirmation fingerprints use the next 6 s. *(p.168)*
- In full-system training, each projection is scaled and offset so training data has zero mean and noise vectors have unit variance along the projection; this makes features equally sensitive to noise. *(p.169)*
- Lookup normalizes Euclidean distance per fingerprint by the mean distance from that fingerprint to 100 non-source clips, enabling a single acceptance threshold. *(p.169)*
- Alignment robustness is trained by adding a last-layer distortion computed by shifting the audio input window forward and backward by a quarter frame, half a step size. *(p.170)*
- Confirmation fingerprints reduce false positives because a clip that falsely matches in one 6 s region is unlikely to also match in a later independent 6 s region. *(p.171-p.172)*

## Figures of Interest
- **Fig. 1 (p.165):** Stream audio fingerprinting architecture: incoming traces are tested against a fingerprint database; a tentative match can be confirmed using a second fingerprint.
- **Fig. 2 (p.167):** Two-layer DDA architecture: 2048-dimensional frames project to 64 dimensions; 32 frames concatenate to another 2048-dimensional vector; second layer projects to 64 dimensions.
- **Fig. 3 (p.167):** Generalized eigenvalue curves show first-layer useful information concentrated in roughly the first 100 projections and second-layer spectrum dropping less rapidly.
- **Fig. 4 (p.169):** PCA, OPCA, and Bark distances for nine trained distortions; OPCA has lower distances in most conditions.
- **Fig. 5 (p.169):** PCA, OPCA, and Bark distances for 20 untrained distortions; OPCA generalizes better overall.
- **Fig. 6 (p.170):** Shift-trained system lowers target/target over target/nontarget ratio under alignment shifts compared with no-shift training.
- **Fig. 7 (p.170):** Target/target distances for 186 ms and 372 ms output steps remain well below target/nontarget distances in the 500-clip alignment-only experiment.
- **Fig. 8 (p.171):** Weighted Euclidean distance histograms preserve separation between target/target and target/nontarget under alignment, training distortions, and untrained test distortions.
- **Fig. 9 (p.171):** Threshold sweep for 500-clip tests shows false positive/false negative tradeoff for train and test distortions.

## Results Summary
DDA/OPCA outperforms PCA and Bark averaging in single-layer robustness tests. For trained distortions, mean weighted Euclidean distances are 0.229 for PCA, 0.095 for OPCA, and 0.234 for Bark; for untrained distortions, means are 0.233, 0.171, and 0.239, respectively. *(p.168)* The full two-layer system handles alignment shifts when trained with explicit shift distortions and can use 372 ms output steps with little loss compared with 186 ms steps. *(p.170)* In the 500-clip test, threshold 0.4 gives false positive rates of 8e-6 per clip per fingerprint and false negative rates of 0.2% for trained distortions and 0.8% for untrained distortions. *(p.171)* In the large test, 3444 songs over more than 10 days are matched against 239369 fingerprints; 12 false positives and 7 false negatives yield 1.5e-8 false positives per clip per database fingerprint and 0.2% false negatives per clip. *(p.171-p.172)*

## Limitations
- The method requires distorted training examples, even though it does not require an analytic distortion model. *(p.166)*
- The paper uses one or two fingerprints per clip and notes that more fingerprints could further reduce error rates. *(p.166, p.171)*
- False positives can arise from low-musical-variance clip regions, remixed/same-artist versions, same-song different-language cases, or database labeling errors. *(p.172)*
- The paper does not present the fast approximate indexing scheme in detail; it says that indexing will be described elsewhere. *(p.172)*
- Nonlinear DDA layers are left as future work. *(p.172)*

## Arguments Against Prior Work
- Hand-crafted features may be nonoptimal or less robust than learned features, even though prior knowledge built into features can help machine learning systems. *(p.165)*
- PCA maximizes clean-signal variance under orthogonality constraints but ignores noise statistics; DDA/OPCA allows non-orthogonal directions and accounts for distortion energy. *(p.166)*
- A reconstruction-error-derived eigenvector of `C2 - C1` changes if signal and noise are globally scaled differently, which is undesirable; the generalized Rayleigh quotient avoids this. *(p.166)*

## Design Rationale
- Use a generalized Rayleigh quotient because it is invariant to global rescaling of signal or noise and directly trades clean variance against distortion energy. *(p.166)*
- Use the noise correlation matrix rather than noise covariance so nonzero-mean distortions are penalized rather than silently centered away. *(p.166)*
- Layer DDA because direct generalized eigenanalysis over 6 s waveform-sized vectors is infeasible, while layered projections keep training and inference tractable. *(p.167)*
- Train alignment robustness in later layers because later layers have wider temporal windows and are therefore the appropriate place to model temporal phase mismatch. *(p.167, p.170)*
- Normalize distances per fingerprint so a single threshold can be applied despite fingerprint-specific distance scales. *(p.169)*

## Testable Properties
- DDA projection directions must solve `C n = q R n` after estimating clean covariance and distortion correlation matrices. *(p.166)*
- Adding `0.001 * lambda_max` to the diagonal of `R` regularizes the generalized eigenproblem. *(p.169)*
- A 64-dimensional first-layer output followed by concatenation of 32 frames should produce a 2048-dimensional second-layer input. *(p.167)*
- Training with quarter-frame alignment shifts should reduce false negatives under temporal misalignment compared with no-shift training. *(p.170)*
- With the paper's 500-clip setup, there should be a threshold interval between approximately 0.22 and 0.36 with zero false positives and zero false negatives under alignment-only distortion. *(p.170)*
- Confirmation fingerprints should reduce false positives when false matches are uncorrelated across clip regions. *(p.171-p.172)*

## Relevance to Project
This is a learned-feature baseline for audioprint: it supplies a concrete way to train compact robust traces from paired clean/distorted audio, including a whitening/eigenproblem formulation, frame/window defaults, spectral preprocessing, alignment robustness, and thresholding logic. It complements hash-landmark approaches by treating fingerprint generation itself as a learned projection problem.

## Open Questions
- [ ] Can the current project reproduce DDA without the original CoolEdit distortion suite and MCLT/perceptual-threshold code?
- [ ] Does the learned projection approach remain competitive against modern neural embeddings or landmark hashes when scaled with a current ANN index?
- [ ] Can the per-fingerprint distance normalization be replaced with a calibrated probabilistic score that supports heterogeneous catalogs?
- [ ] What exact approximate indexing scheme did the authors use for the 239369-fingerprint database?

## Related Work Worth Reading
- Diamantaras and Kung, *Principal Component Neural Networks* - OPCA background. *(p.173)*
- Burges, Platt, and Jana, "Extracting noise robust features from audio data" - earlier DDA work extended by this paper. *(p.173)*
- Haitsma and Kalker, "A highly robust audio fingerprinting system" - robust audio hashing baseline. *(p.173)*
- Sukittanon and Atlas, "Modulation frequency features for audio fingerprinting" - modulation-frequency fingerprint comparison. *(p.173)*

## Extraction Provenance
Read from page images `pngs/page-000.png` through `pngs/page-009.png` converted from `paper.pdf`; no PDF text extraction was used as the basis for these notes.

## Collection Cross-References

### Already in Collection
- [A Highly Robust Audio Fingerprinting System](../Haitsma_2002_RobustAudioFingerprinting/notes.md) - cited as robust audio hashing work and a key comparison point for compact audio fingerprints.

### New Leads (Not Yet in Collection)
- Burges, Platt, and Jana (2002) - "Extracting noise robust features from audio data" - earlier ICASSP DDA formulation extended here.
- Sukittanon and Atlas (2002) - "Modulation frequency features for audio fingerprinting" - modulation-frequency feature baseline.
- Herre, Allamanche, and Hellmuth (2001) - "Robust matching of audio signals using spectral flatness features" - robust spectral-feature baseline.

### Cited By (in Collection)
- [Waveprint: Efficient wavelet-based audio fingerprinting](../Baluja_2008_WaveprintEfficientWavelet-basedAudio/notes.md) - cites this paper as a learned, distortion-aware feature extraction alternative.
- [A Review of Audio Fingerprinting](../Cano_2005_ReviewAudioFingerprinting/notes.md) - cites this paper for OPCA/DDA feature learning under distortions.
- [Robust Audio Hashing for Audio Identification](../Ozer_2004_RobustAudioHashingAudioIdentification/notes.md) - cites this paper as a distortion-aware audio fingerprinting baseline.
- [Perceptual Audio Hashing Functions](../Ozer_2005_PerceptualAudioHashingFunctions/notes.md) - cites this paper as a compact audio fingerprinting method based on distortion-aware feature reduction.

### Conceptual Links (not citation-based)
- [Audio Fingerprinting: Nearest Neighbor Search in High Dimensional Binary Spaces](../Miller_2005_AudioFingerprintingNearestNeighbor/notes.md) - DDA learns compact robust 64-dimensional traces; Miller et al. address the complementary database search problem once fingerprints are represented as high-dimensional binary vectors.
- [Waveprint: Efficient wavelet-based audio fingerprinting](../Baluja_2008_WaveprintEfficientWavelet-basedAudio/notes.md) - both target robust large-scale audio identification, but Waveprint uses sparse wavelet features plus MinHash/LSH instead of learned OPCA projections.
- [An Industrial-Strength Audio Search Algorithm](../Wang_2003_IndustrialStrengthAudioSearch/notes.md) - both use short audio traces and confirmation-style database matching; Wang uses landmark hashes while this paper uses learned low-dimensional traces.
