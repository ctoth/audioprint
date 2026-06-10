---
title: "Audio fingerprinting based on normalized spectral subband centroids"
authors: "Jin S. Seo, Minho Jin, Sunil Lee, Dalwon Jang, Seungjae Lee, Chang D. Yoo"
year: 2005
venue: "ICASSP 2005"
doi_url: "https://doi.org/10.1109/ICASSP.2005.1415684"
pages: "III-213-III-216"
---

# Audio fingerprinting based on normalized spectral subband centroids

## One-Sentence Summary
This paper defines an audio fingerprint from normalized spectral subband centroids (SSC), models the fingerprint distance statistically to set a false-alarm threshold, and reports robustness against compression, equalization, random starts, time-scale changes, and speed changes. *(p.III-213--III-216)*

## Problem Addressed
Audio fingerprints must be compact perceptual summaries that remain stable under content-preserving distortions but differ for perceptually different audio. The authors emphasize robustness, pairwise independence/collision freedom, and efficient large-database search as the core requirements. *(p.III-213)*

## Key Contributions
- Uses the frequency centroids of 16 critical bands as an audio fingerprint, with per-band normalization designed to resist spectral equalization. *(p.III-213--III-214)*
- Treats normalized SSC samples over a 9.845 s audio block as a stationary stochastic process and uses first-order autocorrelation fits to derive a matching-threshold model. *(p.III-214--III-215)*
- Selects threshold `T = 0.8` for the squared Euclidean distance and derives a very low modeled false alarm probability of approximately `2.414e-16`. *(p.III-215)*
- Evaluates a database of 8,000 songs across classic, jazz, pop, rock, and hip-hop genres, searching/matching every 9.845 s using k-d tree candidate lookup. *(p.III-215)*
- Reports normalized SSC outperforming tonality and MFCC in robustness probability for MP3 compression, 3 dB equalization, and random-start tests. *(p.III-216)*

## Study Design
This is a signal-processing algorithm paper with empirical robustness tests, not a clinical or behavioral study.

## Methodology
The pipeline converts input audio to mono, downsamples to `11025 Hz`, windows the signal with a Hamming window of typically `371.5 ms` at `50%` overlap, computes an FFT, squares magnitudes, divides the spectrum into 16 critical bands from `300 Hz` to `5300 Hz`, computes normalized spectral subband centroids, and groups `M = 53` frames into a 9.845 s fingerprint block containing `N = 16 x 53 = 848` normalized SSC values. Matching uses the squared Euclidean distance between two fingerprint blocks. *(p.III-213--III-215)*

## Key Equations / Statistical Models

$$
M_i^r[m] = \sum_{k=CB_i+1}^{CB_{i+1}} k^r P[k,m]
$$
Where `k` is a frequency bin, `m` is a frame index, `CB_i` and `CB_{i+1}` are boundaries of the i-th critical band, `P[k,m]` is the spectrum-derived power at bin `k` and frame `m`, and `r` is the moment order. *(p.III-214)*

$$
C_i[m] = \frac{M_i^1[m]}{M_i^0[m]}
$$
Where `C_i[m]` is the first-order normalized moment / spectral centroid of the i-th critical band at frame `m`. *(p.III-214)*

$$
NC_i[m] = \frac{C_i[m] - (CB_i + CB_{i+1})/2}{CB_{i+1} - CB_i}
$$
Where `NC_i[m]` normalizes the SSC to the approximate interval `[-0.5, 0.5]` independently of critical-band position. *(p.III-214)*

$$
p[n] = \frac{x[n] - m_x}{\sigma_x}
$$
Where `x[n]` is a normalized SSC value from a 9.845 s block, `m_x` is its block mean, `sigma_x` is its standard deviation, and `p[n]` is the normalized random-process sample. *(p.III-214)*

$$
R[k] = E[p[n]p[n+k]] = a^{|k|}
$$
Where `R[k]` is the autocorrelation at lag `k`; experiments give typical `a = 0.59`. *(p.III-214)*

$$
Q[k] = E[p^2[n]p^2[n+k]] = 1 + (\mu_4 - 1)b^{|k|}
$$
Where `Q[k]` is the second-order correlation term, `mu_4 = E[p^4[n]]`, and experiments give typical `b = 0.44` and `mu_4 = 3.0`. *(p.III-214)*

$$
D = \frac{1}{N}\sum_{n=1}^{N}(p[n] - q[n])^2
$$
Where `D` is the squared Euclidean distance between two fingerprint blocks `p` and `q`; `N = 848` in the reported implementation. *(p.III-215)*

$$
E[D] = \frac{1}{N}E\left[\sum_{n=1}^{N}(p[n]-q[n])^2\right] = 2\mu_2 + 0 = 2
$$
Where unrelated normalized fingerprints have expected squared Euclidean distance 2 because `mu_2 = 1` after normalization. *(p.III-215)*

$$
\sigma_D^2 = E[D^2] - (E[D])^2
$$
Where `sigma_D^2` is the distance variance. *(p.III-215)*

$$
E[D^2] = 2 + \frac{2\mu_4+4}{N} + \frac{4}{N^2}\sum_{k=1}^{N-1}(N-k)[1+(\mu_4-1)b^k+2a^{2k}]
$$
Where `N = 848`, and the typical fitted values produce `sigma_D = 0.1479`. *(p.III-215)*

$$
P_{FA} = \int_{-\infty}^{T}\frac{1}{\sqrt{2\pi}\sigma_D}\exp\left[-\frac{(x-2)^2}{2\sigma_D^2}\right]dx = \frac{1}{2}\mathrm{erfc}\left(\frac{2-T}{\sqrt{2}\sigma_D}\right)
$$
Where `P_FA` is the false alarm probability for threshold `T`; the paper uses `T = 0.8` and reports approximately `2.414 x 10^-16`. *(p.III-215)*

## Parameters

| Name | Symbol | Units | Default | Range | Page | Notes |
|------|--------|-------|---------|-------|------|-------|
| Sample rate after downsampling | - | Hz | 11025 | - | III-213 | Input is converted to mono and downsampled before feature extraction. |
| Analysis window length | - | ms | 371.5 | - | III-213 | Hamming window. |
| Window overlap | - | percent | 50 | - | III-213 | Consecutive analysis frames overlap by half a window. |
| Number of critical bands | - | bands | 16 | - | III-213 | Bands span 300 Hz to 5300 Hz. |
| Lowest critical-band frequency | - | Hz | 300 | - | III-213 | Lower bound of spectral bands used for SSC. |
| Highest critical-band frequency | - | Hz | 5300 | - | III-213 | Upper bound of spectral bands used for SSC. |
| Frames per fingerprint block | M | frames | 53 | - | III-213 | Gives 848 centroids with 16 bands. |
| Centroids per block | N | samples | 848 | - | III-214 | `N = 16 x 53` for 9.845 s. |
| Audio block duration | - | seconds | 9.845 | - | III-213--III-214 | Matching block length. |
| Normalized SSC range | NC_i[m] | dimensionless | - | -0.5 to 0.5 | III-214 | After critical-band normalization. |
| Autocorrelation fit coefficient | a | dimensionless | 0.59 | typical | III-214 | Fitted in first-order model. |
| Second-order fit coefficient | b | dimensionless | 0.44 | typical | III-214 | Fitted for `Q[k]`. |
| Fourth moment | mu_4 | dimensionless | 3.0 | typical | III-214 | Fitted from normalized SSC process. |
| Expected unrelated distance | E[D] | dimensionless | 2.0 | - | III-215 | Derived for different audio blocks. |
| Distance standard deviation | sigma_D | dimensionless | 0.1479 | - | III-215 | Derived from stochastic model. |
| Matching threshold | T | dimensionless | 0.8 | - | III-215 | Used for robustness tests and false-alarm calculation. |
| Database size | - | songs | 8000 | - | III-215 | Genres include classic, jazz, pop, rock, hip-hop. |
| Pairwise independence sample | - | pairs | 100000 | - | III-215 | Randomly selected audio-block pairs. |
| Pairwise distance mean | - | dimensionless | 1.9781 | measured | III-215 | Close to model expectation 2.0. |
| Pairwise distance standard deviation | - | dimensionless | 0.1569 | measured | III-215 | Close to model estimate 0.1479. |
| Robustness-test selected blocks | - | blocks | 5000 | - | III-215 | Randomly selected from 8000-song DB. |
| MP3 compression bitrate | - | kbps | 32 | - | III-216 | Robustness degradation test. |
| Equalization change | - | dB | 3 | - | III-216 | Robustness degradation test. |
| Random-start worst-case shift | - | ms | 92.9 | - | III-216 | Random-start degradation test. |
| Time-scale expansion | - | percent | +4 | - | III-216 | Robustness degradation test. |
| Time-scale contraction | - | percent | -4 | - | III-216 | Robustness degradation test. |
| Linear speed increase | - | percent | +1 | - | III-216 | Robustness degradation test. |
| Linear speed decrease | - | percent | -1 | - | III-216 | Robustness degradation test. |

## Effect Sizes / Key Quantitative Results

| Outcome | Measure | Value | CI | p | Population/Context | Page |
|---------|---------|-------|----|---|--------------------|------|
| False alarm probability | P_FA | 2.414e-16 | - | - | Threshold `T = 0.8`, `sigma_D = 0.1479` | III-215 |
| Different-block measured distance | Mean D | 1.9781 | - | - | 100,000 randomly selected pairs | III-215 |
| Different-block measured distance dispersion | Std(D) | 0.1569 | - | - | 100,000 randomly selected pairs | III-215 |
| MP3 compression robustness | Mean D / Std / P_FR | 0.2297 / 0.0654 / 0.0 | - | - | 32 kbps MP3, threshold 0.8 | III-216 |
| Equalization robustness | Mean D / Std / P_FR | 0.0243 / 0.0091 / 0.0 | - | - | 3 dB equalization, threshold 0.8 | III-216 |
| Random-start robustness | Mean D / Std / P_FR | 0.2567 / 0.0704 / 0.0 | - | - | Worst-case 92.9 ms shift, threshold 0.8 | III-216 |
| Time-scale expansion robustness | Mean D / Std / P_FR | 0.3165 / 0.0903 / 0.0 | - | - | +4% time scale, threshold 0.8 | III-216 |
| Time-scale contraction robustness | Mean D / Std / P_FR | 0.3236 / 0.0916 / 0.0 | - | - | -4% time scale, threshold 0.8 | III-216 |
| Linear speed increase robustness | Mean D / Std / P_FR | 0.2715 / 0.0922 / 0.0 | - | - | +1% speed, threshold 0.8 | III-216 |
| Linear speed decrease robustness | Mean D / Std / P_FR | 0.2873 / 0.0961 / 0.0 | - | - | -1% speed, threshold 0.8 | III-216 |

## Methods & Implementation Details
- Convert input to mono, downsample to `11025 Hz`, frame with Hamming windows, use 50% overlap, FFT, and square magnitude before critical-band centroid extraction. *(p.III-213--III-214)*
- Divide spectrum into 16 critical bands from `300 Hz` to `5300 Hz`, then compute frequency centroid per band and frame. *(p.III-213--III-214)*
- Use Equation (3) to normalize each critical-band centroid by subtracting the band midpoint and dividing by band width, making normalized SSC less sensitive to equalization. *(p.III-214)*
- For matching, model one 9.845 s block as `N = 848` normalized SSC values, then normalize each block by its own mean and standard deviation before distance comparison. *(p.III-214)*
- Declare two audio blocks similar when squared Euclidean distance is below threshold `T`; the authors focus on false alarm probability because false rejection is hard to analyze without knowing arbitrary processing attacks. *(p.III-214--III-215)*
- Use k-d tree search to return nearest-neighborhood positions for an input query; fingerprint matching is performed only on candidate positions. *(p.III-215)*
- For feature comparison against normalized SSC, tonality, and MFCC, compute 16-dimensional features for each frame, search the database exhaustively, and use the minimum Euclidean distance position as the identification. *(p.III-215--III-216)*

## Figures of Interest
- **Fig. 1 (p.III-214):** Pipeline: audio -> framing -> FFT -> magnitude-squared spectrum -> frequency centroid of subband -> fingerprint.
- **Fig. 2 (p.III-214):** Empirical autocorrelation `R[k]` and second-order `Q[k]` versus lag `k`; fitted curves support the first-order stochastic model.
- **Fig. 3 (p.III-215):** Histogram of squared Euclidean distances between different audio blocks; measured distances are centered near the modeled mean 2.
- **Fig. 4 (p.III-216):** Robustness probability for normalized SSC, MFCC, and tonality under MP3 compression, equalization, and random-start tests; normalized SSC is strongest overall in the displayed bars.

## Results Summary
The normalized SSC fingerprint has measured different-audio distance mean 1.9781 and standard deviation 0.1569, supporting the pairwise-independence model. With threshold `T = 0.8`, all tested processing steps in Table 1 have zero reported false rejection over the selected 5000-block robustness sample. Comparative tests show normalized SSC more robust than tonality and MFCC in the tested audio-fingerprinting setting. *(p.III-215--III-216)*

## Limitations
- Database search acceleration is not the paper's main contribution; k-d tree lookup is used rather than a new indexing scheme. *(p.III-215)*
- The false rejection probability is not theoretically derived because the authors note there are many possible audio processing steps with unknown exact characteristics. *(p.III-214--III-215)*
- The robustness comparison figure visibly covers MP3, equalization, and random-start cases; Table 1 covers more processing steps but only for normalized SSC. *(p.III-216)*
- The paper uses fixed hand-designed features and a 9.845 s matching block, so it does not address very short query matching or learned embeddings. *(p.III-213--III-216)*

## Arguments Against Prior Work
- Cryptographic hashes are bit-sensitive and therefore inappropriate for multimedia fingerprinting because slight content-preserving alterations should not change the fingerprint completely. *(p.III-213)*
- Existing cepstral features such as MFCC and tonality are treated as widely used baselines but are experimentally less robust than normalized SSC in the authors' audio-recognition tests. *(p.III-213, p.III-216)*

## Design Rationale
- Frequency centroids are chosen because they relate to perceived brightness and had already been useful in audio/speech analysis. *(p.III-214)*
- Critical-band centroid normalization is designed so that equalization-like changes in spectral level do not dominate the feature. *(p.III-214)*
- Matching uses squared Euclidean distance because the authors can model distance statistics under a stationary normalized-SSC process and derive a false-alarm threshold. *(p.III-214--III-215)*

## Testable Properties
- A faithful implementation should generate 16 normalized SSC values per frame over critical bands from 300 Hz to 5300 Hz. *(p.III-213--III-214)*
- A 53-frame block should produce `N = 848` centroid samples and represent about 9.845 s of audio under the stated windowing setup. *(p.III-213--III-214)*
- After per-block mean/variance normalization, unrelated fingerprints should have squared Euclidean distance centered near 2.0. *(p.III-215)*
- With `T = 0.8`, the modeled false alarm probability should be approximately `2.414e-16` under the paper's fitted process assumptions. *(p.III-215)*
- For the listed distortions in Table 1, measured same-audio distances should remain below `T = 0.8` in the paper's experimental setup. *(p.III-215--III-216)*

## Relevance to Project
This is directly relevant to audioprint as a compact classical baseline between Haitsma-style energy-difference fingerprints and landmark/peak fingerprints. The paper gives concrete preprocessing defaults, feature equations, block duration, distance model, and robustness thresholds that can become tests for a normalized-SSC fingerprint extractor.

## Open Questions
- [ ] The exact critical-band boundary table is referenced to Zwicker/Fastl and not printed; implementation must choose or reconstruct the 16 boundaries from 300 Hz to 5300 Hz.
- [ ] The paper does not specify all database-search details beyond using k-d trees for candidate nearest-neighborhood lookup.
- [ ] The comparative Fig. 4 values are graphical rather than tabulated, so exact normalized SSC/MFCC/tonality probabilities require re-digitization if needed.

## Related Work Worth Reading
- Haitsma and Kalker, "A highly robust audio fingerprinting system" (ISMIR 2002): major robust audio fingerprint baseline. *(p.III-216)*
- Kalker, Haitsma, and Oostveen, "Issues with digital watermarking and perceptual hashing" (SPIE 2001): requirements and perceptual-hashing context. *(p.III-216)*
- Paliwal, "Spectral subband centroid features for speech recognition" (ICASSP 1998): SSC feature precedent. *(p.III-216)*
- Herre, Allamanche, and Hellmuth, "Robust matching of audio signals using spectral flatness features" (WASPAA 2001): baseline feature comparison. *(p.III-216)*

## Collection Cross-References

### Already in Collection
- [A Highly Robust Audio Fingerprinting System](../Haitsma_2002_RobustAudioFingerprinting/notes.md) - cited as a major robust audio fingerprinting baseline; Seo et al. use a similar robust perceptual-fingerprint problem framing but replace Haitsma/Kalker's dense binary bark-band energy-difference subfingerprints with real-valued normalized spectral subband centroids.

### New Leads (Not Yet in Collection)
- Kalker, Haitsma, and Oostveen (2001) - "Issues with digital watermarking and perceptual hashing" - relevant for the fingerprinting requirements of robustness, pairwise independence, and database-search efficiency.
- Paliwal (1998) - "Spectral subband centroid features for speech recognition" - source for SSC features before the audio-fingerprinting adaptation.
- Chen et al. (2004) - "Recognition of noisy speech using dynamic spectral subband centroids" - evidence that SSC features can be robust under noisy speech conditions.
- Herre, Allamanche, and Hellmuth (2001) - "Robust matching of audio signals using spectral flatness features" - baseline feature family for the tonality/SFM comparison.
- Bohm, Berchtold, and Keim (2001) plus Bentley (1975) - high-dimensional indexing and k-d tree search background for candidate retrieval.

### Cited By (in Collection)
- (none found)

### Supersedes or Recontextualizes
- (none)

### Conceptual Links (not citation-based)
- [A Highly Robust Audio Fingerprinting System](../Haitsma_2002_RobustAudioFingerprinting/notes.md) - strong connection: both derive robust perceptual fingerprints from banded spectral representations, set explicit distance thresholds, and report robustness against MP3 compression, equalization, and time-scale/speed changes; Seo's SSC distance model is a real-valued alternative to Haitsma's BER model.
- [Content-based Identification of Audio Material Using MPEG-7 Low Level Description](../Allamanche_2001_Content-BasedIdentificationAudio/notes.md) - moderate connection: both compare handcrafted low-level audio descriptors under codec, equalization, and other content-preserving distortions; Seo's normalized SSC can be implemented as another compact descriptor candidate in that evaluation style.
- [A Review of Audio Fingerprinting](../Cano_2005_ReviewAudioFingerprinting/notes.md) - moderate connection: Seo instantiates the review's front-end/search/similarity architecture with critical-band SSC features, Euclidean distance, and false-alarm thresholding.
- [Audio Fingerprinting: Nearest Neighbor Search in High Dimensional Binary Spaces](../Miller_2005_AudioFingerprintingNearestNeighbor/notes.md) - moderate connection: Miller focuses on scalable nearest-neighbor search for dense binary fingerprints, while Seo uses k-d tree candidate retrieval for real-valued SSC blocks; both expose the search backend as a separable bottleneck once a compact fingerprint exists.
- [A Perceptual Audio Hashing Algorithm: A Tool for Robust Audio Identification and Information Hiding](../Mihcak_2001_PerceptualAudioHashingAlgorithm/notes.md) - moderate connection: both treat audio fingerprints as robust perceptual hashes and emphasize collision/false-alarm behavior, but Mihcak uses keyed MCLT-derived hashes while Seo uses unkeyed spectral-centroid blocks.
