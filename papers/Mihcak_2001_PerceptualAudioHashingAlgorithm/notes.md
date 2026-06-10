---
title: "A Perceptual Audio Hashing Algorithm: A Tool for Robust Audio Identification and Information Hiding"
authors: "M. Kivanc Mihcak; Ramarathnam Venkatesan"
year: 2001
venue: "Information Hiding, IH 2001, LNCS 2137"
doi_url: "https://doi.org/10.1007/3-540-45496-9_5"
pages: "51-65"
---

# A Perceptual Audio Hashing Algorithm: A Tool for Robust Audio Identification and Information Hiding

## One-Sentence Summary
Mihcak and Venkatesan propose a randomized perceptual audio hash that transforms audio into an MCLT time-frequency representation, extracts keyed randomized statistics, adaptively quantizes them, and decodes with Reed-Muller/error-correction machinery so perceptually similar clips collide while perceptually different clips remain separated. *(p.53, p.54, p.55, p.61, p.62)*

## Problem Addressed
Watermarking systems often reuse a secret key across many items, allowing each watermarked instance to leak partial information about the secret. A content-dependent perceptual hash can supply item-specific keys for watermarking, synchronize streams against insertion/deletion/time-dilation attacks, and identify audio clips as a database lookup robust to formatting and compression. *(p.51, p.52)*

## Key Contributions
- Defines randomized audio hashing goals: uniform outputs, pairwise independence for perceptually different inputs, and high-probability collisions for perceptually similar inputs. *(p.52, p.53)*
- Formalizes the intermediate hash objective as normalized Hamming separation: similar clips should have distance below `0.2`, while different clips should have distance above `0.35`. *(p.54)*
- Provides a four-stage algorithm: MCLT canonical transform, randomized interval/statistics estimation, adaptive randomized quantization, and error-correction decoding. *(p.54, p.55)*
- Introduces three keyed randomized statistics-estimation methods in the time-frequency plane: time-local/frequency-correlated, frequency-local/time-correlated, and random rectangles combining both. *(p.56, p.58, p.59)*
- Defines a pdf-adaptive randomized quantization scheme that adds controlled randomness around quantization boundaries to reduce collision probability while preserving closeness. *(p.60, p.61)*
- Uses first-order Reed-Muller codes and Exponential Pseudo Norm (EPN) matching to map quantized statistics to shorter binary strings. *(p.61, p.62)*
- Evaluates against roughly 100 attacks on 15-second WAV clips and reports Method III as best overall for most acceptable attacks, with Method I stronger for frequency-domain modifications and Method II stronger for temporal displacement attacks. *(p.62, p.64)*

## Study Design

## Methodology
The paper is an algorithm proposal with simulation tests. The implementation pipeline is keyed: the secret key seeds randomized splitting/statistics, randomized quantization, and related randomized steps. The authors test 15-second WAV clips under roughly 100 attacks from commercial software and compare whether the intermediate hash distances satisfy their separation target. *(p.54, p.56, p.62, p.64)*

## Key Equations / Statistical Models

Randomized output target:

$$
\Pr[H_K(X) = \alpha] \approx 2^{-L}
$$

Where `X` is an audio clip, `H_K` is the keyed hash function, `K` is the secret key, `\alpha` is a possible `L`-bit output, and `L` is final hash length. *(p.53)*

Pairwise independence target for perceptually different inputs:

$$
\Pr[H_K(X) = \alpha \mid H_K(Y) = \beta] \approx \Pr[H_K(X) = \alpha]
$$

Where `X` and `Y` are perceptually different clips and `\alpha`, `\beta` are hash values. *(p.53)*

Collision target for perceptually similar inputs:

$$
\Pr[H_K(X) = H_K(\hat{X})] \approx 1
$$

Where `\hat{X}` is a modified but perceptually same version of `X`. *(p.53)*

Metric-level goal:

$$
D(H_K(X), H_K(\hat{X})) = 0,\quad D(H_K(X), H_K(Y)) > 0
$$

Where `D` is a distance metric; the paper uses normalized Hamming distance for `D`. *(p.53, p.54)*

Intermediate hash separation target:

$$
D(h_K(X), h_K(\hat{X})) < 0.2,\quad D(h_K(X), h_K(Y)) > 0.35
$$

Where `h_K` is the intermediate hash function producing length `l` binary strings from audio clips. *(p.54)*

MCLT significance map:

$$
S_X(i,j)=
\begin{cases}
1 & \text{if } T_X(i,j) \ge H_X(i,j)\\
0 & \text{otherwise}
\end{cases}
$$

Where `T_X` is the MCLT time-frequency representation and `H_X` is the same-sized hearing threshold matrix. *(p.55)*

Adaptive quantization equal-probability bins:

$$
\int_{\Delta_{i-1}}^{\Delta_i} p_\mu(t)\,dt = \frac{1}{Q},\quad 0 \le i < Q
$$

Where `Q` is the number of quantization levels and `p_\mu` is the normalized histogram of the statistics vector. *(p.60)*

Central point definition:

$$
\int_{\Delta_{i-1}}^{C_i} p_\mu(t)\,dt =
\int_{C_i}^{\Delta_i} p_\mu(t)\,dt =
\frac{1}{2Q},\quad 0 \le i < Q
$$

Where `C_i` is the central point for a quantization bin. *(p.60)*

Randomization-interval symmetry around thresholds:

$$
\int_{A_i}^{\Delta_i} p_\mu(t)\,dt =
\int_{\Delta_i}^{B_i} p_\mu(t)\,dt,\quad 0 \le i < Q
$$

Where `[A_i,B_i]` is a randomization interval around threshold `\Delta_i`. *(p.60)*

Randomized quantization rule in an interval:

$$
A_i \le \mu_X(j) \le B_i \Longleftrightarrow
\hat{\mu}_X(j)=
\begin{cases}
i & \text{with probability }\frac{\int_{A_i}^{\mu_X(j)} p_\mu(t)\,dt}{\int_{A_i}^{B_i} p_\mu(t)\,dt}\\
i-1 & \text{with probability }\frac{\int_{\mu_X(j)}^{B_i} p_\mu(t)\,dt}{\int_{A_i}^{B_i} p_\mu(t)\,dt}
\end{cases}
$$

Where `\mu_X(j)` is a statistic and `\hat{\mu}_X(j)` is its quantized value. *(p.60)*

Deterministic quantization outside the random region:

$$
C_i \le \mu_X(j) \le A_i \Longleftrightarrow \hat{\mu}_X(j)=i-1
$$

$$
B_i \le \mu_X(j) < C_{i+1} \Longleftrightarrow \hat{\mu}_X(j)=i
$$

Where values outside the randomization interval map with probability 1. *(p.61)*

First-order Reed-Muller generator matrix shape:

$$
G =
\begin{bmatrix}
G_0\\
G_1
\end{bmatrix}
$$

Where `G_0` is one all-ones row, `G_1` has size `m` by `2^m`, each binary `m`-tuple appears once as a column, and the total generator matrix size is `(m+1)` by `2^m`. *(p.61)*

Exponential Pseudo Norm:

$$
\operatorname{EPN}(x,y) = \sum_{i=1}^{z} \Gamma^{|x_D(i)-y_D(i)|}
$$

Where `x_D` and `y_D` are length-`z` vectors over `{0,...,Q-1}`, `x` and `y` are their binary representations using `\lceil \log_2 Q\rceil` bits per component, `Q` is the number of quantization levels, and `\Gamma` is an exponential constant that penalizes large distances. *(p.62)*

## Parameters

| Name | Symbol | Units | Default | Range | Page | Notes |
|------|--------|-------|---------|-------|------|-------|
| Final hash length | L | bits | - | user/increased as needed | 53 | Final binary hash length. |
| Intermediate hash length | l | bits | - | `5L < l < 10L` typical | 54 | Intermediate hash length before list-decoding/final hash stage. |
| Intermediate-to-final length relation | M, L | bits | - | `M > L` | 54 | First stage obtains hash values of length `M`; later stage produces length `L`. |
| Similar-input intermediate distance threshold | D | normalized Hamming distance | `<0.2` | - | 54 | Desired distance between `h_K(X)` and `h_K(\hat{X})`. |
| Different-input intermediate distance threshold | D | normalized Hamming distance | `>0.35` | - | 54 | Desired distance between `h_K(X)` and `h_K(Y)`. |
| MCLT analysis/synthesis filter length | 2M | samples | - | - | 55 | Input is split into overlapping blocks of length `2M`. |
| MCLT block overlap | - | percent | 50 | - | 55, 56 | Neighboring MCLT blocks overlap by 50%. |
| Number of frequency bands per block | M | bands | - | - | 55 | Each MCLT block produces `M` frequency bands. |
| Number of MCLT blocks | N | blocks | - | - | 55 | `T_X` has size `M x N`. |
| Method I vector size | M_i | coefficients | `<= M` | - | 56, 57 | Significant coefficients from the `i`th time block after hearing-threshold filtering. |
| Method III total statistics length | U | statistics | user parameter | - | 58 | Number of randomized rectangles/statistics. |
| Method III rectangle width | ww_i | time units | randomized | `[ww-Delta_w, ww+Delta_w]` | 58 | Uniform realization; `ww` and `Delta_w` are user parameters. |
| Method III rectangle height | hh_i | frequency units | randomized | `[hh-Delta_h, hh+Delta_h]` | 58 | Uniform realization; `hh` and `Delta_h` are user parameters. |
| Quantization levels | Q | levels | - | `0 <= i < Q` | 60, 62 | Number of adaptive quantization levels. |
| Quantization randomization strength | - | probability mass ratio | user parameter | - | 61 | Controls randomness in each bin; same for all bins by symmetry. |
| Reed-Muller codeword length | 2^m | bits | - | - | 61 | First-order Reed-Muller codeword length. |
| Reed-Muller generator dimensions | G | rows x columns | `(m+1) x 2^m` | - | 61 | Generator matrix dimensions. |
| Binary bits per quantized component | - | bits | `ceil(log2 Q)` | - | 62 | Converts each `Q`-level component to binary. |
| EPN exponential constant | Gamma | dimensionless | chosen large | insensitive once large enough | 62 | Penalizes large component-distance deviations. |
| Test clip duration | - | seconds | 15 | - | 62 | Simulations use 15-second WAV audio clips. |
| Number of tested attacks | - | attacks | approximately 100 | - | 62 | Attacks performed by commercial software. |
| Frequency-band selectivity | - | Hz/kHz | 50 Hz-4 kHz | - | 64 | Human-ear-sensitive band used in synchronization preprocessing. |

## Effect Sizes / Key Quantitative Results

| Outcome | Measure | Value | CI | p | Population/Context | Page |
|---------|---------|-------|----|---|--------------------|------|
| Method I under inaudible attacks | Percent with zero error | 50-60% | - | - | Inaudible attacks in simulations | 64 |
| Method I target satisfaction | Qualitative | Achieves Eq. (2) for all inaudible attacks | - | - | Simulated attack suite | 64 |
| Method II relative performance | Qualitative | Inferior to Method I broadly; superior where Method I fails for delay/time stretching | - | - | Delay and time-stretching attacks | 64 |
| Method III relative performance | Qualitative | Best over broad attack class; achieves Eq. (2) for most acceptable nonsevere attacks | - | - | Acceptable attacks | 64 |

## Methods & Implementation Details
- Hash functions are keyed; for an attacker without `K`, the hash for a given content item should be unpredictable. *(p.51)*
- In streams, hashes can select watermark frames pseudo-randomly with a secret key and later locate those frames after insertion/deletion/time-dilation attacks. *(p.52)*
- Conventional hashes pursue randomness and approximate pairwise independence, but perceptual hashing adds the constraint that perceptually similar inputs should collide. *(p.52, p.53)*
- The paper uses normalized Hamming distance as `D`; metric details are intentionally not addressed beyond this simplification. *(p.53, p.54)*
- Stage 1 creates an intermediate hash. Stage 2, not fully solved in this paper, would use list-decoding procedures to generate a final length-`L` binary string. *(p.54)*
- Proposed algorithm steps: transform `X` to canonical MCLT representation `T_X`; apply randomized interval transformation/statistics estimation to estimate audible statistics `\mu_X`; apply randomized quantization to produce `\hat{\mu}_X`; decode with an error-correcting code to map close values together and produce intermediate hash `h_X`. *(p.54, p.55)*
- MCLT is a complex extension of MLT. It has perfect reconstruction and approximate shift-invariance, and its hearing-threshold maps have proven useful in compression and watermarking. *(p.55)*
- Time-frequency representation `T_X` is built by breaking audio into length-`2M` overlapping blocks with 50% overlap, applying MCLT independently to each block, and combining magnitudes into an `M x N` matrix. *(p.55, p.56)*
- A hearing-threshold matrix `H_X` flags coefficients as audible or inaudible; the significance map `S_X` is 1 where `T_X(i,j) >= H_X(i,j)`. *(p.55)*
- Statistics estimation exploits local and global correlations along both time and frequency because audio has structured time-frequency patterns that slowly vary in both dimensions. *(p.55, p.56)*
- Method I operates on each time block/column. It collects significant coefficients in a vector, recursively splits the vector at randomized points around midpoints, computes empirical means for each subvector, and concatenates all such statistics. *(p.56, p.57, p.58)*
- Randomized splitting recursively forms chunks; with two-level recursion the statistics vector length is 7. The randomization-region relative length and recursion level are user parameters. *(p.57, p.58)*
- Method II applies the same machinery over rows/frequency subbands, collecting first-order statistics per significant frequency band rather than per significant time block. *(p.58, p.59)*
- Method III creates randomized rectangles in the time-frequency plane; for each rectangle it randomly generates width, height, and center-of-gravity location, then computes a first-order statistic over significant coefficients inside the rectangle divided by rectangle area. *(p.58, p.59)*
- Methods I and II naturally include redundancy because high-level splitting statistics can be determined from lower-level split statistics; this redundancy resembles error-correction encoding and captures local and semi-global signal features. *(p.59)*
- Method I localizes in time and captures dominant notes per time block, making it more robust to frequency-domain linear filtering attacks. Method II localizes in frequency and captures temporal behavior of frequency bands, making it more robust to time-stretching or temporal-displacement attacks. *(p.59, p.64)*
- Method III combines tall/narrow rectangles that localize in time and short/wide rectangles that localize in frequency. *(p.59, p.60)*
- Adaptive quantization discretizes `\mu_X` while adding randomness to reduce collision probability. It uses the normalized histogram of `\mu_X` as the distribution estimate and makes bins equal-probability. *(p.60)*
- Randomization around bin thresholds is probability-density adaptive: near threshold, assignment becomes close to a fair coin toss; near interval endpoints, assignment becomes biased. *(p.61)*
- Increasing the randomization parameter increases output randomization and helps collision probability, but also increases attack vulnerability because small modifications can change the quantization probability rule. *(p.61)*
- Error-correction decoding converts `\hat{\mu}_X` to a binary string and shortens length while mapping similar audio clips close and different clips far under `D`. *(p.61)*
- EPN decoding procedure: divide `\hat{\mu}_X` into segments of chosen length; binary-encode components with `ceil(log2 Q)` bits; form first-order Reed-Muller generator matrix with codeword length near segment length; enumerate all possible input words; compute EPN between each corresponding codeword and segment; choose the minimum-EPN input word per segment; concatenate chosen words to form `h_X`. *(p.62)*
- Tested attack classes include silence suppression, amplitude modification, dynamic range processing, echo effects, delays, filtering/equalization/denoising, stretching, and pitch bending. *(p.62, p.63)*
- Synchronization preprocessing includes silence deletion, per-block amplitude normalization to dynamic range `[-1,1]`, and frequency-band selection over 50 Hz-4 kHz. *(p.64)*

## Figures of Interest
- **Fig. 1 (p.54):** Algorithm block diagram: audio clip `X` -> transform `T_X` -> statistics estimation `\mu_X` -> adaptive quantization `\hat{\mu}_X` -> error-correction decoding -> hash value `h_X`.
- **Fig. 2 (p.56):** MCLT implementation: length-`2M` overlapping blocks with 50% overlap, independent MCLT per block, and combined spectral decomposition matrix.
- **Fig. 3 (p.57):** Time-frequency representations and significance maps for two different audio clips; shows structured bands/fibers in `T_X` and `S_X`.
- **Fig. 4 (p.58):** Randomized splitting and chunk formation for first-order statistics; two-level recursion yields 7 chunks.
- **Fig. 5 (p.59):** Method I, II, and III in the time-frequency plane; left shows time-column and frequency-row operations, right shows randomized rectangles.
- **Fig. 6 (p.63):** Original audio, heavily band-pass-filtered audio, and stretched/pitch-bent audio; illustrates attack effects in time-frequency space.

## Results Summary
The algorithm achieved the Eq. (2) intermediate-hash goal for all inaudible attacks under Method I, with 50-60% of inaudible attacks yielding zero error. Method I fails for some slightly audible cases involving too much amplification, delay, or time stretching. Method II is broadly weaker than Method I but better for delay and time-stretching attacks. Method III is best overall for a broad class of acceptable attacks because it captures signal characteristics from both Method I and Method II. *(p.64)*

## Limitations
- The paper focuses on the intermediate hash stage and does not complete the Stage 2 list-decoding/final hash solution. *(p.54)*
- The paper drops the key subscript `K` for convenience after defining keyed hashing, but implementation must retain key separation because randomness depends on `K`. *(p.54, p.56)*
- Metrics are simplified; the authors state that standard metrics without randomization may pose problems and do not address increasing final length `L` in detail. *(p.53)*
- The choice of adaptive-quantization randomization strength is delicate because too little randomness raises collisions and too much randomness increases vulnerability to small attacks. *(p.61)*
- Robustness is hard; crude features resist change but collide for perceptually different data, while informative features are easier to perturb. *(p.64)*
- Future work is required for more geometric hash methods and new watermarking algorithms built from these ideas. *(p.65)*

## Arguments Against Prior Work
- Reusing a single watermarking key across many items can leak partial information per instance and possibly reveal the whole secret. *(p.51)*
- Using separate independent keys per item would make watermark verification/search workload too large. *(p.51)*
- Embedded information can support synchronization but may create circular dependencies or excessive search as attacks evolve. *(p.52)*
- Conventional hashes optimize randomness and pairwise independence but do not preserve perceptual similarity. *(p.52, p.53)*
- High-dimensional fixed quantization cells are implausible when original data are unknown unless input-adaptive schemes are used. *(p.64)*

## Design Rationale
- Use perceptual hashes as content-dependent keys so watermarking can avoid shared-key leakage without one manually managed key per content item. *(p.51)*
- Use randomized algorithms explicitly instead of assuming multimedia content entropy supplies random-looking hash values. *(p.52, p.53)*
- Use MCLT because it is approximately shift-invariant and well established in audio processing, compression, and watermarking. *(p.55)*
- Use only significant/audible coefficients in statistics estimation because acceptable attacks may erase or alter inaudible content, while significantly audible content should not change much. *(p.59)*
- Use keyed randomized statistics so perceptually similar clips produce close statistics, while different clips separate through random projections/statistics. *(p.56)*
- Use randomized adaptive quantization to preserve closeness while adding output randomness and reducing collision probability. *(p.60, p.61)*
- Use error-correction decoding because redundant statistics can be mapped to stable short binary strings. *(p.61, p.62)*
- Use Method III when attack type is unknown because it combines time-local and frequency-local robustness. *(p.59, p.64)*

## Testable Properties
- For perceptually similar inputs, `D(h_K(X), h_K(\hat{X})) < 0.2` should hold for the intermediate hash under the intended acceptable attack set. *(p.54)*
- For perceptually different inputs, `D(h_K(X), h_K(Y)) > 0.35` should hold for the intermediate hash. *(p.54)*
- MCLT preprocessing should split input into length-`2M` blocks with 50% neighbor overlap and produce an `M x N` time-frequency matrix. *(p.55, p.56)*
- The significance map should mark coefficients audible exactly when `T_X(i,j) >= H_X(i,j)`. *(p.55)*
- Method I should be more robust to frequency-domain linear filtering than Method II. *(p.59, p.64)*
- Method II should outperform Method I for delay and time-stretching attack classes. *(p.64)*
- Method III should outperform both in broad unknown-attack conditions unless attacks are too severe. *(p.64)*
- Adaptive quantization bins should have equal probability mass under `p_\mu`. *(p.60)*
- Values exactly at a threshold `\Delta_i` should behave like a fair coin toss in quantization. *(p.61)*
- Increasing quantization randomness should increase output randomization but also increase vulnerability to slight input modifications. *(p.61)*
- EPN decoding should choose the input word whose Reed-Muller codeword has minimum EPN against the quantized segment. *(p.62)*

## Relevance to Project
This paper is a concrete algorithmic complement to Haitsma-style and Shazam-style systems. It provides a keyed, robust perceptual hash design for content-dependent keys, watermark synchronization, and robust lookup. The strongest directly implementable pieces are the MCLT/significance-map front end, randomized region statistics, adaptive quantization, and the EPN/Reed-Muller decoding stage. It is especially useful if `audioprint` needs robust hashing under filtering, time shifts, stretching, pitch bend, and compression rather than only landmark-style exact matching.

## Open Questions
- [ ] How should `H_X`, the hearing threshold matrix, be computed in a modern implementation?
- [ ] What concrete values should be used for `M`, `Q`, segment length, splitting recursion level, rectangle geometry, and randomization-strength parameters?
- [ ] Can Method III be implemented efficiently enough for large-scale indexing, or should it be reserved for verification/reranking?
- [ ] Is EPN/Reed-Muller decoding still competitive with modern locality-sensitive hashing or learned embeddings?
- [ ] How should the unfinished Stage 2 list-decoding/final-hash step be completed for a fixed target false-positive rate?

## Related Work Worth Reading
- Mihcak, Venkatesan, and Jakubowski, "Blind image watermarking via derivation and quantization of robust semi-global statistics I," for the related watermarking/statistics design. *(p.65)*
- Venkatesan et al., "Robust image hashing," for the image-hashing precursor. *(p.53, p.65)*
- Malvar, "A modulated complex lapped transform and applications to audio processing," for MCLT details. *(p.54, p.55, p.65)*
- Shlien, "The modulated lapped transform, its time-varying forms, and applications to audio coding," for MLT/MCLT background. *(p.55, p.65)*
- Blahut, Theory and Practice of Error Control Codes, for Reed-Muller/error-correction background. *(p.61, p.65)*

## Extraction Provenance
Read from page images `pngs/page-000.png` through `pngs/page-014.png` converted from `paper.pdf`; no PDF text extraction was used as the basis for these notes.

## Collection Cross-References

### Already in Collection
- (none cited directly in this paper)

### New Leads (Not Yet in Collection)
- Mihcak, Venkatesan, and Jakubowski - "Blind image watermarking via derivation and quantization of robust semi-global statistics I" - related statistics/watermarking design.
- Venkatesan et al. (2000) - "Robust image hashing" - direct image-hashing precursor for the randomized perceptual hash formulation.
- Malvar (1999) - "A modulated complex lapped transform and applications to audio processing" - implementation source for MCLT.
- Shlien (1997) - "The modulated lapped transform, its time-varying forms, and applications to audio coding" - MLT/MCLT background.
- Blahut (1983) - "Theory and Practice of Error Control Codes" - Reed-Muller/error-correction-code background.

### Supersedes or Recontextualizes
- (none)

### Cited By (in Collection)
- [A Review of Audio Fingerprinting](../Cano_2005_ReviewAudioFingerprinting/notes.md) - cites this paper for MCLT-based perceptual hashing and the Exponential Pseudo Norm similarity measure.
- [Robust Audio Hashing for Audio Identification](../Ozer_2004_RobustAudioHashingAudioIdentification/notes.md) - cites this paper as a prior perceptual audio hash for robust identification and information hiding.
- [Perceptual Audio Hashing Functions](../Ozer_2005_PerceptualAudioHashingFunctions/notes.md) - cites this paper for randomized perceptual audio hashing and robust audio identification/information-hiding use cases.

### Conceptual Links (not citation-based)
- [A Review of Audio Fingerprinting](../Cano_2005_ReviewAudioFingerprinting/notes.md) - strong connection: Cano's review abstracts this paper into the broader fingerprinting framework, specifically identifying MCLT and EPN as feature/similarity options.
- [A Highly Robust Audio Fingerprinting System](../Haitsma_2002_RobustAudioFingerprinting/notes.md) - moderate connection: both are robust perceptual-hashing systems, but Mihcak uses keyed randomized MCLT statistics for watermarking/lookup while Haitsma uses deterministic bark-band energy-difference bits and BER matching for identification.
- [Waveprint: Efficient wavelet-based audio fingerprinting](../Baluja_2008_WaveprintEfficientWavelet-basedAudio/notes.md) - moderate connection: both treat audio as structured time-frequency evidence and build compact robust hashes, but Mihcak uses keyed randomized statistics and error-correction decoding while Waveprint uses top-wavelet signatures with MinHash/LSH.
- [Perceptual Audio Hashing Functions](../Ozer_2005_PerceptualAudioHashingFunctions/notes.md) - strong connection: both treat perceptual hashing as robust identification plus security/watermarking infrastructure, but Mihcak uses keyed randomized MCLT statistics while Ozer et al. use periodicity/SVD-MFCC and keyed frame permutations.
