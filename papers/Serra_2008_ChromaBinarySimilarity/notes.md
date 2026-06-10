---
title: "Chroma Binary Similarity and Local Alignment Applied to Cover Song Identification"
authors: "Joan Serra, Emilia Gomez, Perfecto Herrera, and Xavier Serra"
year: 2008
venue: "IEEE Transactions on Audio, Speech, and Language Processing"
doi_url: "https://doi.org/10.1109/TASL.2008.924595"
pages: 14
---

# Chroma Binary Similarity and Local Alignment Applied to Cover Song Identification

## One-Sentence Summary
This paper turns cover-song identification into local subsequence alignment over OTI-transposed, high-resolution HPCP chroma sequences, using a binary similarity matrix and a Smith-Waterman-like dynamic-programming local alignment score. *(p.1138-p.1150)*

## Problem Addressed
Cover versions preserve tonal sequence more reliably than timbre, instrumentation, recording production, tempo, lyrics language, or structure. Existing systems used chroma or melody descriptors, cross-correlation, DTW, edit distances, string matching, LSH, beat tracking, or summarization, but the paper argues that global alignment and intermediate stages such as key estimation or beat tracking can degrade cover identification when songs have structural changes or when those intermediate estimates fail. *(p.1138-p.1145)*

## Key Contributions
- A controlled experimental framework isolating cover-identification parameters: chroma resolution, local chroma cost/similarity, key transposition method, beat tracking/averaging, and DTW constraints. *(p.1139-p.1145)*
- Evidence that 36-bin HPCP, correlation-like similarity, OTI transposition, no beat-tracking intermediate, and local constraints improve over many standard variants. *(p.1142-p.1145)*
- A proposed method using 36-bin HPCP, global-HPCP optimal transposition index, OTI-based binary similarity, dynamic-programming local alignment, and duration-normalized inverse scoring. *(p.1145-p.1148)*
- Strong evaluation on DB75, DB330, DB2053, and MIREX 2007, with the proposed method outperforming cross-correlation and DTW baselines. *(p.1141-p.1150)*

## Study Design
- **Type:** Algorithmic benchmark with cross-validated parameter studies and held-out dataset evaluation. *(p.1141-p.1148)*
- **Population:** DB75 has 75 songs and 15 cover sets; DB330 has 330 songs and 30 cover sets; DB2053 has 2053 songs and 451 cover sets from personal collections, with 591 confusing songs. *(p.1141)*
- **Intervention(s):** Cover-song similarity methods based on HPCP descriptors, cross-correlation, DTW, and the proposed OTI-based binary local-alignment method. *(p.1139-p.1148)*
- **Comparator(s):** Cross-correlation approach, unconstrained DTW, globally constrained DTW (Sakoe-Chiba and Itakura), locally constrained DTW (MyersT1 and MyersT2), common chroma-distance binaries, and MIREX 2007 submissions. *(p.1141-p.1149)*
- **Primary endpoint(s):** F-measure, average recall within first retrieved answers (`R1` or `R10` depending on table), and MIREX measures `TNC10`, `MNC10`, `MAP`, and `Rank1`. *(p.1141-p.1149)*
- **Secondary endpoint(s):** Runtime in MIREX 2007; qualitative error analysis of confused covers. *(p.1148-p.1149)*
- **Follow-up:** Not applicable.

## Methodology
The paper computes Harmonic Pitch Class Profiles (HPCPs) from spectral peaks in short overlapping windows, normalizes each vector, optionally averages vectors over frames or beats, transposes songs to a common key using either key estimation or an Optimal Transposition Index (OTI), builds similarity/dissimilarity matrices, and compares global alignment, constrained DTW, and local dynamic programming. The final proposed method extracts 36-bin HPCPs, uses frame averaging factor 10 rather than beat tracking, circularly shifts one sequence by OTI, thresholds chroma similarity into a binary matrix, runs a local alignment dynamic program with gap penalties, takes the maximum local-alignment peak, normalizes by song lengths, and inverts the score to produce a dissimilarity. *(p.1139-p.1148)*

## Key Equations / Statistical Models

$$
OTI(\vec{h}_A,\vec{h}_B)=\arg\max_{0 \le id \le N_H-1}\{\vec{h}_A \cdot circshift_{N_H}(\vec{h}_B,id)\}
$$

Where `h_A` and `h_B` are global HPCP vectors, `N_H` is HPCP dimensionality, and `circshift` rotates the vector to the right by `id` bins. *(p.1142)*

$$
\vec{h}^{T_r}_{A,i}=circshift_{N_H}(\vec{h}_{A,i}, OTI)
$$

Where each HPCP vector in one song is circularly shifted by the OTI to transpose the sequence to the other song's tonality. *(p.1142)*

$$
s(\vec{h}^{T_r}_{A,i}, \vec{h}_{B,j}) =
\begin{cases}
\mu_+, & \text{if } OTI(\vec{h}^{T_r}_{A,i}, \vec{h}_{B,j}) \in \{0,1,N_H-1\},\\
\mu_-, & \text{otherwise}
\end{cases}
$$

Where `mu+` and `mu-` are match/mismatch constants; the paper uses `+1` and `-0.9`, with tested ranges around +/-0.7 to +/-1.25 changing metrics by less than 5%. *(p.1147)*

$$
H_{i,j}=\max
\begin{cases}
H_{i-1,j-1}+S_{i-1,j-1}-\delta(S_{i-2,j-2},S_{i-1,j-1})\\
H_{i,j-2}+S_{i,j-1}-\delta(S_{i,j-2},S_{i,j-1})\\
H_{i-2,j}+S_{i-1,j}-\delta(S_{i-2,j},S_{i-1,j})\\
0
\end{cases}
$$

Where `H` is the `(n+1) x (m+1)` local alignment matrix, `S` is the binary similarity matrix, and `delta` is the penalty for gap opening or extension. *(p.1147)*

$$
\delta(a,b)=
\begin{cases}
0, & \text{if } b>0 \text{ (no gap)}\\
c_1, & \text{if } b \le 0 \text{ and } a<0 \text{ (gap opening)}\\
c_2, & \text{if } b \le 0 \text{ and } a \ge 0 \text{ (gap extension)}
\end{cases}
$$

Where the empirically selected values are `c1 = 0.5` for gap opening and `c2 = 0.7` for gap extension; tested values between 0.3 and 1 varied little. *(p.1147)*

$$
Score(HPCP^{T_r}_A,HPCP_B)=\max\{H_{i,j}\}
$$

Where the highest peak in `H` is treated as the best local alignment between subsequences. *(p.1147)*

$$
d(song_A,song_B)=\frac{n+m}{Score(HPCP^{T_r}_A,HPCP_B)}
$$

Where `n` and `m` are the compared song lengths; the score is normalized by combined duration/sequence length and inverted to obtain a dissimilarity. *(p.1148)*

## Parameters

| Name | Symbol | Units | Default | Range | Page | Notes |
|------|--------|-------|---------|-------|------|-------|
| HPCP window length | - | ms | 93 | - | 1139 | Blackman-Harris 62 dB window. |
| Frame overlap | - | % | 50 | - | 1139 | Used before DFT spectral peak extraction. |
| Spectral peak frequency band | f_i | Hz | - | 40-5000 | 1139 | Local maxima outside this band are discarded. |
| Reference tuning frequency | - | Hz | around 440 | variable | 1139 | Estimated from spectral-peak deviations. |
| HPCP resolutions tested | N_H | bins/octave | 36 | 12, 24, 36 | 1139-1142 | 36 bins corresponds to 1/3 semitone. |
| Peak-to-bin weighting length | l | semitones | 4/3 | - | 1140 | Cosine-squared weighting window around bin frequency. |
| Harmonic contribution count | H | harmonics | 8 | - | 1140 | Peak frequency contributes to harmonics submultiples. |
| Harmonic decay | rho | dimensionless | 0.6 | - | 1140 | Exponential decay along frequency for harmonic contributions. |
| DB75 total songs | - | songs | 75 | - | 1141 | 15 cover sets, 5 covers per set. |
| DB330 total songs | - | songs | 330 | - | 1141 | 30 cover sets, 11 covers per set. |
| DB2053 total songs | - | songs | 2053 | - | 1141 | 451 cover sets, average 4.24 covers per set. |
| Confusing songs | - | songs | 591 | - | 1141 | Non-cover songs with similar genre/artist context. |
| Averaging factor | k | frames | 10 | 1 beat, 5, 10, 15, 20, 25, 30, 40 | 1143 | Proposed method uses 10-frame averaging. |
| Proposed local alignment gap opening | c1 | score units | 0.5 | 0.3-1 tested | 1147 | Used in DPLA penalty function. |
| Proposed local alignment gap extension | c2 | score units | 0.7 | 0.3-1 tested | 1147 | Used in DPLA penalty function. |
| Proposed similarity match value | mu+ | score units | +1 | +/-0.7 to +/-1.25 tested | 1147 | Assigned when OTI is 0, 1, or N_H - 1. |
| Proposed similarity mismatch value | mu- | score units | -0.9 | +/-0.7 to +/-1.25 tested | 1147 | Assigned otherwise. |
| MIREX 2007 answer limit | - | retrieved answers | 10 | - | 1148-1149 | MIREX measures use first 10 returned items. |

## Effect Sizes / Key Quantitative Results

| Outcome | Measure | Value | CI | p | Population/Context | Page |
|---------|---------|-------|----|---|--------------------|------|
| 12-bin HPCP cross-correlation | F-measure / R1 | 0.495 / 0.429 | - | - | DB75 | 1142 |
| 24-bin HPCP cross-correlation | F-measure / R1 | 0.511 / 0.435 | - | - | DB75 | 1142 |
| 36-bin HPCP cross-correlation | F-measure / R1 | 0.558 / 0.489 | - | - | DB75 | 1142 |
| Cosine distance | F-measure / R1 | 0.504 / 0.436 | - | - | DB75 | 1142 |
| Correlation distance | F-measure / R1 | 0.537 / 0.461 | - | - | DB75 | 1142 |
| Global HPCP + OTI | F-measure / R1 | 0.569 / 0.500 | - | - | DB75 | 1143 |
| Key-finding transposition | F-measure / R1 | 0.474 / 0.400 | - | - | DB75 | 1143 |
| Best averaging factor in Table V | F-measure / R1 | 0.514 / 0.463 | - | - | Averaging factor 20, DB75 DTW variants averaged | 1143 |
| Locally constrained MyersT1 | F-measure / R1 | 0.624 / 0.570 | - | - | DB75, Table VI | 1143 |
| Locally constrained MyersT2 | F-measure / R1 | 0.608 / 0.552 | - | - | DB75, Table VI | 1143 |
| Simple unconstrained DTW | F-measure / R1 | 0.600 / 0.541 | - | - | DB75, Table VI | 1143 |
| Sakoe-Chiba global DTW | F-measure / R1 | 0.321 / 0.283 | - | - | DB75, Table VI | 1143 |
| Itakura global DTW | F-measure / R1 | 0.344 / 0.304 | - | - | DB75, Table VI | 1143 |
| Proposed OTI-based binary similarity | F-measure / R10 | 0.601 / 0.576 | - | - | DB2053, Table VIII | 1148 |
| Dot product binary matrix | F-measure / R10 | 0.132 / 0.136 | - | - | DB2053, Table VIII | 1148 |
| Euclidean binary matrix | F-measure / R10 | 0.218 / 0.216 | - | - | DB2053, Table VIII | 1148 |
| Cosine binary matrix | F-measure / R10 | 0.221 / 0.219 | - | - | DB2053, Table VIII | 1148 |
| Correlation binary matrix | F-measure / R10 | 0.239 / 0.247 | - | - | DB2053, Table VIII | 1148 |
| Proposed method on DB75 | F-measure | 0.868 | - | - | Best parameters | 1148 |
| DTW on DB75 | F-measure | 0.651 | - | - | Best parameters | 1148 |
| Cross-correlation on DB75 | F-measure | 0.638 | - | - | Best parameters | 1148 |
| Proposed method on DB330 | F-measure | 0.688 | - | - | Best parameters | 1148 |
| DTW on DB330 | F-measure | 0.485 | - | - | Best parameters | 1148 |
| Cross-correlation on DB330 | F-measure | 0.348 | - | - | Best parameters | 1148 |
| Proposed method on DB2053 | F-measure | 0.601 | - | - | Best parameters | 1148 |
| DTW on DB2053 | F-measure | 0.399 | - | - | Best parameters | 1148 |
| Cross-correlation on DB2053 | F-measure | 0.169 | - | - | Best parameters | 1148 |
| MIREX 2007 proposed system | MAP | 0.521 | - | significant vs six systems | MIREX 2007 | 1148-1149 |
| MIREX 2007 proposed system | MNC10 | 5.009 | - | - | MIREX 2007 | 1149 |
| MIREX 2007 proposed system | TNC10 | 1653 | - | - | MIREX 2007 | 1149 |
| MIREX 2007 proposed system | Rank1 | 9.367 | - | - | MIREX 2007 | 1149 |
| MIREX 2007 proposed runtime | Runtime | 01:37 | - | - | Single thread | 1149 |

## Methods & Implementation Details
- HPCP extraction: window audio with 93 ms Blackman-Harris windows and 50% overlap, compute DFT, whiten by spectral envelope normalization, collect local spectral peaks in 40-5000 Hz, estimate tuning/reference frequency near 440 Hz, map peaks into pitch-class bins, weight by squared cosine with length 4/3 semitones, add harmonic submultiple contributions for `H=8` using decay `rho=0.6`, and normalize. *(p.1139-p.1140)*
- Cross-correlation baseline: normalize each frame by maximum amplitude, compute beat timestamps with an aubio-adapted beat tracker, average HPCP vectors between beats, transpose using key extraction or all-transposition search, cross-correlate tempo-independent sequences, length-normalize by shorter segment, high-pass-filter local maxima, and use reciprocal maximum peak as dissimilarity. *(p.1140-p.1141)*
- DTW baseline: skip beat tracking, average every `k` consecutive descriptor frames for speed, normalize each vector by maximum value, transpose to common key, compute an `n x m` cumulative distance matrix using a local cost (often Euclidean or correlation-derived), and optionally constrain paths. *(p.1141-p.1144)*
- Global DTW constraints tested include Sakoe-Chiba and Itakura; global constraints strongly reduced accuracy because correct cover alignment may be far from the main diagonal under structural change. *(p.1143-p.1145)*
- Local DTW constraints MyersT1/MyersT2 change recursion to permit no tempo deviation, 2x tempo deviation, and 0.5x tempo deviation while preventing undesirable repeated one-to-many warping. *(p.1143-p.1144)*
- Proposed preprocessing: compute 36-bin HPCPs, average by 10 frames, compute global HPCPs for both songs, derive OTI by dot-product maximization, and circularly shift one whole HPCP sequence by that OTI. *(p.1145-p.1146)*
- Proposed similarity matrix: use binary values rather than Euclidean distances; mark local vectors as matching when their OTI is 0 or within one 36-bin step, accounting for small tuning differences. *(p.1146-p.1147)*
- Proposed DPLA: use a Smith-Waterman-like local alignment matrix over the binary similarity matrix, with local constraints and gap penalties, then take the highest local-alignment peak. *(p.1147)*
- Proposed postprocessing: normalize the maximum DPLA score by the two song lengths and invert to obtain a duration-independent dissimilarity. *(p.1148)*

## Figures of Interest
- **Fig. 1 (p.1140):** General HPCP feature extraction block diagram from audio through preprocessing, tuning reference, pitch-class mapping, and normalization.
- **Fig. 2 (p.1140):** High-resolution HPCP sequence for an excerpt of John Lennon's "Imagine".
- **Fig. 3 (p.1143):** Simple DTW versus locally constrained DTW; local constraints remove pathological warping.
- **Fig. 4 (p.1143):** Unconstrained, Sakoe-Chiba, and Itakura DTW examples showing how global constraints can break correct alignments under tempo/structure change.
- **Fig. 5 (p.1146):** Proposed system block diagram: HPCP extraction, global HPCP, OTI/song transposition, binary similarity matrix, DPLA, postprocessing, distance.
- **Fig. 6 (p.1146):** Euclidean, OTI-binary, and common-tonal-progression binary similarity matrices; OTI-binary reveals diagonal local agreement.
- **Fig. 7 (p.1147):** Local alignment matrix `H` showing two aligned sections and different song halves.
- **Fig. 8 (p.1148):** Average recall curves for BLE baseline, cross-correlation, DTW, and proposed DPLA on DB2053.

## Results Summary
Higher HPCP resolution improves accuracy, with 36 bins best among 12/24/36. Correlation distance outperforms cosine distance in baseline experiments. OTI transposition beats a key-estimation algorithm by a large margin. Beat tracking is not necessary for the best DTW/local-alignment results; frame averaging without beat tracking works better when combined with local constraints. Global DTW constraints hurt because real cover alignments can depart from the main diagonal. The proposed OTI-binary DPLA method reaches 0.868 F-measure on DB75, 0.688 on DB330, and 0.601 on DB2053, outperforming best cross-correlation and DTW variants. In MIREX 2007 it ranked best on all considered measures and achieved MAP 0.521. *(p.1142-p.1149)*

## Limitations
The method is still computationally heavier than exact fingerprint lookup and was evaluated as a similarity measure over fixed databases rather than a production-scale indexed search. It relies on tonal/chroma progression and can confuse songs sharing simple progressions, such as I-IV-I or I-V-IV-I, even when they are not covers. It is also intentionally insensitive to timbre, so timbral differences cannot rescue ambiguous harmonic cases. *(p.1148-p.1149)*

## Arguments Against Prior Work
- Euclidean distances between chroma vectors are questionable because tonality features are not necessarily Euclidean; the authors prefer binary agreement around OTI. *(p.1144-p.1147)*
- Key estimation and beat tracking are intermediate processes with their own errors; when chained, they can create a "weakest link" failure mode. *(p.1145)*
- Global alignment methods cannot cope with strong structural edits because correct local correspondences may lie far from the main diagonal. *(p.1143-p.1145)*
- Whole-song cross-correlation and global DTW are less suitable than local alignment for cover versions with missing, repeated, or rearranged sections. *(p.1145)*

## Design Rationale
- Use HPCP because tonal pitch-class features are robust to instrumentation and timbre differences and have a record of success in cover identification. *(p.1139-p.1140)*
- Use 36-bin resolution because the tests show improved accuracy and it supports fine OTI/tuning handling. *(p.1142-p.1146)*
- Use OTI instead of key estimation because it directly optimizes pairwise transposition and avoids a separate error-prone musical-key estimate. *(p.1142-p.1145)*
- Use binary similarity because exact continuous chroma distance is hard to interpret perceptually, while binary agreement makes alignment paths clearer and enables string-alignment techniques. *(p.1146-p.1147)*
- Use local dynamic programming because covers may share only subsequences and may undergo structural changes. *(p.1145-p.1147)*
- Normalize the local-alignment score by song lengths and invert it so the final value is a comparable dissimilarity. *(p.1148)*

## Testable Properties
- Increasing HPCP resolution from 12 to 36 bins should improve F-measure on DB75-like cross-correlation tests. *(p.1142)*
- Correlation-based chroma comparison should outperform cosine distance in the tested baseline setting. *(p.1142)*
- OTI transposition should outperform conventional key-estimation transposition for cover identification. *(p.1143)*
- Global DTW constraints should underperform local constraints when cover versions have structural change. *(p.1143-p.1145)*
- The proposed OTI-based binary similarity matrix should outperform binary matrices derived from dot product, Euclidean distance, cosine similarity, and correlation after DPLA thresholding. *(p.1148)*
- Proposed-method F-measure should be roughly 0.868 on DB75, 0.688 on DB330, and 0.601 on DB2053 under comparable data and parameter settings. *(p.1148)*
- On MIREX 2007, the system should outperform the listed alternatives in `TNC10`, `MNC10`, `MAP`, and `Rank1`. *(p.1149)*

## Relevance to Project
For audioprint, this paper is a strong reference for a "same song, different performance" layer, distinct from exact recording fingerprinting. It provides a concrete implementation target for chroma/HPCP extraction, transposition-invariant comparison, and local-alignment scoring, and it gives clear test fixtures and expected quantitative behavior for regression tests.

## Open Questions
- [ ] Can OTI-binary DPLA be accelerated with candidate generation or locality-sensitive indexing without losing its local-alignment benefit?
- [ ] How should the method be calibrated against exact-fingerprint systems so cover matching does not create false positives for audio identification?
- [ ] Are 36-bin HPCPs still the best representation versus modern CQT/chroma or learned tonal embeddings?
- [ ] Can simple-progression confusions be reduced by adding rhythm, structure, melody contour, or timbre-aware tie-breakers?

## Related Work Worth Reading
- Ellis and Poliner 2007 for beat-synchronous chroma cross-correlation baseline. *(p.1150)*
- Gomez 2006 and Gomez/Herrera work on tonal description and HPCP extraction. *(p.1140, p.1150)*
- Bello 2007 for chord-sequence cover retrieval with approximate matching. *(p.1150)*
- Smith and Waterman 1981 for local sequence alignment. *(p.1150)*
- Serra 2007 thesis and MIREX extended abstract for expanded implementation details and experiments. *(p.1150)*

## Collection Cross-References

### Already in Collection
- [Identifying 'Cover Songs' with Chroma Features and Dynamic Programming Beat Tracking](../Ellis_2007_IdentifyingCoverSongs/notes.md) — cited as the direct beat-synchronous chroma cross-correlation baseline; this paper evaluates related components and replaces whole-song cross-correlation with OTI-based binary local alignment.
- [Audio Matching via Chroma-Based Statistical Features](../Muller_2005_AudioMatchingChroma/notes.md) — cited as chroma-based statistical audio matching; this paper keeps the tonal-sequence premise but argues for high-resolution HPCP, OTI transposition, and local alignment rather than broader CENS statistics.

### New Leads (Not Yet in Collection)
- Bello (2007) — "Audio-based cover song retrieval using approximate chord sequences: Testing shifts, gaps, swaps and beats" — relevant for chord-sequence cover retrieval and edit-like transformations.
- Gomez (2006) — "Tonal description of music audio signals" — relevant for HPCP extraction and tonal descriptor implementation details.
- Serra (2007) — "Music similarity based on sequences of descriptors: Tonal features applied to audio cover song identification" — likely contains expanded parameter studies and implementation detail.
- Smith and Waterman (1981) — "Identification of common molecular subsequences" — source of the local sequence alignment method adapted to chroma matrices.

### Supersedes or Recontextualizes
- [Identifying 'Cover Songs' with Chroma Features and Dynamic Programming Beat Tracking](../Ellis_2007_IdentifyingCoverSongs/notes.md) — recontextualizes whole-song beat-synchronous chroma correlation as a useful but weaker predecessor; the reported proposed method improves F-measure over cross-correlation on DB75, DB330, and DB2053.

### Cited By (in Collection)
- [Large-Scale Cover Song Recognition Using the 2D Fourier Transform Magnitude](../Bertin-Mahieux_2012_Large-ScaleCoverSongRecognition/notes.md) — cites this paper as the DTW/local-alignment family likely suitable as a slower second-stage verifier after scalable 2DFTM candidate ranking.

### Conceptual Links (not citation-based)
- [Audio Matching via Chroma-Based Statistical Features](../Muller_2005_AudioMatchingChroma/notes.md) — both papers use chroma as an interpretation-invariant musical sequence representation; Muller et al. aggregate CENS features for robust matching, while Serra et al. emphasize high-resolution HPCP and local subsequence alignment for covers with structural edits.
- [Echoprint: An Open Music Identification Service](../Ellis_2011_EchoprintOpenMusic/notes.md) — useful contrast with exact identification: Echoprint indexes onset-timing hashes for scalable recording lookup, while Serra et al. accept heavier tonal local alignment to find alternate performances of the same song.
- [Large-Scale Cover Song Recognition Using Hashed Chroma Landmarks](../Bertin-Mahieux_2011_HashedChromaLandmarks/notes.md) — strong connection: Bertin-Mahieux and Ellis trade alignment quality for scalable jumpcode hashing, while this paper provides the heavier local-alignment style that can verify structurally changed covers.
- [Large-Scale Cover Song Recognition Using the 2D Fourier Transform Magnitude](../Bertin-Mahieux_2012_Large-ScaleCoverSongRecognition/notes.md) — strong connection: 2DFTM is a scalable first-stage vector ranker, and this paper's chroma binary similarity/local alignment is the natural slower reranker suggested for the top candidates.
