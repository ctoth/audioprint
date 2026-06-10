---
title: "Known-Artist Live Song Identification Using Audio Hashprints"
authors: "TJ Tsai, Thomas Pratzlich, Meinard Muller"
year: 2017
venue: "IEEE Transactions on Multimedia"
doi_url: "https://doi.org/10.1109/TMM.2017.2669864"
pages: 14
---

# Known-Artist Live Song Identification Using Audio Hashprints

## One-Sentence Summary
The paper implements known-artist live song ID by turning artist-specific studio recordings into compact 64-bit CQT delta hashprints learned with unsupervised PCA-style filters, then matching short noisy phone recordings by cross-correlation with tunable downsampling and rescoring. *(p.1-p.4)*

## Problem Addressed
Live song ID sits between exact audio fingerprinting and cover-song detection: phone queries are short and noisy like fingerprinting, but live performances differ in key, tempo, arrangement, instrumentation, and vocals like cover songs. The system assumes GPS/time metadata can identify the concert artist, reducing the search to one artist's catalog, then identifies which released studio track is being performed. *(p.1-p.2)*

## Key Contributions
- Defines "hashprints": compact binary audio fingerprints derived from unsupervised, artist-specific spectro-temporal filters and packed as 64-bit integers. *(p.2-p.4)*
- Uses CQT pitch-scale log-energy features, delta thresholding, and Hamming-distance/cross-correlation search to support short live phone queries. *(p.3-p.4)*
- Evaluates against five cover-song/fingerprinting/live-song baselines on the Gracenote live song identification benchmark. *(p.6-p.8)*
- Shows MRR improves from 0.68 for the prior live-song baseline to 0.81 at no downsampling, or 0.79 with downsampling factor 3 and about 0.9 s/query average runtime. *(p.8, p.10, p.12)*

## Methodology
The system has three stages: use GPS and timestamp to infer the concert artist, compute hashprints for query audio and for every candidate studio track/pitch-shift variant by that artist, and search the artist-specific hashprint database. The authors focus on the known-artist search problem, assuming an event database is available and that each live query corresponds to a song already released on a studio album. *(p.2)*

Offline, the system extracts hashprints from all studio album tracks for the artist. To tolerate key differences, each song is represented by nine hashprint sequences: original key plus four quartertones above and four quartertones below. Online, the query hashprint sequence is compared with all database sequences and ranked by maximum bit-agreement cross-correlation score. *(p.4)*

## Key Equations / Statistical Models

$$
\max_{x_i} x_i^T S x_i \quad \text{subject to } ||x_i||_2^2 = 1,\; x_i^T x_j = 0,\; j=1,\ldots,i-1
$$

Where: `S` is the covariance matrix of CQT log-energy context vectors from an artist's studio tracks, and `x_i` is the coefficient vector for the i-th spectro-temporal filter. The objective maximizes output variance while orthogonality decorrelates filters. *(p.4)*

$$
MRR = \frac{1}{N}\sum_{i=1}^{N}\frac{1}{R_i}
$$

Where: `N` is the number of benchmark queries and `R_i` is the rank of the correct item for query `i`; higher is better and 1.0 is perfect. *(p.7)*

## Parameters

| Name | Symbol | Units | Default | Range | Page | Notes |
|------|--------|-------|---------|-------|------|-------|
| CQT subbands per octave | - | bands/octave | 24 | - | 3 | Quarter-tone resolution to handle tuning/key changes. |
| CQT frequency span | - | Hz | C3-C8 | 130.81-4186.01 | 3 | 121 subband log-energy values per frame. |
| CQT frame interval | - | ms | 12.4 | - | 3 | One log-energy vector every 12.4 ms. |
| Spectro-temporal filters | N | filters/bits | 64 | 8-64 tested | 3,9 | One binary bit per filter; 64 chosen for 64-bit packing. |
| Delta separation | T | seconds | 0.992 | 0.062-1.488 | 3,9 | Best value in Fig. 6 with 20 context frames. |
| Context frames | w | frames | 20 | 1-60 tested | 8-9 | More context helps up to about 20 frames; 30 used only for filter visualization. |
| Key-shift variants | - | sequences/song | 9 | original +/- 4 quartertones | 4 | Increases searchable sequences by 9x. |
| Query length | - | seconds | 6 | - | 6-7 | Benchmark query clips extracted every 6 seconds from live recordings. |
| Downsampling factor | B | frames | 1 or 3 | 1-5 tested | 4,8,10 | Search computation falls by roughly B^2; B=3 gives 0.9 s/query. |
| Rescored candidates | L | sequences | top L | not specified | 4 | Downsampled rough ranking followed by full-resolution rescoring. |
| Dataset artists | - | count | 10 | - | 6 | Big K.R.I.T., Chromeo, Death Cab for Cutie, Foo Fighters, Kanye West, Maroon 5, One Direction, Taylor Swift, T.I., Tom Petty. |
| Studio songs per artist | - | songs | varies | 44-193 | 6 | Table I. |
| Live queries | - | clips | 1000 total | 100 per artist | 6-7 | Cell-phone recordings from 10 YouTube live videos per artist. |

## Effect Sizes / Key Quantitative Results

| Outcome | Measure | Value | CI | p | Population/Context | Page |
|---------|---------|-------|----|---|--------------------|------|
| Prior live-song baseline | MRR | 0.68 | - | - | Rafii et al. baseline on Gracenote benchmark | 8 |
| Hashprint no downsampling | MRR | 0.81 | - | - | HP(1), cross-correlation | 8 |
| Hashprint downsampling 3 | MRR | 0.79 | - | - | HP(3), cross-correlation | 8,10 |
| Random filter LSH baseline | MRR | 0.65 | - | - | Random coefficients instead of learned filters | 10 |
| Subsequence DTW | MRR | 0.75-0.78 | - | - | Across context values | 9 |
| Cross-correlation | MRR | 0.76-0.81 | - | - | Across context values | 9 |
| Downsample 1 runtime no rescore | sec/query | 3.43 | - | - | CQT 0.51 s, search 2.87 s | 10 |
| Downsample 3 runtime with rescore | sec/query | 0.90 | - | - | CQT 0.51 s, search 0.35 s | 10 |
| Reported prior system runtime | sec/query | 10 | - | - | Rafii et al. self-reported average | 10 |
| Database size 10 to 75 | MRR drop | 0.89 to 0.82 | - | - | Downsampling factor 1 | 11 |
| Database size 75 to 300 | MRR drop | 0.82 to 0.81 | - | - | Downsampling factor 1 | 11 |
| Latency target size <=200 | MRR/runtime | 0.75 / 1.3 s | - | - | Tuned downsampling | 11 |
| Latency target size <=300 | MRR/runtime | 0.74 / 1.6 s | - | - | Tuned downsampling | 11 |

## Methods & Implementation Details
- Compute CQT log-energy values with 24 subbands/octave from C3 to C8; the representation yields 121 values every 12.4 ms. *(p.3)*
- Build a context vector for each frame by concatenating current and neighboring CQT log-energy frames; use the covariance eigenvectors as artist-specific spectro-temporal filters. *(p.3-p.4)*
- Apply 64 filters to each frame to get 64 real-valued features; compute delta features at separation `T`; threshold each delta at zero so bits are balanced. *(p.3-p.4)*
- Pack the 64 binary values per frame into one 64-bit integer; Hamming distance can then be computed with XOR plus bit count. *(p.3-p.4)*
- The delta-threshold design is deliberately volume-invariant; direct thresholding of spectro-temporal values was rejected because it is not volume-invariant. *(p.3-p.4)*
- Learned filters are unsupervised and per artist, requiring only studio recordings rather than noisy live annotations. *(p.4-p.6)*
- Cross-correlation search chooses the offset maximizing bit agreement between query and candidate reference sequence, then uses that maximum agreement as the candidate's score. *(p.4)*
- Downsampling both query and reference by factor `B` reduces search work by about `B^2`; rescoring reranks the top `L` candidates at full hashprint resolution. *(p.4-p.5)*
- Subsequence DTW was tested with Hamming-distance costs and step sizes {(1,1),(1,2),(2,1)}; cross-correlation still performed better. *(p.8-p.9)*
- For database-size simulations, if requested size exceeded an artist's real catalog, the authors padded with randomly selected songs from other artists, so results may overstate within-artist variation. *(p.11)*

## Figures of Interest
- **Fig. 1 (p.2):** System architecture: query audio plus GPS/timestamp enters event database, artist-specific hashprint database, and search.
- **Fig. 2 (p.3):** Hashprint computation: CQT -> 64 learned filters -> delta sign bits -> 64-bit integer packing.
- **Fig. 3 (p.7):** Aggregate MRR comparison against five baselines; HP(1) and HP(3) dominate.
- **Fig. 4 (p.8):** Artist breakdown; Chromeo easiest, Tom Petty hardest, likely due to dataset size/style.
- **Fig. 5 (p.8):** Cross-correlation beats subsequence DTW across context-frame counts.
- **Fig. 6 (p.9):** Context frames and delta separation; best reported default is T=992 ms and w=20.
- **Fig. 7 (p.9):** Bit count; performance improves asymptotically and plateaus by 64 bits.
- **Fig. 8 / Table III (p.10):** Downsampling/rescoring accuracy-runtime tradeoff.
- **Fig. 9 / Fig. 10 (p.11):** Database size effects on MRR and runtime.
- **Fig. 11 / Fig. 12 (p.12):** Learned filters for Big K.R.I.T. and Taylor Swift, showing artist-specific modulation patterns.

## Results Summary
The proposed system outperforms five baselines, including cover-song systems, Shazam/Panako-style fingerprinting, and the prior live-song system. The main result is that hashprints raise MRR from 0.68 to 0.81 with no downsampling, or to 0.79 while reducing runtime to 0.90 seconds/query with downsampling factor 3 and rescoring. *(p.7-p.10)*

The authors conclude that local tempo deviations in six-second live queries are small enough that simple cross-correlation is better than subsequence DTW, provided hashprints span enough temporal context. Larger context helps until roughly 20 frames; too-small delta separation yields correlated features, while too-large separation discards too much of the six-second query. *(p.8-p.9)*

## Limitations
- The system assumes concert-event metadata can infer the artist; it would fail for an unknown venue/event or unlisted performer. *(p.2, p.12)*
- It assumes the live query corresponds to a song from a recorded studio album; a new unreleased song requires fallback to a different retrieval mode. *(p.2, p.12)*
- The evaluation uses a proprietary Gracenote benchmark with only 10 artists, so generalization to broader artist/style catalogs remains open. *(p.6, p.12)*
- Search is exhaustive within the known artist; it is practical because the artist catalog is small, but a global multi-artist search would need another indexing layer. *(p.5, p.10-p.11)*
- The published runtime includes a fixed CQT cost, but the authors note streaming CQT could reduce perceived latency and was not implemented. *(p.10)*

## Arguments Against Prior Work
- Exact fingerprinting systems assume source-signal identity and struggle with live-performance differences in instrumentation, vocals, arrangement, key, and tempo. *(p.1-p.2, p.8)*
- Cover-song systems often need full clean recordings or long windows, making them unsuitable for six-second noisy phone queries. *(p.1-p.2, p.7)*
- Index-based fingerprinting scales well but can lose performance when the task becomes non-exact matching; the authors choose exhaustive artist-specific search for accuracy and tunable latency. *(p.6)*
- Ranking-loss approaches and overly general learned representations are not needed for this known-artist setup; per-artist unsupervised filters exploit the small, artist-specific database. *(p.6, p.12)*

## Design Rationale
- Binary features are compact, efficient for XOR/Hamming distance, and suitable for large searchable audio databases. *(p.3)*
- Balanced, uncorrelated bits maximize information density; high-variance filter outputs reduce threshold noise sensitivity. *(p.3-p.4)*
- CQT is chosen over mel spectrograms because pitch-like information and efficient pitch-shifted variants matter for live music. *(p.3, p.6)*
- Delta features are chosen for volume invariance and robustness; per-frame normalization was tested but performed worse. *(p.3-p.4)*
- Downsampling plus full-resolution rescoring exposes an explicit accuracy/latency knob. *(p.4-p.5, p.10-p.11)*
- Artist-specific filters are preferred because different artists emphasize different temporal/spectral modulations; Big K.R.I.T. filters lean more rhythmic, Taylor Swift filters more harmony/pitch-based. *(p.12)*

## Testable Properties
- A valid implementation should produce 121 CQT log-energy values every 12.4 ms over C3-C8 with 24 subbands/octave. *(p.3)*
- Each hashprint frame should pack 64 balanced binary delta bits into one 64-bit integer. *(p.3-p.4)*
- Orthogonal learned filters should be eigenvectors of the artist-specific CQT-context covariance matrix. *(p.4)*
- For six-second queries on this benchmark, cross-correlation should outperform subsequence DTW across tested context-frame values. *(p.8-p.9)*
- Increasing hashprint bits from 8 to 64 should improve MRR and plateau by 64 bits. *(p.9)*
- With downsampling factor 3 and rescoring, MRR should remain about 0.79 while runtime falls to about 0.90 s/query on the reported hardware. *(p.10)*
- Search runtime should scale roughly linearly with database size once CQT extraction is fixed. *(p.11)*

## Relevance to Project
This is directly relevant to audioprint as an implementation blueprint for a robust, classical audio hashprint pipeline: CQT feature extraction, per-catalog unsupervised filter learning, compact binary packing, Hamming/cross-correlation matching, pitch-shift variants, and explicit latency/accuracy tuning.

## Open Questions
- [ ] How well does per-artist filter learning transfer when the catalog is small or when only streaming snippets are available?
- [ ] Can the artist-specific exhaustive search be combined with a first-stage global index without losing live-performance robustness?
- [ ] Would learned neural embeddings outperform hashprints under the same six-second noisy live-query conditions?
- [ ] How should the system detect and gracefully handle unreleased songs or wrong artist metadata?

## Related Work Worth Reading
- Rafii, Coover, and Han 2014: direct prior live-version identification baseline. *(p.7, p.13)*
- Wang 2003: Shazam landmark fingerprinting baseline. *(p.7, p.13)*
- Six and Leman 2014: Panako pitch/time-scale tolerant acoustic fingerprinting. *(p.7, p.14)*
- Tsai and Stolcke 2016: multiple alignment of unsynchronized meeting recordings, source of the hashprint-style idea. *(p.13)*
- Muller 2015: Fundamentals of Music Processing, cited for DTW and MIR background. *(p.12)*

## Extraction Provenance
Notes were extracted by reading every generated page image `pngs/page-000.png` through `pngs/page-013.png` directly; no PDF text extraction was used.

## Collection Cross-References

### Already in Collection
- [A Highly Robust Audio Fingerprinting System](../Haitsma_2002_RobustAudioFingerprinting/notes.md) - cited as a canonical robust binary audio fingerprinting baseline whose compact bit-string design anticipates hashprints.
- [An Industrial-Strength Audio Search Algorithm](../Wang_2003_IndustrialStrengthAudioSearch/notes.md) - cited as the Shazam-style exact-match landmark baseline that performs poorly for live-performance variation.
- [Waveprint: Efficient wavelet-based audio fingerprinting](../Baluja_2008_WaveprintEfficientWavelet-basedAudio/notes.md) - cited as a compact wavelet/MinHash fingerprinting predecessor.
- [Panako - A Scalable Acoustic Fingerprinting System Handling Time-Scale and Pitch Modification](../Six_2014_PanakoScalableAcousticFingerprinting/notes.md) - cited as the pitch/time-scale tolerant peak-hash baseline used in comparison.
- [Robust Quad-Based Audio Fingerprinting](../Sonnleitner_2016_RobustQuad-BasedAudioFingerprinting/notes.md) - cited through quad-based audio fingerprinting work for time/frequency scaling robustness.
- [Audio fingerprinting based on normalized spectral subband centroids](../Seo_2005_AudioFingerprintingNormalizedSpectral/notes.md) - cited as a spectral-subband binary fingerprint family.
- [Content-based Identification of Audio Material Using MPEG-7 Low Level Description](../Allamanche_2001_Content-BasedIdentificationAudio/notes.md) - cited as a standardized MPEG-7 low-level descriptor identification system.

### New Leads (Not Yet in Collection)
- Rafii, Coover, and Han (2014), "An audio fingerprinting system for live version identification using image processing techniques" - the direct live-version baseline improved from MRR 0.68.
- Tsai and Stolcke (2016), "Robust and efficient multiple alignment of unsynchronized meeting recordings" - source lineage for robust unsupervised binary hashprints.
- Schorkhuber and Klapuri (2010), "Constant-Q transform toolbox for music processing" - implementation reference for the CQT front end.
- Weiss, Torralba, and Fergus (2009), "Spectral hashing" - hashing framework reinterpreted by hashprints with delta thresholding for volume invariance.

### Supersedes or Recontextualizes
- Recontextualizes exact-match audio fingerprints and cover-song systems as two insufficient extremes for live song ID: exact-match fingerprints are too brittle to live performance changes, while cover-song systems often need long/clean inputs. *(p.1-p.2, p.8)*

### Cited By (in Collection)
- [Now Playing: Continuous Low-Power Music Recognition](../Arcas_2017_NowPlayingContinuousLow-power/notes.md) - cites this paper as the constant-Q binary hashprint predecessor in the lineage of compact audio fingerprints.

### Conceptual Links (not citation-based)
- [Now Playing: Continuous Low-Power Music Recognition](../Arcas_2017_NowPlayingContinuousLow-power/notes.md) - Strong connection: both solve short-query music recognition with compact fingerprints and sequence matching, but Tsai optimizes known-artist live-performance robustness while Now Playing optimizes passive on-device exact recognition and battery/storage constraints.
- [Neural Audio Fingerprint for High-Specific Audio Retrieval Based on Contrastive Learning](../Chang_2020_NeuralAudioFingerprintHigh-specific/notes.md) - Moderate connection: both transform short audio windows into compact search keys and aggregate sequence evidence, but Tsai learns unsupervised CQT binary hashprints while Chang et al. learns contrastive neural embeddings for exact segment retrieval.
- [Panako - A Scalable Acoustic Fingerprinting System Handling Time-Scale and Pitch Modification](../Six_2014_PanakoScalableAcousticFingerprinting/notes.md) - Strong connection: both explicitly address pitch/time variation, with Panako encoding geometric peak triples and Tsai using CQT pitch-shift variants plus delta hashprints.
- [An Industrial-Strength Audio Search Algorithm](../Wang_2003_IndustrialStrengthAudioSearch/notes.md) - Moderate connection: Wang's sparse landmark hashing is the exact-match reference point that Tsai modifies away from by using artist-specific learned binary CQT deltas and fuzzy cross-correlation.
