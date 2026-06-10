---
title: "Audio Matching via Chroma-Based Statistical Features"
authors: "Meinard Muller; Frank Kurth; Michael Clausen"
year: 2005
venue: "ISMIR 2005"
doi_url: null
pages: 8
source_pdf: "papers/Muller_2005_AudioMatchingChroma/paper.pdf"
page_images_read: "papers/Muller_2005_AudioMatchingChroma/pngs/page-000.png through page-007.png"
---

# Audio Matching via Chroma-Based Statistical Features

## One-Sentence Summary
The paper defines CENS, a chroma-energy feature that compresses local harmonic content into one normalized 12-dimensional vector per second, and uses sliding cosine-distance matching plus tempo-modified query variants to retrieve musically corresponding classical excerpts across interpretations, arrangements, and synthesized MIDI sources. *(p.288-p.292)*

## Problem Addressed
The authors target audio matching rather than ordinary audio identification: given a 10-30 second query excerpt from one interpretation of a classical piece, retrieve all corresponding excerpts from other recordings, interpretations, arrangements, or synthesized MIDI versions that contain the same musical content. The difficulty is that valid matches may differ in dynamics, timbre, articulation, instrumentation, local tempo, and global tempo. *(p.288-p.289)*

## Key Contributions
- Introduces chroma energy normalized statistics (CENS) features, built from short-time chroma energy distributions and longer-window quantized statistics, to emphasize harmonic progression while suppressing dynamics, timbre, articulation, noise, and local timing differences. *(p.288-p.290)*
- Defines a simple sliding sequence distance based on the average inner product of normalized CENS vectors, producing a distance function over a concatenated database sequence. *(p.291)*
- Handles global tempo differences without dynamic time warping by producing multiple query feature sequences with modified statistics-window sizes and downsampling factors, then taking the pointwise minimum distance across query-tempo variants. *(p.292)*
- Gives implementation complexity for the distance function: convolution form computable with FFT-based convolution in `O(D N log M)` operations, with `D = 12`, database length `N`, and query length `M`. *(p.292)*
- Evaluates on 112 hours of mono 22050 Hz uncompressed classical audio, showing useful retrieval across interpretations, piano arrangements, and synthesized MIDI, with many correct matches below a `Delta^min < 0.2` operating threshold. *(p.292-p.295)*

## Study Design

*Non-clinical algorithm paper with empirical retrieval experiments on a curated classical-music database.*

## Methodology
The method preprocesses every database file into a single concatenated sequence of CENS feature vectors while retaining track-boundary metadata. A query is converted to CENS features, optionally into several tempo-modified CENS variants, and compared against every subsequence of the database feature sequence. Matches are obtained by repeatedly selecting minima of the distance function, suppressing a neighborhood around each selected minimum to avoid duplicate hits, and stopping when enough matches are retrieved or a threshold is exceeded. *(p.291-p.292)*

## Key Equations / Statistical Models

Normalized chroma energy vector:

$$
\frac{\vec{v}}{\sum_{i=1}^{12} v_i}
$$

Where `v = (v_1, ..., v_12)` is the 12-dimensional vector formed by summing short-time mean-square powers of all pitches belonging to each chroma class. The paper assigns a uniform chroma distribution during extremely low-energy passages before normalization. *(p.289)*

Quantized chroma vector:

$$
\bar{v} = (0, 4, 3, 1, 2, 0, \ldots, 0)
$$

Where the example input vector is `v = (0.02, 0.5, 0.3, 0.07, 1.1, 0, ..., 0)` and components are quantized by thresholds: `4` if `v_i >= 0.4`; `3` if `0.2 <= v_i < 0.4`; `2` if `0.1 <= v_i < 0.2`; `1` if `0.05 <= v_i < 0.1`; `0` otherwise. *(p.290)*

CENS feature space:

$$
\mathcal{F} := \left\{\vec{x} = (x_1,\ldots,x_{12}) \in \mathbb{R}^{12} \mid x_i \geq 0,\ \sum_{i=1}^{12} x_i^2 = 1 \right\}
$$

Where each vector is obtained after component-wise Hann-window smoothing, downsampling by 10, and Euclidean normalization. *(p.290)*

Feature sequences for database and query:

$$
F[D] = (\vec{v}^{1}, \vec{v}^{2}, \ldots, \vec{v}^{N}), \quad F[Q] = (\vec{w}^{1}, \vec{w}^{2}, \ldots, \vec{w}^{M})
$$

Where `D` is the concatenated audio database, `Q` is the query clip, `N` is database feature length, `M` is query feature length, `v^n in F` for `n in [1:N]`, and `w^m in F` for `m in [1:M]`. *(p.291)*

Subsequence distance:

$$
d^{M}(X,Y) := 1 - \frac{1}{M}\sum_{m=1}^{M}\langle \vec{x}^{m}, \vec{y}^{m}\rangle
$$

Where `X = (x^1, ..., x^M)` and `Y = (y^1, ..., y^M)` are CENS subsequences; the inner product equals cosine similarity because vectors are normalized. The distance is zero for identical subsequences and lies in `[0,1]`. *(p.291)*

Database-query distance function:

$$
\Delta(i) := d^M\left((\vec{v}^{i}, \vec{v}^{i+1}, \ldots, \vec{v}^{i+M-1}),(\vec{w}^{1}, \vec{w}^{2}, \ldots, \vec{w}^{M})\right)
$$

Where `i in [1:N-M+1]`; for `i in [N-M+2:N]`, `Delta(i) := 1`. `Delta(i)` describes the distance between the query and the database subsequence starting at database position `i`. *(p.291)*

Duplicate-match suppression:

$$
\Delta(j) := 1 \quad \text{for } j \in [i-\lfloor M/2 \rfloor : i+\lfloor M/2 \rfloor]\cap[1:N]
$$

Where `i` is the current best-matching index. The suppressed neighborhood has length `M`, preventing overlapping variants of the same local match from being selected repeatedly. *(p.291)*

Tempo-robust distance:

$$
\Delta^{\min}(i) := \min(\Delta^{7}(i), \ldots, \Delta^{14}(i))
$$

Where the superscript is the downsampling-factor index for the query-side CENS computation. The original distance is `Delta = Delta^10`; using several query variants covers roughly `-40%` to `+40%` global tempo variation. *(p.292)*

Efficient convolution form:

$$
\Delta(i) = 1 - \frac{1}{M}\sum_{m=1}^{M}\langle \vec{v}^{i+m-1}, \vec{w}^{m}\rangle
$$

Where each of the 12 component sums can be expressed as a convolution and evaluated with FFT-based convolution in `O(D N log M)` operations. *(p.292)*

## Parameters

| Name | Symbol | Units | Default | Range | Page | Notes |
|------|--------|-------|---------|-------|------|-------|
| Query duration | - | s | 10-30 | 10-30 | 288, 291 | Typical query clip length for matching. |
| Pitch bands | `p` | MIDI pitch | 88 bands | 21-108 | 289 | Bands correspond to A0 through C8. |
| Local mean-square power window | - | ms | 200 | - | 289 | Rectangular STMSP window per subband. |
| Local window overlap | - | fraction | 0.5 | - | 289 | Half-window overlap. |
| Initial chroma feature rate | - | vectors/s | 10 | - | 289 | One 12-D chroma distribution every 100 ms after local stage. |
| Chroma dimension | `D` | classes | 12 | - | 289, 292 | The 12 pitch classes. |
| Quantization threshold 4 | - | normalized energy | 0.4 | `v_i >= 0.4` | 290 | Highest CENS pre-smoothing quantization level. |
| Quantization threshold 3 | - | normalized energy | 0.2 | `0.2 <= v_i < 0.4` | 290 | Second-highest quantization level. |
| Quantization threshold 2 | - | normalized energy | 0.1 | `0.1 <= v_i < 0.2` | 290 | Middle quantization level. |
| Quantization threshold 1 | - | normalized energy | 0.05 | `0.05 <= v_i < 0.1` | 290 | Lowest nonzero quantization level. |
| Statistics Hann window length | `ws` | chroma vectors | 41 | 29-57 | 290, 292 | Default spans roughly 4100 ms before downsampling. |
| Default downsampling factor | `df` | vectors | 10 | 7-14 | 290, 292 | Default yields one CENS vector per second. |
| Tempo-change simulation factor | `tc` | ratio | 1.0 | 0.7-1.43 | 292 | Table 1 maps `ws, df` pairs to tempo factors. |
| Tempo variant 1 | `ws, df, tc` | mixed | `29, 7, 1.43` | - | 292 | Fastest simulated tempo variant. |
| Tempo variant 4 | `ws, df, tc` | mixed | `41, 10, 1.0` | - | 292 | Original/default query feature settings. |
| Tempo variant 8 | `ws, df, tc` | mixed | `57, 14, 0.7` | - | 292 | Slowest simulated tempo variant. |
| Matching threshold used in discussion | `Delta^min` | distance | 0.2 | `<0.2` | 293-p.295 | Many reported "correct" matches are below this threshold; authors note some false matches can also fall below it. |
| Database duration | - | h | 112 | - | 292 | Classical database used in experiments. |
| Database sampling | - | Hz | 22050 | - | 292 | Mono uncompressed audio. |
| Database audio files | - | count | 1167 | - | 292 | Covers Bach, Bartok, Bernstein, Beethoven, Chopin, Dvorak, Elgar, Mozart, Orff, Ravel, Schubert, Shostakovich, Vivaldi, Wagner. |
| Raw database size | - | GB | 16.5 | - | 292 | Original uncompressed data. |
| CENS feature storage | - | MB | 40.3 | - | 293 | More than 400x reduction from raw audio. |
| Baseline query runtime | - | s/query | about 1 | 1 | 293 | Runtime with `Delta` only on Pentium IV 3 GHz, 1 GB RAM, Windows 2000. |
| Tempo-robust query runtime | - | s/query | 7-10 | 7-10 | 293, 295 | Runtime with `Delta^min`; authors identify indexing as future work. |

## Effect Sizes / Key Quantitative Results

| Outcome | Measure | Value | CI | p | Population/Context | Page |
|---------|---------|-------|----|---|--------------------|------|
| Feature compression | ratio | >400x | - | - | 40.3 MB CENS from 16.5 GB raw audio | 293 |
| Beethoven "BeetF" retrieval | correct among top 15 | 14/15 | - | - | First 20 measures of Beethoven Fifth; only 14th match was wrong | 293 |
| Beethoven "BeetF" reliable threshold | matches below threshold | first 13 < 0.2 | - | - | Correct first-movement occurrences across five interpretations | 293 |
| Beethoven-Liszt "BeLiF" retrieval | correct among top 6 | 6/6 | - | - | Piano arrangement of Beethoven Fifth; first six matches are all correct | 293 |
| Schubert "SchuU" retrieval | correct occurrences | 17/17 | - | - | Schubert Unfinished, measures 9-21; 18th match distance 0.205 | 294 |
| Orff "O Fortuna" broad retrieval | matches below 0.2 | 75 | - | - | Query of first four measures retrieves variations from Carmina Burana episodes | 294 |
| Vivaldi "VivaS" retrieval | correct among top 7 | 7/7 | - | - | Synthesized MIDI query, measures 44-55 of Spring RV269 No. 1 | 294 |
| Shostakovich short query | matches below 0.2 | 590 | - | - | 13 s / 12-measure query; many broad matches | 294 |
| Shostakovich medium query | matches below 0.2 | 23 | - | - | 22 s / 20-measure query; fewer matches | 294 |
| Shostakovich long query | matches below 0.2 | 8 | - | - | 29 s / 27-measure query; exactly eight correct occurrences | 294 |
| Bach Goldberg short query | matches below 0.2 | 576, 214 correct | - | - | 10 s / first four measures from synthesized MIDI | 295 |
| Bach Goldberg medium query | matches below 0.2 | 307, 195 correct | - | - | 20 s / first eight measures | 295 |
| Bach Goldberg long query | matches below 0.2 | 144, 127 correct | - | - | 30 s / first twelve measures | 295 |

## Methods & Implementation Details
- Use a filter bank of elliptic filters with strong cutoff properties and forward-backward filtering to separate adjacent note bands before chroma aggregation. *(p.289)*
- Compute short-time mean-square power for each of 88 note subbands using a 200 ms rectangular window with 50% overlap. *(p.289)*
- Aggregate all pitch bands with the same chroma label into one of 12 chroma energies, then normalize by total chroma energy; replace very low-energy passages with a uniform distribution to suppress silence and pause artifacts. *(p.289)*
- Quantize normalized chroma components using thresholds `0.4`, `0.2`, `0.1`, and `0.05` before longer-window statistics. *(p.290)*
- Smooth each quantized chroma component with a Hann window of length 41, downsample by 10, and L2-normalize to get one CENS vector per second, each representing roughly 4.1 s of audio context. *(p.290)*
- Concatenate database feature sequences into one large feature document `F[D]`; keep track boundaries as supplemental data rather than splitting the search domain. *(p.291)*
- Repeatedly find the minimum of `Delta`, report the corresponding database audio clip, suppress an `M`-length neighborhood around that minimum, and continue until enough matches are found or the threshold is exceeded. *(p.291)*
- For tempo robustness, compute multiple query CENS sequences with different statistics-window/downsampling pairs and take the minimum distance across `Delta^7` through `Delta^14`; local tempo variation is absorbed by CENS smoothing, while global tempo is handled by query variants. *(p.292)*
- In the reported MATLAB implementation, a 10-30 second query takes about 1 s for `Delta` and 7-10 s for `Delta^min` on Pentium IV 3 GHz / 1 GB RAM / Windows 2000. *(p.293)*

## Figures of Interest
- **Fig. 1 (p.290):** First 21 seconds of Bernstein's Beethoven Fifth; light curves show 10 chroma distributions per second and dark bars show one CENS feature per second.
- **Fig. 2 (p.290):** CENS features for Sawallisch's corresponding Beethoven Fifth excerpt, visually similar to Fig. 1 despite interpretation differences.
- **Fig. 3 (p.291):** Schematic of sliding distance-function computation between query sequence `F[Q]` and database sequence `F[D]`.
- **Fig. 4 (p.292):** Distance function and the first ten retrieved matches for a four-piece database; top hits include repeated and cross-interpretation Beethoven Fifth excerpts.
- **Fig. 5 (p.292):** Shows how query-tempo variants alter distance functions for Bernstein query versus Karajan interpretation.
- **Fig. 6 (p.293):** Full-database `Delta^min` for "BeetF" with all 13 matches below 0.2 shown in enlarged view.
- **Fig. 7 (p.294):** Beethoven-Liszt piano arrangement query: five Beethoven interpretation occurrences among best six matches below 0.2.
- **Fig. 8 (p.294):** Schubert Unfinished query: 17 exact occurrences below 0.2 across six interpretations.
- **Fig. 9 (p.295):** Shostakovich Waltz query lengths; longer queries make the matching regions sharper and reduce false matches.

## Results Summary
The system retrieves musically corresponding passages over a large classical corpus with strong robustness to instrumentation and interpretation changes when harmonic progression is characteristic. Short 10-13 second queries can produce many low-distance matches when the harmonic progression is underspecified, while roughly 20-30 second queries generally provide enough harmonic context for stable matching. The authors' empirical threshold discussions repeatedly use `Delta^min < 0.2`, but they do not present it as a universal threshold; it is an observed useful operating region for their database and examples. *(p.293-p.295)*

## Limitations
- Fixed frequency bands assume reasonably well-tuned instruments; 30-40 cent center-frequency deviations can be handled by wide passbands, but strong vibrato or pitch oscillation can smear pitch and degrade CENS features. *(p.291)*
- CENS depends on harmonic progression; percussion-dominated material or music with nearly unchanging harmony can produce false positives or miss true matches. *(p.295)*
- The current implementation does full scan matching and takes 7-10 s per query with tempo variants; the authors identify indexing as needed for substantially lower query time. *(p.293, p.295)*
- Experiments were manually evaluated against expected occurrences from known database configuration; the authors state that automated large-scale testing remains important future work. *(p.295)*

## Arguments Against Prior Work
- Ordinary audio identification systems are too strict for this matching task because they typically search for the same recording position and do not tolerate broad musical similarity across interpretations or arrangements. *(p.289)*
- Dynamic time warping with score/MIDI alignment can synchronize two versions of the same piece, but audio matching here requires finding a short hidden query excerpt across a database, not aligning two known recordings. *(p.289)*
- Simply enlarging the first-stage local analysis window would average away useful local harmonic information; the paper instead uses a two-stage feature where local chroma remains available before larger-window statistics are applied. *(p.290)*

## Design Rationale
- Chroma features are selected because Western tonal music's harmonic progression is strongly reflected in pitch-class energy and is relatively invariant to octave, timbre, and instrumentation. *(p.289-p.290)*
- Quantization plus longer-window statistics deliberately trades local precision for robustness to articulation, local tempo deviation, note attacks, and note-group realizations such as trills or arpeggios. *(p.290)*
- Multiple query variants are preferred over full dynamic time warping for global tempo because they are simple, independent, and can reuse the same database feature sequence. *(p.292)*
- The authors propose adding orthogonal features such as beat, timbre, or dynamics in future ranking because CENS false matches with low distance can share harmonic progression while differing in other perceptual dimensions. *(p.295)*

## Testable Properties
- Feature extraction should emit one 12-dimensional L2-normalized CENS vector per second after 10 Hz chroma distributions are quantized, Hann-smoothed over 41 frames, downsampled by 10, and normalized. *(p.290)*
- Each CENS vector must be nonnegative and have squared L2 norm 1. *(p.290)*
- Identical query/database CENS subsequences must produce distance 0 under `d^M`; all distances must lie in `[0,1]`. *(p.291)*
- The original tempo distance must equal `Delta^10`, and the tempo-robust distance must be the pointwise minimum across `Delta^7` through `Delta^14`. *(p.292)*
- Changing `(ws, df)` from `(41,10)` to `(53,13)` should simulate a tempo factor of about `10/13 = 0.77`. *(p.292)*
- For the authors' database, longer Shostakovich queries should reduce low-distance matches from 590 at 13 s to 23 at 22 s and 8 at 29 s under `Delta^min < 0.2`. *(p.294)*

## Relevance to Project
This is directly relevant to audioprint as a classical, interpretable, tempo-aware feature baseline. It is not a compact hash-table fingerprint like Shazam, but it gives concrete extraction defaults, distance equations, feature-rate/storage estimates, and evaluation cases for robust matching where the goal is musical correspondence rather than exact recording identity.

## Open Questions
- [ ] How should `Delta^min < 0.2` be recalibrated for non-classical or noisy consumer audio? *(p.293-p.295)*
- [ ] Which index structure best supports the sliding inner-product distance without losing the approximate query-tempo robustness? *(p.293, p.295)*
- [ ] How should CENS be combined with beat, timbre, dynamics, or landmark fingerprints to reject harmonically similar false matches? *(p.295)*

## Related Work Worth Reading
- Bartsch and Wakefield (2005) for chroma-based audio thumbnailing. *(p.289, p.295)*
- Allamanche et al. (2001), Kurth et al. (2002), and Wang (2003) for audio identification baselines. *(p.289, p.295)*
- Muller, Kurth, and Roder (2004) for audio synchronization and anchor matches. *(p.289, p.295)*
- Tzanetakis et al. (2002) for pitch histograms and symbolic/audio music retrieval. *(p.289, p.295)*

## Collection Cross-References

### Already in Collection
- [Content-based Identification of Audio Material Using MPEG-7 Low Level Description](../Allamanche_2001_Content-BasedIdentificationAudio/notes.md) - cited as an audio-identification baseline whose stricter same-recording target differs from this paper's interpretation-tolerant audio matching.
- [An Industrial-Strength Audio Search Algorithm](../Wang_2003_IndustrialStrengthAudioSearch/notes.md) - cited as an audio-identification baseline; Wang's landmark hashes solve exact industrial search, while this paper targets musically corresponding excerpts across performances.

### New Leads (Not Yet in Collection)
- Bartsch and Wakefield (2005) - "Audio thumbnailing of popular music using chroma-based representations" - chroma-feature precursor for harmonic-progression matching.
- Hu, Dannenberg, and Tzanetakis (2003) - "Polyphonic audio matching and alignment for music retrieval" - dynamic-time-warping alignment comparator.
- Kurth, Clausen, and Ribbrock (2002) - "Identification of highly distorted audio material for querying large scale data bases" - earlier audio-identification work from the author group.
- Muller, Kurth, and Roder (2004) - "Towards an efficient algorithm for automatic score-to-audio synchronization" - score-to-audio synchronization and anchor-match precursor.
- Turetsky and Ellis (2003) - "Force-aligning MIDI syntheses for polyphonic music transcription generation" - MIDI/audio alignment background.
- Tzanetakis, Ermolinskyi, and Cook (2002) - "Pitch histograms in audio and symbolic music information retrieval" - statistical pitch-feature precursor.

### Supersedes or Recontextualizes
- (none)

### Cited By (in Collection)
- [The Cyclic Beat Spectrum: Tempo-Related Audio Features for Time-Scale Invariant Audio Identification](../Kurth_2006_CyclicBeatSpectrum/notes.md) - cites this paper as the chroma/harmonic companion feature family that CBS can complement for broader audio matching.
- [Identifying 'Cover Songs' with Chroma Features and Dynamic Programming Beat Tracking](../Ellis_2007_IdentifyingCoverSongs/notes.md) - cites this paper as a chroma-statistical matching predecessor; Ellis and Poliner use beat-synchronous chroma and whole-song cross-correlation instead of CENS smoothing.
- [Chroma Binary Similarity and Local Alignment Applied to Cover Song Identification](../Serra_2008_ChromaBinarySimilarity/notes.md) - cites this paper as part of the chroma-sequence matching lineage, then uses high-resolution HPCP, OTI transposition, binary similarity, and local alignment for cover identification.
- [Large-Scale Cover Song Recognition Using the 2D Fourier Transform Magnitude](../Bertin-Mahieux_2012_Large-ScaleCoverSongRecognition/notes.md) - cites this paper as part of the chroma-feature matching lineage before fixed-length 2DFTM/PCA vectors for large-scale cover ranking.

### Conceptual Links (not citation-based)
- [Identifying 'Cover Songs' with Chroma Features and Dynamic Programming Beat Tracking](../Ellis_2007_IdentifyingCoverSongs/notes.md) - strong connection: both use chroma sequences to match different performances; Muller et al. smooth local chroma into CENS for short classical excerpts, while Ellis and Poliner align beat-synchronous chroma over whole cover songs and all key rotations.
- [Chroma Binary Similarity and Local Alignment Applied to Cover Song Identification](../Serra_2008_ChromaBinarySimilarity/notes.md) - strong connection: both rely on pitch-class/harmonic progression as performance-invariant evidence, but Serra et al. replace CENS sliding distance with high-resolution HPCP, OTI, and local dynamic-programming alignment for structurally changed covers.
- [The Cyclic Beat Spectrum: Tempo-Related Audio Features for Time-Scale Invariant Audio Identification](../Kurth_2006_CyclicBeatSpectrum/notes.md) - strong connection: CBS is explicitly positioned as a tempo/rhythm/meter complement to this paper's chroma/harmonic features for cases where harmonic progression is weak or time-scaled.
- [Large-Scale Cover Song Recognition Using the 2D Fourier Transform Magnitude](../Bertin-Mahieux_2012_Large-ScaleCoverSongRecognition/notes.md) - moderate connection: both compress chroma evidence into comparison-friendly statistics, but 2DFTM adds Fourier magnitude, median patch aggregation, and PCA for million-song vector ranking.
