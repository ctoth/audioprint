---
title: "Large-Scale Cover Song Recognition Using the 2D Fourier Transform Magnitude"
authors: "Thierry Bertin-Mahieux and Daniel P. W. Ellis"
year: 2012
venue: "13th International Society for Music Information Retrieval Conference"
doi_url: "https://doi.org/10.7916/D8Z60ZBV"
pages: "241-246"
source_pdf: "paper.pdf"
---

# Large-Scale Cover Song Recognition Using the 2D Fourier Transform Magnitude

## One-Sentence Summary

The paper represents each song as a compact fixed-length vector by transforming beat-synchronous chroma patches with the 2D Fourier transform magnitude, aggregating with medians, and applying PCA so million-track cover-song search can use Euclidean ranking instead of dynamic time warping *(p.241, p.244)*.

## Problem Addressed

Large-scale cover recognition needs item-to-item similarity that tolerates tempo, timing, key, and arrangement changes, but dynamic time warping and other alignment-heavy methods are too expensive for commercial-scale collections with around one million tracks *(p.241, p.242)*. Chroma patterns are useful for cover songs, but raw fixed-size chroma matrices are high-dimensional and compare poorly with ordinary metrics such as Euclidean distance, cosine distance, KL divergence, and Itakura-Saito divergence *(p.242)*.

## Key Contributions

- Proposes 2DFTM, the magnitude of the two-dimensional Fourier transform over beat-aligned chroma patches, as a cover-song feature that is more compatible with Euclidean distance *(p.241, p.242, p.243)*.
- Shows that discarding phase gives invariance to chroma-axis transposition and beat-axis skew/misalignment because small shifts primarily affect phase rather than magnitude *(p.242, p.243)*.
- Converts each track to a fixed-dimensional vector using patch-level 2DFTM, per-bin medians across patches, and PCA; this makes nearest-neighbor style ranking feasible at million-song scale *(p.244)*.
- Reports improved results over the authors' prior hashed chroma landmarks baseline on both 500 binary tasks and full million-song ranking, including mean AP of 0.02954 on 1M songs with 200 PCs *(p.245)*.
- Provides a concrete speed estimate: ranking all one million tracks for 1,726 test covers with 50-dimensional vectors in Python took 1h46m, around 3-4 seconds/query without optimization or parallelization *(p.245)*.

## Study Design

- **Type:** Algorithm benchmark / retrieval experiment *(p.244, p.245)*.
- **Population:** SecondHandSongs dataset matched to MSD; training set has 12,960 cover songs from 4,128 cliques; test set has 5,236 tracks in 726 cliques; the full ranking database is one million songs *(p.244, p.245)*.
- **Intervention(s):** Fixed-length 2DFTM feature vectors with PCA dimensions reported at full, 200, 50, 10, and 1 PCs *(p.244, p.245)*.
- **Comparator(s):** Random, pitch histogram, prior jcodes/jumpcodes method from Bertin-Mahieux and Ellis 2011, correlation, and a DTW-based method based on Serra et al. code for the 500-query comparison *(p.244, p.245)*.
- **Primary endpoint(s):** Accuracy on 500 binary tasks; average rank and mean average precision on training and 1M-song test runs *(p.245)*.
- **Secondary endpoint(s):** Query speed, number of retained principal components, and behavior on out-of-collection YouTube cover data *(p.245, p.246)*.

## Methodology

The feature source is Echo Nest/MSD beat-aligned chroma. Segment-level chromas and loudness are mapped to beats, chroma columns are normalized to maximum value 1, and a power-law expansion raises chroma values to emphasize strong bins over weak bins *(p.243, p.244)*. The authors then extract fixed-length chroma patches of 75 beats, compute a 2D Fourier transform magnitude for every patch, keep the per-bin median across all transformed patches for the song, center/rotate by PCA without variance normalization, and compare final vectors with Euclidean distance *(p.244)*.

## Key Equations / Statistical Models

The paper does not write a formal DFT equation, but it specifies the feature operator as the magnitude of the two-dimensional Fourier transform over beat-synchronous chroma patches:

$$
X_{2DFTM} = \left|\mathcal{F}_2(C_{patch})\right|
$$

Where \(C_{patch}\) is a beat-aligned chroma patch, \(\mathcal{F}_2\) is the two-dimensional Fourier transform over chroma-bin and beat-time axes, and phase is discarded to obtain invariance to chroma rotation and time-axis skew/misalignment *(p.242, p.243)*.

Per-song aggregation:

$$
s_j = \operatorname{median}_{p \in \text{patches(song)}} X_{2DFTM,p,j}
$$

Where \(s_j\) is the song-level value for Fourier-magnitude bin \(j\), and the median is taken within each bin across all transformed 75-beat patches of the song *(p.244)*.

PCA comparison vector:

$$
z = P_K(s - \mu)
$$

Where \(s\) is the aggregated 2DFTM vector, \(\mu\) is the PCA centering mean, \(P_K\) is the projection onto \(K\) retained principal components, and PCA is used only for centering and rotation, not normalization; Euclidean distance between \(z\) vectors is used for ranking *(p.244)*.

Pitch histogram baseline:

$$
h_c = \sum_t C_{c,t}
$$

Where \(h_c\) is the pitch-histogram energy for semitone \(c\) and \(C_{c,t}\) is beat-aligned chroma energy normalized over 12 semitones; the baseline is weak by itself but indicates how much additional structure the 2DFTM encodes in about 10 dimensions *(p.245)*.

## Parameters

| Name | Symbol | Units | Default | Range | Page | Notes |
|------|--------|-------|---------|-------|------|-------|
| Chroma dimensionality | - | bins | 12 | 12 semitone classes | 242, 243 | Echo Nest/MSD chroma input. |
| Chroma normalization | - | max value | 1 | - | 243 | Each chroma vector normalized so largest column value equals 1. |
| Power-law exponent | - | dimensionless | 1.96 | 0.25-3.0 tried | 244 | Chosen empirically to emphasize strong chroma bins. |
| Patch length | - | beats | 75 | 8-100 tried | 244 | 75-beat chroma patches were most useful in this setup. |
| Patch grid | - | dimensions | 12 x 75 | - | 244 | Produces 900 principal components before symmetry redundancy. |
| Redundant PCA components | - | components | 450 | - | 244 | Half of 900 components have zero variance because of 2DFTM symmetry. |
| Best tradeoff retained PCs | K | components | 50 | 1, 10, 50, 200, full reported | 244, 245 | Authors view 50 PCs as best accuracy/size/speed tradeoff. |
| PCA training songs | - | songs | 250,000 | - | 244 | Songs not identified as covers in SHS train or test. |
| SHSD training covers | - | songs | 12,960 | - | 244 | From 4,128 cliques. |
| SHSD test covers | - | tracks | 5,236 | - | 244 | From 726 cliques. |
| Binary tuning tasks | - | queries | 500 | - | 245 | Same 500 training queries as prior jcodes work. |
| Full-ranking test queries | - | covers | 1,726 | - | 245 | Reported for one-million-song rank timing. |
| Full database size | - | tracks | 1,000,000 | - | 241, 245 | Million Song Dataset scale. |
| YouTube search result count | - | results | about 35,900 | - | 241 | Figure 1 example for Lady Gaga covers. |
| 2DFTM visualization patch length | - | beats | 16 | - | 243 | Used only for the neighbor visualization in Figure 5. |

## Effect Sizes / Key Quantitative Results

| Outcome | Measure | Value | CI | p | Population/Context | Page |
|---------|---------|-------|----|---|--------------------|------|
| Random baseline | accuracy | 50.0% | - | - | 500 binary tasks | 245 |
| Pitch histogram | accuracy | 73.6% | - | - | 500 binary tasks | 245 |
| Correlation baseline | accuracy | 76.6% | - | - | 500 binary tasks | 245 |
| DTW baseline | accuracy | 80.0% | - | - | 500 binary tasks; about 10 ms/comparison, evaluated only on 500 queries | 245 |
| Jcodes 1 baseline | accuracy | 79.8% | - | - | 500 binary tasks | 245 |
| Jcodes 2 baseline | accuracy | 77.4% | - | - | 500 binary tasks | 245 |
| 2DFTM full | accuracy | 82.0% | - | - | 500 binary tasks | 245 |
| 2DFTM 200 PC | accuracy | 82.2% | - | - | 500 binary tasks | 245 |
| 2DFTM 50 PC | accuracy | 82.2% | - | - | 500 binary tasks | 245 |
| 2DFTM 10 PC | accuracy | 79.6% | - | - | 500 binary tasks | 245 |
| 2DFTM 1 PC | accuracy | 66.2% | - | - | 500 binary tasks | 245 |
| Pitch histogram training ranking | average rank / mean AP | 4,032.9 / 0.01851 | - | - | 12,960-song training set | 245 |
| 2DFTM full training ranking | average rank / mean AP | 3,096.7 / 0.08912 | - | - | 12,960-song training set | 245 |
| 2DFTM 200 PC training ranking | average rank / mean AP | 3,005.1 / 0.09475 | - | - | 12,960-song training set | 245 |
| 2DFTM 50 PC training ranking | average rank / mean AP | 2,930.8 / 0.07759 | - | - | 12,960-song training set | 245 |
| 2DFTM 10 PC training ranking | average rank / mean AP | 3,229.3 / 0.02649 | - | - | 12,960-song training set | 245 |
| 2DFTM 1 PC training ranking | average rank / mean AP | 4,499.1 / 0.00186 | - | - | 12,960-song training set | 245 |
| Random full ranking | average rank / mean AP | 500,000 / ~0.00001 | - | - | 1M songs | 245 |
| Pitch histogram full ranking | average rank / mean AP | 268,063 / 0.00162 | - | - | 1M songs | 245 |
| Jcodes 2 full ranking | average rank / mean AP | 308,370 / 0.00213 | - | - | 1M songs | 245 |
| 2DFTM 200 PC full ranking | average rank / mean AP | 180,304 / 0.02954 | - | - | 1M songs | 245 |
| 2DFTM 50 PC full ranking | average rank / mean AP | 173,117 / 0.01999 | - | - | 1M songs | 245 |
| 2DFTM 10 PC full ranking | average rank / mean AP | 190,023 / 0.00294 | - | - | 1M songs | 245 |
| 2DFTM 1 PC full ranking | average rank / mean AP | 289,853 / 0.00003 | - | - | 1M songs | 245 |
| First returned known cover | count | 112 queries | - | - | 50-PC system; first result is a known cover | 245 |
| Ranking runtime | time | 1h46m total; ~3-4 s/query | - | - | 50-D vectors; 1,726 covers vs 1M tracks in Python without optimization/parallelism | 245 |
| Speedup vs DTW estimate | ratio | ~2,500x | - | - | Compared to 2.7-hour DTW estimate per query | 245 |
| YouTube out-of-collection example | rank | 9 | - | - | Ella Fitzgerald and Louis Armstrong "Summertime" query found SHS cover at rank 9 | 245, 246 |

## Methods & Implementation Details

- Desired feature properties are: simple metric comparison such as Euclidean distance, compact low-dimensional vectors, robustness to semitone rotations/key transposition, and robustness to different pattern offsets/time alignments *(p.242)*.
- The method takes 2DFTM of chroma patches because Fourier magnitude ignores phase; phase carries shifts in pitch/time axes, while magnitude preserves periodic pattern energy useful for comparison *(p.242, p.243)*.
- For visualization, FFT bins are shifted so the origin/low-frequency values appear in the center of the image; the paper names MATLAB `fftshift` and Python/SciPy `fftpack.fftshift` as the relevant operation *(p.243)*.
- Figure 4's example shows dark Fourier columns at -9 and +9, interpreted as a repetitive chroma pattern with period around 9 beats *(p.243)*.
- The method resembles prior 2D autocorrelation/Fourier approaches, but it simplifies for large scale by using beat-aligned chromagrams, aggregating each track into one pattern, and using PCA as the main comparison/generalization step instead of LSH over many patches *(p.243, p.244)*.
- The six implementation steps are: obtain chroma from MSD, resample onto beat grid, apply power-law expansion, extract FFT patches and keep magnitude, take the median, and apply PCA *(p.244)*.
- Step 1 can use MSD-provided code or Echo Nest API if starting from audio; beat estimation is provided in MSD, so beat-grid resampling is mostly linear scaling *(p.244)*.
- The third step's exponent was empirically selected; the authors tried powers between 0.25 and 3.0 and chose 1.96 for the 500-train-cover task *(p.244)*.
- The fourth step takes the 2DFTM for every 75-beat chroma patch; the fifth step computes a median within each Fourier bin across transformed patches, making one aggregate song vector *(p.244)*.
- PCA is computed on 250K songs not identified as covers and is done without normalization: data are centered and rotated, not whitened/scaled by variance *(p.244)*.
- The number of PCs is a speed/size/accuracy tradeoff; the authors consider 50 PCs the best tradeoff even though 200 PCs has higher mean AP on full ranking *(p.244, p.245)*.
- DTW comparison is treated as a sanity check because the borrowed code likely underperforms the full system from Serra et al.; it still costs around 10 ms per comparison, implying about 2.7 hours for one million tracks per query *(p.244, p.245)*.
- Pitch histogram sums energy across the 12 semitone bins; it is not strong enough alone but shows that the 2DFTM encodes substantially more information in a low-dimensional feature *(p.245)*.
- Full-scale evaluation ranks by distance to all million tracks and reports meanAP because average rank can hide differences near the top of the ranking; commercial usefulness depends on bringing covers into the first few hundred or thousand results *(p.245)*.
- The authors propose a second slower step over the top \(k\) results, with \(k\) perhaps 1K or 10K, analogous to progressive refinement in Yu et al.; a good candidate second step would be the full Serra et al. DTW/local-alignment system *(p.245)*.

## Figures of Interest

- **Figure 1 (p.241):** YouTube search for Lady Gaga covers; motivates cover discovery outside metadata-curated collections.
- **Figure 2 (p.243):** Pipeline from segment chroma/loudness to beat-aligned chroma and contrast-raised chroma.
- **Figure 3 (p.243):** Toy images and their 2DFTMs; explains Fourier points as sinusoidal grids and low-frequency centered visualization.
- **Figure 4 (p.243):** 2DFTM of a beat-synchronous chroma patch; illustrates frequency-domain representation and a roughly 9-beat periodic pattern.
- **Figure 5 (p.244):** Nearest neighbors of a chroma patch under 2DFTM; shows time-shifted square-wave-like patterns remain close.
- **Figure 6 (p.245):** Recall curves for 50 PC, 200 PC, pitch histogram, and jcodes on the full million songs; 50 PC is visually best near the upper-left despite 200 PC's higher meanAP in the table.

## Results Summary

On 500 binary tasks, the 2DFTM systems with full, 200-PC, and 50-PC vectors score about 82%, beating random, pitch histograms, correlation, DTW, and both jcodes baselines in Table 1 *(p.245)*. On the 12,960-song training set, 200 PCs gives the best meanAP at 0.09475, while 50 PCs has the best average rank at 2,930.8 among the reported 2DFTM variants *(p.245)*. On one million songs, 2DFTM 200 PC produces the highest meanAP, 0.02954, while 2DFTM 50 PC produces the best average rank, 173,117; both are far better than pitch histogram and jcodes 2 for large-scale ranking *(p.245)*. Runtime with 50-dimensional vectors is practical enough for experimentation: 1h46m for 1,726 queries against one million tracks in pure Python, about 3-4 seconds/query, without optimization or parallelism *(p.245)*.

## Limitations

- MeanAP is still only 3.0% on the largest setting, so the representation is a first-stage ranker rather than a finished cover-recognition product *(p.241, p.245)*.
- Direct 2DFTM over beat-chroma features depends on consistent beat tracking; out-of-collection audio queries are challenging because the pipeline requires Echo Nest/MSD-compatible feature formatting *(p.245)*.
- Parameter choices are empirical, and the paper does not list all tried settings due to space; only the useful chosen values and some tried ranges are reported *(p.244)*.
- The DTW comparator is not a full faithful reproduction of Serra et al.'s strongest setup, so 500-query accuracy comparisons should be read cautiously *(p.244, p.245)*.
- PCA dimensionality involves a tradeoff: 200 PCs improves full meanAP, while 50 PCs is smaller and gives better average rank/recall-curve behavior near the top *(p.244, p.245)*.
- The method compresses each track into an aggregate vector, so it discards local arrangement detail that a second-stage alignment method could exploit *(p.243, p.245)*.

## Arguments Against Prior Work

- Raw chroma patches compared by common metrics are high-dimensional and unsatisfactory for cover recognition, motivating a transformed representation *(p.242)*.
- Dynamic time warping is too expensive at million-track scale; a 10 ms/comparison implementation would take about 2.7 hours for a single query over MSD *(p.244, p.245)*.
- The authors' prior jcodes system provided the first SHS result but performed worse than the 2DFTM representation on full-ranking average rank and meanAP *(p.242, p.245)*.
- Prior Fourier/autocorrelation methods used many overlapping patches or LSH and were tested on hundreds/thousands of examples; this paper aggregates one vector per track for larger-scale ranking *(p.243, p.244)*.

## Design Rationale

- Fourier magnitude is chosen because it removes phase, making the representation insensitive to key rotation and time-offset/skew while retaining periodic chroma structure *(p.242, p.243)*.
- Beat-synchronous chroma is chosen because it normalizes tempo enough to make fixed-beat patches comparable across covers *(p.242, p.243)*.
- Power-law expansion is used to boost strong chroma bins relative to weak bins, making dominant harmonic patterns stand out before the Fourier transform *(p.243, p.244)*.
- Median aggregation is selected over average aggregation in empirical tuning, likely to make the song-level vector robust to outlier patches and arrangement-specific sections *(p.244)*.
- PCA is used for compactness and improved comparison; the authors avoid normalization/whitening and simply center and rotate, preserving distance behavior in the retained components *(p.244)*.
- A second-stage reranker over top 1K-10K candidates is recommended because the first-stage vector search can reduce the candidate set enough to make slower but stronger algorithms feasible *(p.245)*.

## Testable Properties

- A correct feature extractor should produce 12 x 75 chroma patches before Fourier transformation for the reported default system *(p.244)*.
- Raising chroma values to exponent 1.96 should be supported, with experimentation over roughly 0.25-3.0 if retuning *(p.244)*.
- PCA training should exclude songs identified as covers in SHS train or test and use around 250K non-cover songs in the paper's setup *(p.244)*.
- PCA should center and rotate vectors without variance normalization/whitening *(p.244)*.
- With 50 PCs, the system should rank one million tracks for 1,726 queries in about 1h46m in unoptimized Python on the authors' hardware, or faster on modern optimized code *(p.245)*.
- On the paper's 500 binary tasks, 50-PC and 200-PC 2DFTM should both score around 82.2% accuracy; large deviations suggest preprocessing mismatch *(p.245)*.
- On the full million-song setting, 2DFTM 50 PC should beat jcodes 2 in average rank and meanAP, with reported values 173,117 and 0.01999 versus 308,370 and 0.00213 *(p.245)*.

## Relevance to Project

This paper is highly relevant to audioprint as a compact cover-song retrieval baseline. It provides a concrete implementation path from beat-synchronous chroma to fixed-length vectors, supports ordinary vector ranking, and offers measured guidance for a two-stage system where 2DFTM narrows candidates before a slower alignment verifier.

## Open Questions

- [ ] Does modern chroma/CQT extraction plus modern beat tracking improve the 2DFTM representation relative to Echo Nest/MSD features?
- [ ] Would whitening or metric learning improve PCA-space distances, despite the paper's choice to avoid normalization?
- [ ] How should patch extraction handle short songs with fewer than 75 reliable beats?
- [ ] Can ANN vector search preserve the paper's top-k behavior while reducing full-database ranking time?
- [ ] Does Figure 6's near-top advantage for 50 PCs remain if evaluated with current datasets and duplicate filtering?

## Related Work Worth Reading

- Bertin-Mahieux and Ellis 2011 for the hashed chroma landmark baseline this paper improves.
- Serra et al. 2008 for the likely second-stage DTW/local-alignment verifier.
- Marolt 2008 and Jensen et al. 2008 for related Fourier/autocorrelation representations.
- Yu et al. 2009 for progressive large-scale refinement over top-k candidates.

## Collection Cross-References

### Already in Collection
- [Large-Scale Cover Song Recognition Using Hashed Chroma Landmarks](../Bertin-Mahieux_2011_HashedChromaLandmarks/notes.md) — cited as the authors' prior large-scale hashed chroma landmark / jcodes system and direct baseline for Table 1 and Table 3.
- [Identifying 'Cover Songs' with Chroma Features and Dynamic Programming Beat Tracking](../Ellis_2007_IdentifyingCoverSongs/notes.md) — cited as an earlier chroma + dynamic-programming beat-tracking cover-recognition approach.
- [Chroma Binary Similarity and Local Alignment Applied to Cover Song Identification](../Serra_2008_ChromaBinarySimilarity/notes.md) — cited through the DTW/local-alignment comparison; this paper treats it as likely stronger but too slow for direct million-song ranking.
- [Audio Matching via Chroma-Based Statistical Features](../Muller_2005_AudioMatchingChroma/notes.md) — cited as chroma-based audio matching lineage, providing a statistical chroma-feature alternative to direct cover ranking.
- [An Industrial-Strength Audio Search Algorithm](../Wang_2003_IndustrialStrengthAudioSearch/notes.md) — cited as an industrial audio fingerprinting reference, useful contrast because 2DFTM targets alternate performances rather than exact noisy recordings.

### New Leads (Not Yet in Collection)
- Marolt (2008) — "A mid-level representation for melody-based retrieval in audio collections" — closest prior Fourier/melody representation cited by the authors.
- Jensen, Christensen, and Jensen (2008) — "A chroma-based tempo-insensitive distance measure for cover song identification using the 2d autocorrelation function" — closely related autocorrelation/Fourier-style representation.
- Yu et al. (2009) — "Local summarization and multi-level LSH for retrieving multi-variant audio tracks" — relevant for progressive large-scale refinement over top-k candidates.
- Tzanetakis, Ermolinskyi, and Cook (2003) — "Pitch histograms in audio and symbolic music information retrieval" — source for the pitch-histogram baseline family.
- Jehan (2005) — "Creating music by listening" — source for Echo Nest feature extraction details.

### Supersedes or Recontextualizes
- [Large-Scale Cover Song Recognition Using Hashed Chroma Landmarks](../Bertin-Mahieux_2011_HashedChromaLandmarks/notes.md) — recontextualizes the 2011 jumpcode system as a scalable first attempt whose full-million meanAP and average-rank results are substantially improved by 2DFTM vector ranking.

### Cited By (in Collection)
- (none found)

### Conceptual Links (not citation-based)
- [Chroma Binary Similarity and Local Alignment Applied to Cover Song Identification](../Serra_2008_ChromaBinarySimilarity/notes.md) — strong connection: Serra et al. provide the alignment-heavy verifier that this paper says is too slow for direct million-song search but plausible as a second-stage reranker over top 1K-10K 2DFTM candidates.
- [Audio Matching via Chroma-Based Statistical Features](../Muller_2005_AudioMatchingChroma/notes.md) — moderate connection: both aggregate chroma statistics into comparison-friendly representations; this paper uses Fourier magnitude and PCA to make a single scalable cover-search vector per song.
- [SIFT-based local spectrogram image descriptor: a novel feature for robust music identification](../Zhang_2015_SIFT-basedLocalSpectrogramImage/notes.md) — moderate connection: both import image-domain transforms/descriptors into music retrieval, but 2DFTM targets cover-song vector ranking while SIFT spectrogram descriptors target robust music identification under pitch/time modifications.
