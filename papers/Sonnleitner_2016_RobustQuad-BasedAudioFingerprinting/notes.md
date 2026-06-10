---
title: "Robust Quad-Based Audio Fingerprinting"
authors: "Reinhard Sonnleitner, Gerhard Widmer"
year: 2016
venue: "IEEE/ACM Transactions on Audio, Speech, and Language Processing"
doi_url: "https://doi.org/10.1109/TASLP.2015.2509248"
pages: 14
---

# Robust Quad-Based Audio Fingerprinting

## Extraction Provenance
Read from local page images `pngs/page-000.png` through `pngs/page-013.png` on 2026-06-10. No PDF text extraction was used as the basis for these notes. Pages 4, 7, 8, 9, 11, and 13 were re-rendered from the same PDF with alpha removed because the initial PNGs were visually dark.

## One-Sentence Summary
This paper builds an audio identification method around four-point geometric hashes ("quads") of STFT spectral peaks, using fixed-radius near-neighbor search plus sequence verification to identify 20 s queries under large speed, tempo, pitch, noise, and codec distortions in a 100,000-song database. *(p.1-p.13)*

## Problem Addressed
Large-scale fingerprinting needs compact reference structures and efficient lookup while remaining robust to simultaneous time and frequency scale distortions. Prior methods either require exhaustive candidate search, use small databases, handle only moderate scale changes, or rely on quantized hashes that alias when spectral peaks move between bins. *(p.1-p.3, p.12-p.13)*

## Key Contributions
- Adapts blind-astronomy "quads" to audio spectrogram peak constellations, producing compact geometric hashes that are invariant to translation and non-isotropic scaling in time/frequency. *(p.1, p.3-p.5)*
- Stores reference peaks, quad records, file metadata, and a spatial search tree so query hashes can be retrieved by exact fixed-radius near-neighbor search in continuous four-dimensional hash space. *(p.5-p.6)*
- Uses a multi-stage identification pipeline: candidate lookup, candidate filtering, sequence estimation by file ID, and match verification using nearby peak alignment. *(p.6-p.8)*
- Demonstrates performance on 100,011 full-length songs, about 6,899 hours of audio, and roughly 450,000 distorted queries. *(p.1-p.2, p.6, p.13)*

## Methodology
Audio is downmixed to one-channel mono and sampled at 16 kHz in the method description. The STFT magnitude spectrogram is computed using a Hann window of 2048 samples, 128 ms, and a hop size of 64 samples, 4 ms, with phases discarded. Spectral peaks are local maxima in STFT magnitude space, represented as `P = (P_x, P_y)`, where `P_x` is STFT frame index and `P_y` is frequency bin index. *(p.3)*

Peak extraction applies a max filter and min filter as two-dimensional sliding windows. Max-filter-equal coordinates become candidate peaks, but uniform regions such as silence can create many equal maxima; a 3 x 3 min filter removes points that are both maxima and minima. Remaining equal-magnitude groups are cleaned by sorting by magnitude and retaining only the first peak in time/frequency within the current max-filter window. Peaks then receive parabolic interpolation over a 3 x 3 neighborhood; interpolated values outside the neighborhood are discarded and the original non-interpolated value is kept. *(p.3)*

A valid quad consists of four spectral peaks `A, B, C, D`. `A` and `B` define an axis-parallel rectangle in time-frequency space; `C` and `D` must reside in that rectangle. For each root point `A`, a grouping region of width `r` spans `r` STFT frames from `r_start` to `r_end`, centered at `c` STFT frames from `A` and positioned to the right of `A`. All peaks in the region are tested as combinations of `B, C, D`, and all valid quads are generated. To limit cardinality, strong quads are picked by creating valid quads for each root `A`, binning by the root time value, and selecting strongest quads by peak magnitudes until reaching the target `q` quads per second. *(p.3-p.4)*

Query quad extraction is parameterized differently from reference extraction. To detect time and pitch distortions up to tolerances `epsilon_t` and `epsilon_p`, query peaks are extracted at higher density by smaller max-filter sizes, and the query grouping region is expanded/shaped to compensate for relative peak movement under scale change. *(p.4-p.5)*

## Key Equations / Statistical Models

$$
P = (P_x, P_y)
$$

Where `P_x` is the peak's time position, the STFT frame index, and `P_y` is the peak's frequency, the STFT frequency-bin index. *(p.3)*

$$
A_y < B_y
$$

$$
A_x < C_x \leq D_x \leq B_x
$$

$$
A_y < C_y, D_y \leq B_y
$$

These constraints define valid quads: `C` and `D` must lie in the axis-parallel rectangle spanned by root point `A` and point `B`. *(p.3)*

$$
m_w^{query} = \frac{m_w^{ref}}{1 + \epsilon_t}
$$

Where `m_w` is the width of the max filter. Query extraction uses a smaller temporal filter width than reference extraction so speed/tempo-increased queries still produce relevant peaks. *(p.4)*

$$
m_h^{query} = m_h^{ref} \cdot (1 - \epsilon_p)
$$

Where `m_h` is max-filter height. Query extraction uses a smaller frequency filter height under pitch-scale tolerance. *(p.4)*

$$
r_{start}^{query} = \frac{r_{start}^{ref}}{1 + \epsilon_t}
$$

$$
r_{end}^{query} = \frac{r_{end}^{ref}}{1 - \epsilon_t}
$$

$$
c^{query} = \frac{r_{start}^{query} + r_{end}^{query}}{2}
$$

These compute query grouping-region borders and center from time-scale tolerance. *(p.4)*

$$
C'^{ref}_{x,min} = D'^{ref}_{x,min} = \frac{c^{ref} - r^{ref}/2}{c^{ref} + r^{ref}/2}
$$

This relevant-subspace bound allows discarding query quads whose `C'_x` is too small to have an equivalent reference quad within the fixed-radius search. *(p.5)*

$$
\frac{A_y^{query}}{A_y^{cand}} \geq \frac{1}{1 + \epsilon_p}
$$

$$
\frac{A_y^{query}}{A_y^{cand}} \leq \frac{1}{1 - \epsilon_p}
$$

First candidate filter: coarse pitch coherence between the query root and candidate reference root. *(p.7)*

$$
s_{time} = \frac{B_x^{query} - A_x^{query}}{B_x^{ref} - A_x^{ref}}
$$

$$
s_{freq} = \frac{B_y^{query} - A_y^{query}}{B_y^{ref} - A_y^{ref}}
$$

Candidate transform estimates for time and frequency scale. *(p.7)*

$$
s_{pitch} \geq \frac{1}{1 + \epsilon_p} \wedge s_{pitch} \leq \frac{1}{1 - \epsilon_p}
$$

$$
s_{time} \geq \frac{1}{1 + \epsilon_t} \wedge s_{time} \leq \frac{1}{1 - \epsilon_t}
$$

Second candidate filter: accept only candidates whose estimated pitch and time scale fall within tolerance bounds. *(p.7)*

$$
\left| A_p^{query} - A_p^{ref} s_{freq} \right| \leq \epsilon_{pfine}
$$

Fine pitch coherence filter; the paper empirically sets `epsilon_pfine = 1.8`. *(p.7)*

$$
P^{query} = A^{query} + off
$$

$$
off = (P^{ref} - A^{ref}) \cdot s
$$

Verification mapping from a nearby reference peak into expected query space, using the candidate's scale transformation `s`. *(p.8)*

$$
Accuracy = \frac{tp}{tp + fp + fn} = \frac{tp}{N}
$$

Recognition accuracy for experiments where all query references are present in the reference database. *(p.10)*

$$
Precision = \frac{tp}{tp + fp}
$$

Precision, where high precision means low false positives. *(p.10)*

$$
Specificity = \frac{tn}{tn + fp}
$$

Specificity for queries not present in the reference database. *(p.10)*

## Parameters

| Name | Symbol | Units | Default | Range | Page | Notes |
|------|--------|-------|---------|-------|------|-------|
| Input sampling rate | - | Hz | 16000 | fixed method | 3 | Audio downmixed to mono. |
| STFT window | - | samples / ms | 2048 / 128 | fixed method | 3 | Hann window; phases discarded. |
| STFT hop | - | samples / ms | 64 / 4 | fixed method | 3 | Previous work later compared with 32 samples at 8 kHz. |
| Peak record size | - | bytes | 8 | fixed | 6 | Two single-precision floats per peak. |
| Reference max-filter width | `m_w^ref` | STFT frames | 151 | fixed experiment | 6 | Reference peak extraction. |
| Reference max-filter height | `m_h^ref` | frequency bins | 75 | fixed experiment | 6 | Reference peak extraction. |
| Min-filter size | - | bins/frames | 3 x 3 | fixed | 3, 6 | Removes uniform regions. |
| Reference grouping center | `c^ref` | seconds | 1.3 | fixed experiment | 6 | Distance from root point `A`. |
| Reference grouping width | `r^ref` | seconds | 0.8 | fixed experiment | 6 | Quad grouping window width. |
| Reference quad cap | `q` | quads/s | 9 | fixed reference | 6 | Maximum reference quads per second. |
| Reference songs | - | songs | 100,011 | fixed database | 6 | Total duration 6,899 hours. |
| Average song duration | - | seconds | 248.33 | fixed database | 6 | Derived from collection. |
| Audio storage size | - | GB | 550.4 | fixed database | 6 | Indexed audio files. |
| Extracted peaks | - | peaks | 216,429,829 | fixed database | 6 | Stored in peakfile. |
| Peakfile size | - | GB | 1.65 | fixed database | 6 | Reference peaks only. |
| Reference quads | - | quads | 209,855,025 | fixed database | 6 | Stored in refrecords. |
| Refrecords size | - | GB | 7.2 | fixed database | 6 | Largest structure. |
| Search tree size | - | MB | 1068 | fixed database | 6 | Nodes of search tree. |
| File index size | - | MB | 6.7 | fixed database | 6 | Maps file IDs to metadata/ranges. |
| Total reference database size | - | GB | 9.85 | fixed database | 6 | About 1.8% of audio collection size. |
| Reference DB construction time | - | hours | 24.8 | fixed database | 6 | Python implementation, 7 of 8 logical cores, Intel i7-4770 3.4 GHz. |
| Query scale tolerance | `epsilon_q`, `epsilon_t` | proportion | 0.31 | fixed experiments | 9 | Experiments use 31% tolerance. |
| Query max-filter height | - | frequency bins | 51 | fixed experiments | 9 | Query peak extraction. |
| Query max-filter width | - | frames | 113 | fixed experiments | 9 | Query peak extraction. |
| Near-neighbor radius | `epsilon_L` | hash-space radius | 0.01 | fixed experiments | 9 | Range query radius. |
| Sequence match threshold | `t_s` | matches | 4 | fixed experiments | 9 | Minimum matches in a sequence. |
| Verification score threshold | - | score | 0.53 | fixed experiments | 9 | Average verification score threshold. |
| Verification time span | - | seconds | +/-1.8 | fixed experiments | 9 | Reference peaks around candidate root point. |
| Verification alignment height | - | frequency bins | 12 | fixed experiments | 9 | Rectangular region height. |
| Verification alignment width | - | frames | 18 | fixed experiments | 9 | 0.072 s at 4 ms hop. |
| Query duration | `l` | seconds | 20 | 2.5-20 in Table I | 9, 11 | Main experiments use 20 s snippets. |
| QPS test range | `q` | quads/s | 1500 | 250-2500 | 11 | Query quads per second, steps of 250. |
| Scale distortion range | - | percent | - | 70-130 | 11 | Speed, tempo, and pitch in 5 percentage-point steps. |
| Noise SNR range | - | dB | - | -10 to +50 | 12 | Steps of 5 dB. |

## Effect Sizes / Key Quantitative Results

| Outcome | Measure | Value | CI | p | Population/Context | Page |
|---------|---------|-------|----|---|--------------------|------|
| Reference database footprint | Size/audio ratio | 1.8% | - | - | 9.85 GB structures for 550.4 GB audio. | 6 |
| Relevant subspace rejection | Rejected possible quads | 44.7% | - | - | Averaged over 11,700 queries. | 5 |
| Jamendo specificity | Specificity | 0.9617 | - | - | 18,229 query files not expected in reference DB. | 11 |
| Non-free specificity | Specificity | 0.9726 | - | - | 50,000 query files from unavailable collection. | 11 |
| Effects: bandpass | Precision / accuracy | 0.997 / 0.993 | - | - | No scale modification. | 11 |
| Effects: chorus | Precision / accuracy | 0.986 / 0.687 | - | - | No scale modification. | 11 |
| Effects: echo | Precision / accuracy | 0.993 / 0.980 | - | - | No scale modification. | 11 |
| Effects: flanger | Precision / accuracy | 0.984 / 0.827 | - | - | No scale modification. | 11 |
| Effects: GSM | Precision / accuracy | 0.978 / 0.440 | - | - | No scale modification. | 11 |
| Effects: tremolo | Precision / accuracy | 0.990 / 0.977 | - | - | No scale modification. | 11 |
| Runtime, 20 s query | Mean / median | 1.69 s / 1.65 s | - | - | `qps = 1500`, Table I. | 11 |
| Runtime, 2.5 s query | Mean / median | 0.19 s / 0.16 s | - | - | `qps = 1500`, Table I. | 11 |
| Throughput, 7 workers | Queries/minute | 213 | - | - | 20 s queries, dedicated fingerprinting machine. | 12 |
| Throughput, 1 worker | Queries/minute | 280 | - | - | 15 s queries, single worker. | 12 |
| Stable noise performance | Accuracy/precision | high down to +15 dB SNR | - | - | Scale transforms with white noise. | 12 |

## Methods & Implementation Details
- Quads are stored as compact records containing root peak `A`, quad span `S`, quad hash `C',D'`, and file ID. `S_x = B_x - A_x`, and `S_y = B_y - A_y`; points `C,D` are omitted after hash construction. *(p.6)*
- Each quad record stores four float32 values plus an unsigned int32 file ID, totaling 36 bytes. The paper suggests compression to 24 bytes using scaled floating-point representation and unsigned short16 values because hash values lie in `[0,1]`. *(p.6)*
- The file index maps each reference audio file to a unique file ID and stores the number of extracted peaks and quads plus metadata; it also locates a file's record range in the peakfile. *(p.6)*
- The search tree performs fixed-radius near-neighbor search over quad hashes using a shallow bounding-volume hierarchy with memory-bounded construction. *(p.6)*
- Candidate filtering has three filters: coarse pitch coherence, transform tolerance bounds from candidate orientation, and fine pitch coherence using `epsilon_pfine = 1.8`. *(p.7)*
- Sequence estimation groups remaining candidates by file ID, sorts by match count descending, processes each file ID with a histogram method similar to Shazam, scales query time by the estimated time scale, removes variance-based outliers, and verifies only sequences above threshold `t_s`. *(p.7)*
- Match verification maps nearby reference peaks into query space with estimated scale transform and counts how many expected peaks align in local rectangular regions. It requires only a percentage `t_min` of nearby reference peaks, not all peaks, because added distractors and missing dropouts are expected under noise and distortion. *(p.7-p.8)*
- Verified candidates are associated with verification score `v/N`, recovered scale transform `s`, reference file ID, query position in the reference track, and associated time/frequency scale modification. *(p.8)*
- Early exit is possible because file IDs are sorted by candidate count; once the next file ID has fewer candidates than the current best verified sequence has verified matches, no later file can beat it. *(p.8-p.9)*
- The experiments use a preliminary parallel Python implementation with seven worker processes and one master; peak extractor and search tree are C extensions. *(p.9)*

## Figures of Interest
- **Fig. 1 (p.5):** Reference quad grouping and query grouping with tempo 130% and 70%; illustrates why query grouping width is scaled by Equations 4 rather than directly by tolerance bounds.
- **Fig. 2 (p.5):** Valid quad and hash: `A` maps to `(0,0)`, `B` maps to `(1,1)`, and hash is `C',D'`.
- **Fig. 3 (p.8):** Verification for a 120% pitch query; shows reference peaks, query peaks, expected mapped locations, and rectangular alignment tolerances.
- **Fig. 4 (p.9):** Most queries only need a small fraction of candidate file IDs processed; weak matches and false negatives require processing all candidates.
- **Fig. 5 (p.10):** Precision and accuracy for speed, tempo, and pitch modifications from 70% to 130%; precision stays near perfect while accuracy decreases at extremes.
- **Fig. 6 (p.10):** QPS and SNR sensitivity; lowering query quads per second hurts severe transformations, and noise performance remains high until around +15 dB SNR.
- **Fig. 7 (p.12):** Runtime share by decoding, peak extraction, quad extraction, tree lookup/filtering, and verification; tree lookup dominates median runtime.

## Results Summary
The method maintains high precision under broad scale distortions, with accuracy decreasing as speed, tempo, or pitch deviates farther from 100%. Query duration strongly affects performance: 20 s queries have high accuracy under scale changes, while 2.5 s queries degrade sharply. Increasing query quads per second improves robustness but increases runtime; at `qps = 1500`, 20 s queries average 1.69 s and median 1.65 s. Effects experiments show high accuracy and precision for bandpass, echo, and tremolo, but chorus, flanger, and especially GSM reduce accuracy. Noise experiments remain stable down to roughly +15 dB SNR. *(p.10-p.12)*

## Limitations
- The system is robust to scale changes but not truly invariant: spectral peaks and their locations are themselves not invariant to scale changes or digital artifacts. *(p.13)*
- Larger transform tolerances increase runtime because query peak density rises, grouping windows grow, more query quads are generated before strong-quad selection, fewer candidates are rejected early, and more candidates reach verification. *(p.13)*
- Under severe scale changes, relevant peaks may leave observable regions of query audio, which is a general limitation of severe signal scale modification. *(p.13)*
- Chorus and GSM distortions remain challenging, especially for accuracy. *(p.11-p.12)*
- Specificity experiments are complicated by duplicate/version metadata problems, causing likely duplicates to be counted as false positives. *(p.11)*
- The method was evaluated with a preliminary parallel Python implementation; some runtime conclusions depend on implementation choices. *(p.9, p.12)*

## Arguments Against Prior Work
- Exhaustive candidate lookup and rescaling in prior systems prevent efficient use with large reference collections. *(p.2-p.3)*
- SIFT/LSH-style methods show strong robustness, but were evaluated on a much smaller equivalent collection and may not preserve nearest-neighbor effectiveness at very large scale. *(p.2, p.12)*
- Panako has efficient data structures and large-database evaluation, but lower robustness to severe scale changes. *(p.2, p.12)*
- Quantized key/value hash systems are vulnerable to aliasing when peaks migrate to neighboring bins; this can cause false negatives even for unmodified audio. *(p.12)*
- Triples have lower discriminability than quadruples and therefore produce much larger candidate sets that need filtering and verification. *(p.13)*

## Design Rationale
- Use continuous four-dimensional hash space and fixed-radius near-neighbor search rather than quantized hash keys to reduce aliasing sensitivity while allowing `epsilon_L` to tune robustness. *(p.13)*
- Use quads rather than triples because four points are more discriminative and reduce retrieved candidate counts. *(p.13)*
- Generate strong quads by magnitude and bin by root time to get an almost uniform distribution over time. *(p.4)*
- Parameterize query extraction differently from reference extraction so query peak density and grouping region geometry account for the possible effects of scale distortion. *(p.4-p.5)*
- Keep peaks separate in the peakfile instead of peak trees used in prior work, reducing reference-data disk requirements by more than 50%. *(p.7)*
- Perform sequence estimation before verification to reduce computational cost and allow early exit. *(p.9, p.12)*

## Testable Properties
- Reference extraction with the reported parameters should create about 216.4 million peaks and 209.9 million quads from 100,011 songs. *(p.6)*
- The uncompressed reference structures should be about 9.85 GB, roughly 1.8% of a 550.4 GB audio collection. *(p.6)*
- Fixed-radius search should reject query quads outside the relevant subspace before strong-quad selection; the paper reports 44.7% rejected possible quads on average. *(p.5)*
- Candidate filtering should enforce coarse pitch ratio, time/frequency transform bounds, and fine pitch coherence before sequence estimation. *(p.7)*
- A match sequence must contain at least `t_s = 4` matches and cover at least 15% of the query snippet length before reporting a match. *(p.8-p.9)*
- Verification should accept a mapped nearby reference peak if the query contains a peak in the rectangular alignment region of height 12 frequency bins and width 18 frames under experimental parameters. *(p.8-p.9)*
- At `qps = 1500`, 20 s query runtime should be around 1.69 s mean and 1.65 s median under the reported implementation. *(p.11-p.12)*

## Relevance to Project
This paper is a direct implementation blueprint for a robust audio fingerprinting backend that needs to tolerate speed, tempo, pitch, noise, and codec distortions at collection scale. Compared with Panako, it suggests a more discriminative quad hash, continuous near-neighbor lookup, explicit candidate filtering, and verification against nearby peaks as practical paths to high precision on large libraries.

## Open Questions
- [ ] Whether a modern vector index or k-d tree can replace the paper's custom shallow bounding-volume hierarchy without losing fixed-radius behavior. *(p.6)*
- [ ] How sensitive project data is to the selected `epsilon_L`, `epsilon_t`, `epsilon_p`, `qps`, and verification thresholds. *(p.9-p.13)*
- [ ] Whether query-time runtime is acceptable for interactive workflows when using high `qps` and large transform tolerances. *(p.13)*
- [ ] Whether audio-domain duplicates/versioning need an explicit metadata layer so near-duplicate songs are not counted as false positives. *(p.11)*
- [ ] How quads compare to learned embeddings for noisy, compressed, or chorus-heavy material while preserving explainable offset/scale recovery.

## Related Work Worth Reading
- Lang et al. (2010), Astrometry.net, for the original quad hashing model adapted from blind astronomy. *(p.13)*
- Wang (2003), Shazam, for industrial-strength histogram-based audio search. *(p.13)*
- Panako (Six and Leman, 2014), for the triplet Constant-Q predecessor and direct comparison point. *(p.13)*
- Zhang et al. (2015), SIFT-based local spectrogram image descriptor, for robust but less clearly scalable alternatives. *(p.13)* -> NOW IN COLLECTION: [SIFT-based local spectrogram image descriptor: a novel feature for robust music identification](../Zhang_2015_SIFT-basedLocalSpectrogramImage/notes.md)

## Collection Cross-References

### Already in Collection
- [An Industrial-Strength Audio Search Algorithm](../Wang_2003_IndustrialStrengthAudioSearch/notes.md) - cited for Shazam-style industrial audio search and histogram sequence matching inspiration.
- [Panako - A Scalable Acoustic Fingerprinting System Handling Time-Scale and Pitch Modification](../Six_2014_PanakoScalableAcousticFingerprinting/notes.md) - cited as the scalable Constant-Q/triplet predecessor that this paper compares against and recontextualizes.

### New Leads (Not Yet in Collection)
- Lang et al. (2010) - "Astrometry.net: Blind astrometric calibration of arbitrary astronomical images" - source of the geometric quad hashing model.
- Malekesmaeili and Ward (2014) - local fingerprinting approach for audio copy detection with time-frequency distortion robustness.
- Indyk and Motwani (1998) - approximate nearest-neighbor theory background.

### Now in Collection (previously listed as leads)
- [Waveprint: Efficient wavelet-based audio fingerprinting](../Baluja_2008_WaveprintEfficientWavelet-basedAudio/notes.md) - Efficient wavelet-based audio fingerprinting predecessor that converts spectrogram slices to sparse top-wavelet signatures, compresses them with MinHash, and retrieves through LSH plus temporal verification.
- [AudioPrint: An Efficient Audio Fingerprint System Based on a Novel Cost-Less Synchronization Scheme](../Ramona_2013_AudioPrintEfficientAudioFingerprint/notes.md) - cost-less synchronization fingerprinting baseline that improves dense AudioPrint codes with cosine filters and energy-based frame anchoring; Qfp later pursues stronger scale-distortion robustness through continuous quad hashes and explicit verification.
- [SIFT-based local spectrogram image descriptor: a novel feature for robust music identification](../Zhang_2015_SIFT-basedLocalSpectrogramImage/notes.md) - spectrogram-image SIFT descriptor baseline that reports strong synthetic time-stretch and pitch-shift robustness using 128D SIFT descriptors, LSH retrieval, and two-nearest-neighbor match filtering; Qfp cites it as robust but less clearly scalable.

### Cited By (in Collection)
- [Landmark-Based Audio Fingerprinting for DJ Mix Monitoring](../Sonnleitner_2016_Landmark-BasedAudioFingerprinting/notes.md) - evaluates Qfp on real DJ mixes and finds it substantially stronger than Audfprint and Panako for accuracy, precision, and specificity.
- [PeakNetFP: Peak-based Neural Audio Fingerprinting Robust to Extreme Time Stretching](../Cortès-Sebastià_2025_PeakNetFPPeak-basedNeuralAudio/notes.md) - uses QuadFP as the strongest traditional peak-based comparator for time-stretch robustness, showing PeakNetFP remains much stronger at extreme stretch factors.

### Supersedes or Recontextualizes
- [Panako - A Scalable Acoustic Fingerprinting System Handling Time-Scale and Pitch Modification](../Six_2014_PanakoScalableAcousticFingerprinting/notes.md) - recontextualizes Panako as an efficient scalable predecessor with lower severe scale-change robustness; the quad method uses continuous four-dimensional hashes and explicit verification to improve robustness while keeping large-collection practicality.

### Conceptual Links (not citation-based)
- [An Industrial-Strength Audio Search Algorithm](../Wang_2003_IndustrialStrengthAudioSearch/notes.md) - strong connection: both use sparse spectrogram peaks and sequence/time-offset evidence, but Sonnleitner replaces exact pair-hash lookup with continuous quad near-neighbor search and scale-aware verification.
- [A Highly Robust Audio Fingerprinting System](../Haitsma_2002_RobustAudioFingerprinting/notes.md) - moderate connection: both emphasize false-positive control and compact large-database lookup, but Sonnleitner is specifically designed for severe time-frequency scale changes that Haitsma treats as a prescaling/search problem.
- [Neural Audio Fingerprint for High-Specific Audio Retrieval Based on Contrastive Learning](../Chang_2020_NeuralAudioFingerprintHigh-specific/notes.md) - moderate connection: both evaluate at roughly 100K-song scale, but Sonnleitner keeps interpretable transform recovery while Chang et al. replace handcrafted hashes with learned MIPS embeddings.
- [PeakNetFP: Peak-based Neural Audio Fingerprinting Robust to Extreme Time Stretching](../Cortès-Sebastià_2025_PeakNetFPPeak-basedNeuralAudio/notes.md) - Strong connection: both start from sparse spectral peaks for time-stretch robustness; QuadFP hand-builds continuous four-peak geometric hashes, while PeakNetFP learns point-cloud descriptors from sparse peaks.
- [Waveprint: Efficient wavelet-based audio fingerprinting](../Baluja_2008_WaveprintEfficientWavelet-basedAudio/notes.md) - moderate connection: both import non-audio retrieval ideas into audio fingerprinting, but Waveprint uses wavelet/MinHash signatures while Sonnleitner uses continuous geometric quad hashes and explicit scale-aware verification.
- [A Novel Audio Fingerprinting Method Robust to Time Scale Modification and Pitch Shifting](../Zhu_2010_NovelAudioFingerprintingMethod/notes.md) - strong connection: Zhu demonstrates spectrogram-image local descriptors for pitch/time-scale robustness on a small database, while the quad method turns related geometric invariance into a scalable near-neighbor and verification system.
