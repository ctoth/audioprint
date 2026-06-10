---
title: "An Industrial-Strength Audio Search Algorithm"
authors: "Avery Li-Chun Wang"
year: 2003
venue: "ISMIR 2003"
doi_url: null
pages: 7
---

# An Industrial-Strength Audio Search Algorithm

## One-Sentence Summary
Wang describes the Shazam audio-search algorithm: extract robust spectrogram peak constellations, generate combinatorial hashes from anchor-target time-frequency point pairs, look up matching hashes in a large sorted database, and score tracks by statistically significant clusters of aligned time offsets. *(p.1-p.5)*

## Problem Addressed
The commercial Shazam system needed to recognize short audio samples captured through cellphone microphones in foreground speech, traffic noise, dominant background noise, voice codec compression, reverberation, dropout, and network artifacts, while searching millions of tracks quickly with few false positives. *(p.1)*

## Key Contributions
- Reduces audio to sparse, robust constellation maps of spectrogram peaks rather than dense spectral arrays, making fingerprints tolerant to noise, EQ, and many distortions. *(p.2)*
- Forms hashes by pairing each anchor point with points in a target zone; each hash stores frequency pair information and time difference, and is associated with the anchor time offset. *(p.2, p.3)*
- Packs each database record as a 64-bit struct: 32 bits for the hash token and 32 bits for the time offset plus track ID; records are sorted by hash token for fast lookup. *(p.3)*
- Turns recognition into diagonal/offset detection: matching hashes between sample and database create `(database time, sample time)` pairs; a true match forms a diagonal line and a peak in a histogram of `database_time - sample_time`. *(p.3-p.5)*
- Provides an `N log N`-style scoring approach over sparse matching hash locations instead of expensive Hough transforms or general robust regression. *(p.5)*
- Reports industrial performance: over 1.8 million tracks in deployment, over half a million users, 5-500 ms searches on 20,000-track PC databases, and robust recognition of 5/10/15-second excerpts under additive noise and GSM compression. *(p.1, p.5, p.6, p.7)*

## Study Design

*Non-clinical industrial algorithm paper with empirical recognition-rate measurements.*

## Methodology
The system fingerprints both database tracks and captured samples with the same analysis. It extracts spectrogram peaks, forms anchor-target point-pair hashes, stores database hashes with track/time metadata, performs exact hash lookup for sample hashes, bins matching hash pairs by track and time offset, and chooses tracks whose offset histogram peak is statistically significant under an application-specific false-positive threshold. Performance is measured on 250 sample recognitions from 15-, 10-, and 5-second excerpts against a 10,000-track popular-music database, with additive pub-noise simulation and GSM 6.10 compression. *(p.1, p.3-p.6)*

## Key Equations / Statistical Models

Hash construction:

$$
\text{hash}:\text{time} = [f_1:f_2:\Delta t]:t_1
$$

Where `f1` and `f2` are the frequencies of paired constellation points, `Delta t = t2 - t1`, and `t1` is the anchor-point time offset associated with the hash but not included in the hash token itself. *(p.2)*

Candidate alignment relation:

$$
t'_k = t_k + \text{offset}
$$

Where `t'_k` is a feature time coordinate in the clean database file and `t_k` is the corresponding feature time coordinate in the sample. *(p.5)*

Offset residual for a matching pair:

$$
\delta t_k = t'_k - t_k
$$

Where matching samples from the same recording should cluster at the same offset value. *(p.5)*

Search speedup from pair hashes:

$$
\text{speedup} \approx \frac{1000000}{F^2} \approx 10000 \quad \text{for } F=10
$$

Where `F` is the fan-out of target-zone pair generation; the paper compares approximately 30 bits of information per pair hash versus 10 bits for a single-point hash. *(p.4)*

Pair-hash survival probability:

$$
p_{\text{pair}} \approx p^2
$$

Where `p` is the probability that a single spectrogram peak survives from source audio to captured sample. Pairing squares the survival probability for any specific hash. *(p.4)*

At-least-one hash survival for an anchor:

$$
p_{\text{anchor}} = p\left[1-(1-p)^F\right]
$$

Where the anchor must survive and at least one of `F` target-zone peaks must survive. For `F=10` and reasonable `p` such as `p > 0.1`, the paper says the method is not much worse than single-point survival while giving major search speed gains. *(p.4)*

## Parameters

| Name | Symbol | Units | Default | Range | Page | Notes |
|------|--------|-------|---------|-------|------|-------|
| Deployed database size | - | tracks | 1800000+ | - | p.1 | Commercial Shazam service scale at publication. |
| User base | - | users | 500000+ | - | p.1 | Germany, Finland, UK; expansion planned. |
| Typical phone sample duration | - | s | 15 | - | p.1 | User captures music over mobile phone. |
| Example shared clip duration | - | s | 30 | - | p.1 | User can send 30-second clips to friends. |
| Audio sampling rate for experiments | - | Hz | 8000 | - | p.6 | Mono, 16-bit samples. |
| Experimental database size | - | tracks | 10000 | - | p.6 | Popular-music test database. |
| Recognition trial count | - | samples | 250 | - | p.6 | Recognition tests across noise levels. |
| Excerpt lengths | - | s | 15, 10, 5 | 5-15 | p.6 | Samples taken from middle of tracks. |
| Noise SNR test points | - | dB | - | -15 to +15 | p.5, p.6 | Figures use -15, -12, -9, -6, -3, 0, 3, 6, 9, 12, 15 dB. |
| GSM codec | - | - | GSM 6.10 | - | p.6 | Noise mixture is compressed then reconverted to PCM. |
| Fan-out into target zone | F | hashes/anchor | 10 example | Application dependent | p.3, p.4, p.5 | Target-zone density trades storage/processing for robustness. |
| Frequency component bits | - | bits | 10 | - | p.4 | Example single frequency axis quantization. |
| Delta-time component bits | - | bits | 10 | - | p.4 | Example time-difference quantization. |
| Pair-hash information | - | bits | 30 | - | p.4 | Two 10-bit frequency components plus 10-bit delta-time. |
| Single-point hash information | - | bits | 10 | - | p.4 | Pairing improves specificity by about 20 bits. |
| Hash token storage | - | bits | 32 | - | p.3 | Part of 64-bit database struct. |
| Offset plus track ID storage | - | bits | 32 | - | p.3 | Part of 64-bit database struct. |
| Database record size | - | bits | 64 | - | p.3 | Hash token plus time offset/track ID. |
| Clean-audio search latency | - | ms | 10 or less | Target 1 ms | p.7 | For radio-quality audio on about 20,000 tracks. |
| Computed search latency | - | ms | 5-500 | - | p.7 | Depends on parameter settings and application. |
| Heavily corrupted core search latency | - | ms | few hundred | - | p.7 | On about 20,000-track PC database. |
| Radio monitoring search-rate claim | - | x realtime | 1000+ | - | p.1 | Enables monitoring many media streams. |
| Example false-positive design target | - | probability | 0.1% or 0.01% | Application dependent | p.6 | Threshold selected from highest incorrect-track score distribution. |

## Effect Sizes / Key Quantitative Results

| Outcome | Measure | Value | CI | p | Population/Context | Page |
|---------|---------|-------|----|---|--------------------|------|
| Recognition at additive noise, 15 s samples | Recognition rate | About 50% at -9 dB, about 85% at -6 dB, near 100% by 0 to 3 dB | - | - | 250 samples, 10,000 tracks | p.5 |
| Recognition at additive noise, 10 s samples | Recognition rate | About 30% at -9 dB, about 55% at -6 dB, about 95% by 0 dB | - | - | 250 samples, 10,000 tracks | p.5 |
| Recognition at additive noise, 5 s samples | Recognition rate | About 5% at -9 dB, about 20% at -6 dB, about 80% at 0 dB, near 100% by 6 dB | - | - | 250 samples, 10,000 tracks | p.5 |
| Recognition at additive noise plus GSM, 15 s samples | Recognition rate | About 50% at -3 dB, above 80% at 0 dB, near 100% by 6 dB | - | - | GSM 6.10 then PCM | p.6 |
| Recognition at additive noise plus GSM, 10 s samples | Recognition rate | About 55% at 0 dB, above 90% by 6 dB | - | - | GSM 6.10 then PCM | p.6 |
| Recognition at additive noise plus GSM, 5 s samples | Recognition rate | About 40% at 3 dB, about 70% at 6 dB, above 90% by 12-15 dB | - | - | GSM 6.10 then PCM | p.6 |
| Search speed on 20,000 tracks | Latency | 5-500 ms | - | - | PC implementation, parameter dependent | p.7 |
| Radio-quality search on 20,000 tracks | Latency | <10 ms, target 1 ms | - | - | Cleaner audio setting | p.7 |

## Methods & Implementation Details
- Peak selection: choose candidate spectrogram peaks that exceed all neighbors in a local region, then use a density criterion so time-frequency space has reasonably uniform coverage. Peaks with highest amplitudes are favored because they are most likely to survive noise and distortion. *(p.2)*
- Removing amplitude from the constellation makes the representation fairly insensitive to equalization, because peaks usually remain peaks in a filtered spectrum if the filter transfer function varies slowly near the peak. *(p.2, p.3)*
- Matching constellation maps is equivalent to sliding a transparent sample constellation over a database constellation and looking for many coincident points at a shared time offset. *(p.3)*
- The database index is generated offline for every track: for each anchor point, pair it with target-zone points, generate hashes, attach anchor offsets and track IDs, and sort the 64-bit structs by hash token. *(p.3)*
- During search, every sample hash is looked up in the database. For each matching hash, the sample and database offsets are paired and binned by matching track ID. *(p.5)*
- Scoring is the number of matching, time-aligned hash tokens. Incorrect-track score distributions are used to set a threshold that meets an acceptable false-positive probability. *(p.6)*
- Histogramming `database_time - sample_time` is the main scoring mechanism; sparse matching locations make scanning inexpensive, often microseconds per bin or less. *(p.5)*
- The algorithm does not require a specific hash format in the matching/scoring phase; it requires reproducible, sufficiently high-entropy hashes and temporal alignment. *(p.6)*
- The method is deliberately version-specific: it identifies sound files already present in the database, not arbitrary live performances. *(p.7)*

## Figures of Interest
- **Fig 1A (p.2):** Dense spectrogram before reduction to peaks.
- **Fig 1B (p.2):** Sparse constellation map of selected time-frequency peaks.
- **Fig 1C (p.2):** Anchor point with target zone and pair generation.
- **Fig 1D (p.2):** Hash details using `f1`, `f2`, and `Delta t` with anchor time `t1`.
- **Fig 2A (p.3):** Nonmatching scatterplot with no diagonal relation.
- **Fig 2B (p.3):** Histogram of offsets for nonmatching signals, no strong peak.
- **Fig 3A (p.4):** Matching scatterplot with diagonal present.
- **Fig 3B (p.4):** Offset histogram for matching signals with a strong peak.
- **Fig 4 (p.5):** Additive-noise recognition rates for 15-, 10-, and 5-second samples.
- **Fig 5 (p.6):** Additive-noise plus GSM-compression recognition rates.

## Results Summary
The system is reported as deployed commercially at million-track scale and robust to realistic cellphone capture conditions. Longer samples tolerate more severe noise: in the additive-noise experiment, 15-second samples reach high recognition rates at lower SNR than 10- or 5-second samples. GSM compression shifts the curves rightward, especially for short 5-second samples. The search architecture finds matching tracks in milliseconds to hundreds of milliseconds on a PC-scale 20,000-track database, depending on noise and parameter settings. *(p.1, p.5-p.7)*

## Limitations
The algorithm is designed to find tracks already present in the database, not to generalize to live recordings or novel performances. It is sensitive to which version of a track is sampled; with multiple performances of the same song, it selects the correct one only if versions are virtually indistinguishable to the human ear. Some reported "false positives" are described as actually detecting sampling/plagiarism or millisecond-precise lip-syncing. The maximum acceptable false-positive percentage is application dependent and must be chosen as a design parameter. *(p.7)*

## Arguments Against Prior Work
- Direct single-point constellation matching is too slow and low entropy for a massive database; a 1024-bin frequency axis gives at most 10 bits per peak. *(p.3)*
- General Hough transforms or robust regression could detect diagonal lines, but are too general, computationally expensive, and susceptible to outliers for this constrained problem. *(p.5)*
- Algorithms that require contiguous audio continuity can be less suitable under dropout and interference; the histogram technique benefits from discontinuities being irrelevant. *(p.6)*

## Design Rationale
- Sparse constellation peaks are chosen because loud local maxima survive noise, distortion, voice codecs, and approximate linear superposition better than fragile dense features. *(p.2)*
- Anchor-target pair hashing trades storage for speed: fan-out increases database tokens and sample queries, but adds enough specificity to avoid searching enormous candidate sets. *(p.3, p.4)*
- Time offset is stored outside the hash token so the same content can match at arbitrary positions in a track while still supporting alignment scoring. *(p.2, p.3)*
- Sorting database structs by hash token enables fast exact lookup. *(p.3)*
- Scoring by offset histogram peak directly exploits the fact that true matches share a constant relative time offset. *(p.5)*
- False-positive thresholds are application-level choices because radio monitoring, consumer cellphone recognition, and legal/content applications tolerate different error tradeoffs. *(p.5, p.6, p.7)*

## Testable Properties
- A database record should contain a hash token and associated offset/track metadata; the paper's concrete packing is 32 bits plus 32 bits in a 64-bit struct. *(p.3)*
- Given matching audio, hash matches plotted as sample time versus database time should form a diagonal line. *(p.4)*
- Given nonmatching audio, offset histograms should not show a statistically significant peak. *(p.3)*
- For each matching hash pair, the implementation should compute `delta_t = database_time - sample_time` and accumulate per-track offset histograms. *(p.5)*
- Recognition should improve monotonically with sample duration for the same SNR: 15-second samples outperform 10-second samples, which outperform 5-second samples. *(p.5, p.6)*
- Additive-noise plus GSM compression should be harder than additive noise alone at the same excerpt duration and SNR. *(p.5, p.6)*
- A production threshold must be selected from the distribution of highest-scoring incorrect tracks and a target false-positive rate such as 0.1% or 0.01%. *(p.6)*

## Relevance to Project
This paper gives the canonical Shazam-style architecture for industrial audio search: sparse peak picking, pairwise landmark hashes, inverted hash index, offset-histogram scoring, and empirical knobs for fan-out, density, sample duration, noise tolerance, and false-positive thresholding. It is immediately useful for building a practical complement or alternative to Haitsma-style BER block matching.

## Open Questions
- [ ] The paper does not disclose exact peak-density, target-zone dimensions, frequency quantization, or time quantization settings used in deployment. *(p.2-p.4)*
- [ ] The significance threshold procedure is described conceptually but not given as a complete formula. *(p.6)*
- [ ] The exact database indexing and lookup data structures beyond sorted 64-bit structs are not specified. *(p.3)*
- [ ] The graphs provide recognition curves but not exact numeric tables. *(p.5, p.6)*

## Related Work Worth Reading
- Wang and Smith patent WO 02/11123 A2 for earlier Shazam intellectual property. *(p.7)*
- Haitsma and Kalker, "A Highly Robust Audio Fingerprinting System," ISMIR 2002, for the Philips robust-hashing approach. *(p.7)* -> NOW IN COLLECTION: [A Highly Robust Audio Fingerprinting System](../Haitsma_2002_RobustAudioFingerprinting/notes.md)
- Wold et al., "Content-Based Classification, Search, and Retrieval of Audio," IEEE Multimedia 1996, for earlier content-based audio search. *(p.7)*
- Yang, "MACS: Music Audio Characteristic Sequence Indexing for Similarity Retrieval," 2001, for another spectrogram-peak approach. *(p.7)*

## Collection Cross-References

### Already in Collection
- [A Highly Robust Audio Fingerprinting System](../Haitsma_2002_RobustAudioFingerprinting/notes.md) — cited as the Philips robust audio fingerprinting approach; useful contrast because it identifies clips by BER over fixed-length subfingerprint blocks rather than Shazam-style landmark hash offset voting.

### Now in Collection (previously listed as leads)
- [A Highly Robust Audio Fingerprinting System](../Haitsma_2002_RobustAudioFingerprinting/notes.md) — provides concrete BER thresholds, 32-bit subfingerprint extraction, 256-subfingerprint blocks, and hash-table candidate generation for robust audio identification.

### New Leads (Not Yet in Collection)
- Wang and Smith (2002) — WIPO publication WO 02/11123 A2 — likely contains additional Shazam implementation and patent details.
- Wold et al. (1996) — "Content-Based Classification, Search, and Retrieval of Audio" — relevant as earlier content-based audio search.
- Yang (2001) — "MACS: Music Audio Characteristic Sequence Indexing for Similarity Retrieval" — relevant as another spectrogram-peak sequence indexing approach.

### Cited By (in Collection)
- [Neural Audio Fingerprint for High-Specific Audio Retrieval Based on Contrastive Learning](../Chang_2020_NeuralAudioFingerprintHigh-specific/notes.md) - cites this paper as an industrial-strength audio search baseline for scalable fingerprint retrieval.
- [Panako - A Scalable Acoustic Fingerprinting System Handling Time-Scale and Pitch Modification](../Six_2014_PanakoScalableAcousticFingerprinting/notes.md) - cites this paper as the scalable baseline implemented through Audfprint for comparison against Panako.
- [Robust Quad-Based Audio Fingerprinting](../Sonnleitner_2016_RobustQuad-BasedAudioFingerprinting/notes.md) - cites this paper for industrial-strength audio search and uses Shazam-like sequence evidence as part of its quad-hash identification pipeline.
- [Landmark-Based Audio Fingerprinting for DJ Mix Monitoring](../Sonnleitner_2016_Landmark-BasedAudioFingerprinting/notes.md) - cites this paper as the Shazam-style landmark-hashing representative underlying Audfprint-style peak-pair lookup in the DJ-mix benchmark.
- [Large-Scale Cover Song Recognition Using Hashed Chroma Landmarks](../Bertin-Mahieux_2011_HashedChromaLandmarks/notes.md) - cites this paper as the industrial landmark-hashing inspiration, replacing spectrogram peak pairs with chroma jumpcodes for cover-song candidate retrieval.
- [Large-Scale Cover Song Recognition Using the 2D Fourier Transform Magnitude](../Bertin-Mahieux_2012_Large-ScaleCoverSongRecognition/notes.md) - cites this paper as an industrial audio-search reference while shifting from exact recording identification to fixed-vector cover-song ranking.

### Supersedes or Recontextualizes
- (none)

### Conceptual Links (not citation-based)
- [A Highly Robust Audio Fingerprinting System](../Haitsma_2002_RobustAudioFingerprinting/notes.md) — strong connection: both papers build scalable short-audio identification systems under noise and compression; Wang trades Haitsma's dense BER block comparison for sparse landmark hashes whose matches vote for a shared time offset.
- [Robust Quad-Based Audio Fingerprinting](../Sonnleitner_2016_RobustQuad-BasedAudioFingerprinting/notes.md) - strong connection: Sonnleitner keeps Wang's sparse-peak and sequence-evidence shape but upgrades pair hashes to continuous four-point geometric hashes with scale-aware candidate filtering and verification.
