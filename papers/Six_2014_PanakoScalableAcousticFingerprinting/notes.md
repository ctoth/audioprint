---
title: "Panako - A Scalable Acoustic Fingerprinting System Handling Time-Scale and Pitch Modification"
authors: "Joren Six, Marc Leman"
year: 2014
venue: "15th International Society for Music Information Retrieval Conference (ISMIR 2014)"
doi_url: "https://doi.org/10.5281/zenodo.1416190"
pages: 6
---

# Panako - A Scalable Acoustic Fingerprinting System Handling Time-Scale and Pitch Modification

## Extraction Provenance
Read from local page images `pngs/page-000.png` through `pngs/page-005.png` on 2026-06-10. No PDF text extraction was used as the basis for these notes.

## One-Sentence Summary
Panako is a scalable acoustic fingerprinting system that encodes triplets of Constant-Q local maxima so exact hash matching can recover an audio identifier, time offset, pitch shift, and time-scale factor for modified query fragments. *(p.259-p.264)*

## Problem Addressed
Conventional large-scale acoustic fingerprinting systems are robust to noise, compression, equalization, and other degradations, but many do not handle modified replay speed, pitch shifts, or simultaneous time-scale and pitch changes without expensive database iteration or weak scalability. *(p.259-p.260)*

## Key Contributions
- A practical open-source fingerprinting system, Panako, that supports pitch-shift and time-scale modification while retaining scalable hash-based matching. *(p.259-p.260)*
- A triplet fingerprint design using local maxima in a Constant-Q spectrogram, time-difference ratios for time-stretch invariance, and frequency differences for pitch-shift invariance. *(p.260-p.261)*
- A compact 128-bit stored fingerprint layout that keeps a 32-bit hash, a 32-bit packed frequency/time field, a 32-bit reference time, and a 32-bit reference audio identifier. *(p.261)*
- Experiments on about 30,000 Jamendo songs and 97,200 modified fragments showing quick matching and useful robustness to pitch shift, time stretch, time-scale modification, GSM compression, and audio effects. *(p.262-p.264)*

## Methodology
Panako follows the generalized fingerprinting pipeline: audio input, feature extraction, fingerprint construction, hash matching against reference fingerprints, and identified audio output. The design combines three prior ideas: Wang-style spectrogram local maxima and scalable hashing, Arzt et al. event triplets for timing, and Fenet et al. Constant-Q fingerprints for pitch-shift robustness. *(p.260)*

Feature extraction finds local maxima in a spectral representation. For every spectral analysis frame, local maxima are identified, then each local maximum is tested inside a tile of size `Delta T x Delta F`; only the maximum in each tile is retained. `Delta T` and `Delta F` are chosen to produce between 24 and 60 event points per second. A 3 x 3 refinement kernel mixes each event point's energy with surrounding-bin energy and relocates the point if a surrounding maximum is found. *(p.260)*

Fingerprints are groups of three event points. Each event point may participate in multiple fingerprints, but only 8 to 20 fingerprints are kept per second; fingerprints whose event points have the least cumulative energy are discarded. *(p.260-p.261)*

## Key Equations / Statistical Models

$$
\frac{t_2 - t_1}{t_3 - t_1} = \frac{t'_2 - t'_1}{t'_3 - t'_1}
$$

Where `e_n = (t_n, f_n)` are event points from the reference and `e'_n = (t'_n, f'_n)` are the corresponding event points after time stretching. Assuming `t_1 < t_2 < t_3`, the ratio resolves to `[0,1]`, and Panako scales and rounds it into a hash component. *(p.261)*

$$
f'_1 = f_1 + K
$$

Where `K` is a constant vertical translation in Constant-Q bins caused by pitch shifting. Since every octave has the same number of bins, frequency differences remain invariant: `f_1 - f_2 = (f'_1 + K) - (f'_2 + K)`. *(p.261)*

$$
\left(
f_1 - f_2; f_2 - f_3; \bar{f}_1; \bar{f}_3; \frac{t_2 - t_1}{t_3 - t_1}
\right);
t_1; f_1; t_3 - t_1; id
$$

Where the bracketed tuple is the fingerprint hash, `t_1` is the reference time for offset recovery, `f_1` supports pitch-shift estimation, `t_3 - t_1` supports time-scale estimation, and `id` is the 32-bit reference audio identifier. `\bar{f}_1` and `\bar{f}_3` are coarse frequency-band locations after dividing the spectrum into eight bands. *(p.261)*

$$
t_o = t_1 - t'_1 \times \frac{t_3 - t_1}{t'_3 - t'_1}
$$

Where `t_o` is the reference-audio time offset at which the query starts. The ratio compensates for time modification, so matching audio should have constant `t_o`. *(p.262)*

$$
e^{((f'_1 - f_1) \times n \times \ln(2)) / 1200}
$$

Where `f'_1 - f_1` is the query/reference frequency-bin difference, `n` is cents per bin, and the exponential converts the bin difference to a pitch-shift percentage. *(p.262)*

## Parameters

| Name | Symbol | Units | Default | Range | Page | Notes |
|------|--------|-------|---------|-------|------|-------|
| Local-maximum tile duration | `Delta T` | time steps | not specified | chosen jointly with `Delta F` | 260 | Tile size for retaining one point per `Delta T x Delta F` region. |
| Local-maximum tile frequency span | `Delta F` | frequency bins | not specified | chosen jointly with `Delta T` | 260 | Tile size for retaining one point per region. |
| Event point density | - | points/s | - | 24-60 | 260 | Target density after local maxima and tile filtering. |
| Refinement kernel | - | bins | 3 x 3 | fixed | 260 | Mixes event-point energy with surrounding bins before possible relocation. |
| Fingerprint cardinality | - | event points/fingerprint | 3 | fixed | 260 | Each fingerprint is a triplet of event points. |
| Fingerprints retained | - | fingerprints/s | 8 | 8-20 | 261 | Lowest cumulative-energy fingerprints are discarded; storage estimate uses 8/s. |
| Coarse frequency bands | - | bands | 8 | fixed | 261 | Stores coarse locations `\bar{f}_1` and `\bar{f}_3` to bound pitch shift while preserving discrimination. |
| Hash width | - | bits | 32 | fixed | 261 | Packs frequency differences, coarse bands, and time ratio. |
| Complete fingerprint storage | - | bits | 128 | fixed | 261 | Four 32-bit integers: hash, packed `f_1`/`t_3-t_1`, `t_1`, and audio id. |
| Example song duration | - | minutes | 4 | example | 261 | Used for storage estimate. |
| Example per-song storage | - | KB | 30 | example | 261 | `128 bit x 8 x 60 x 4`. |
| Example collection size | - | songs | 1,000,000 | example | 261 | Storage estimate maps to about 23 GB before index overhead. |
| Audio-id threshold | - | matches | 3 or 4 | - | 261 | Removes random chance hits after exact hash matching. |
| Pitch-shift test range | - | cents | - | -200 to +200 | 262 | Tested in 25-cent steps. |
| Time-stretch test range | - | percent | - | -16 to +16 | 262 | Tested in 2 percent steps. |
| Time-scale modification range | - | percent | - | -16 to +16 | 262 | Tested in 2 percent steps; combines tempo and pitch change. |
| Query fragment durations | - | seconds | - | 20, 40, 60 | 262 | Random fragments selected from the 30,000-song dataset. |
| Modified fragments | - | fragments | 97,200 | fixed experiment | 262 | `3 durations x 600 excerpts x 54 modifications`. |
| Reference database | - | songs | about 30,000 | fixed experiment | 262 | Jamendo data, about `10^6` seconds of audio. |
| Echo delay | - | seconds | 0.5 | fixed attack | 263 | Heavy echo setting used in effects experiment. |
| Echo decay | - | percent | 30 | fixed attack | 263 | Heavy echo setting used in effects experiment. |
| Band-pass center frequency | - | Hz | 2000 | fixed attack | 263 | Band-pass result is especially good. |
| Test CPU | - | GHz | 3.0 | fixed machine | 263 | Intel Core2 Quad Q9650, four cores. |

## Effect Sizes / Key Quantitative Results

| Outcome | Measure | Value | CI | p | Population/Context | Page |
|---------|---------|-------|----|---|--------------------|------|
| Specificity | TN/(TN+FP) | 100% | - | - | No false positives; all fragments absent from reference were correctly rejected. | 262 |
| GSM compression, 20 s query | True positive rate | about 30% | - | - | GSM-compressed query fragments. | 263 |
| GSM compression, 60 s query | True positive rate | about 65% | - | - | GSM-compressed query fragments. | 263 |
| Feature extraction and storage speed | Throughput | 25 s audio per 1 s processing | - | - | Single core, dated CPU. | 263 |
| Full test-data construction | Processor time | 80 processor-hours | - | - | `30,000 x 4 x 60 / 25` seconds, four cores, less than a day wall time. | 263 |
| 40 s query matching | Latency | within 75 ms | - | - | Query matched against 30,000-song database. | 263 |
| Complete 40 s fragment processing | Latency | about 1 s | - | - | Includes feature extraction and matching. | 263 |

## Methods & Implementation Details
- Use Constant-Q spectrogram bins so pitch shifts become vertical translations and preserve frequency differences across event points. *(p.261)*
- Store only frequency differences, not absolute frequencies, in the hash for pitch-shift invariance; separately store `f_1` so the pitch-shift amount can still be recovered. *(p.261)*
- Store the time-difference ratio `(t_2 - t_1)/(t_3 - t_1)` in the hash so time stretching preserves the fingerprint component. *(p.261)*
- Store `t_1` and `t_3 - t_1` outside the hash to recover query start offset and time modification factor during alignment. *(p.261-p.262)*
- Match by exact hash lookup, then filter candidate audio identifiers by count, then verify alignment in both frequency and time. *(p.261-p.262)*
- Frequency alignment checks whether the difference between stored `f_1` and query `f'_1` is constant across residual matches. *(p.262)*
- Time alignment computes a compensated reference offset `t_o`; matching audio should produce constant offsets across residual matches. *(p.262)*
- The Java implementation uses a Java DSP library and MapDB, chosen over Kyoto Cabinet, BerkeleyDB, Redis, LevelDB, RocksDB, and Voldemort for simplicity, performance, and Java integration. *(p.262)*
- Panako is compared against Audfprint, a Dan Ellis implementation of Wang's fingerprinting system. *(p.262)*

## Matching Algorithm
1. Extract local maxima from a Constant-Q spectrogram of the query. *(p.261)*
2. Combine local maxima by threes into fingerprints. *(p.261)*
3. Calculate a hash for each fingerprint. *(p.261)*
4. Match the query hash set with stored reference hashes and return each exact hash match. *(p.261)*
5. Count individual audio identifiers in the match set. *(p.261)*
6. Remove audio identifiers below a count threshold, normally three or four. *(p.261)*
7. Check residual matches for frequency and time alignment using the information stored beside the hash. *(p.262)*
8. Return audio identifiers ordered by the amount of fingerprints that align in both pitch and frequency; also return time offset, pitch-shift percentage, and time-scale modification percentage. *(p.262)*

## Figures of Interest
- **Fig. 1 (p.260):** Generic acoustic fingerprinting pipeline from audio through feature extraction, fingerprint construction, matching, and identified audio.
- **Fig. 2 (p.260):** Shows how a reference triplet maps under pitch shift, time stretch, and combined time-scale modification; motivates frequency-difference and time-ratio encoding.
- **Fig. 3 (p.262):** True positive rate after pitch shifting. The Constant-Q binning causes performance fluctuations; longer fragments improve performance.
- **Fig. 4 (p.263):** True positive rate after time stretching; more than one third of queries still resolve correctly after 8 percent stretching and longer fragments improve performance.
- **Fig. 5 (p.263):** True positive rate after combined time-scale modification; performance drops severely above 8 percent and Audfprint fails because it cannot handle simultaneous frequency and time changes.
- **Fig. 6 (p.263):** Effects experiment for reference, band-pass, echo, tremolo, flanger, GSM, and chorus; chorus and GSM are hardest for Panako, while band-pass is strong.

## Results Summary
Panako has no false positives in the reported experiment, producing 100% specificity on non-reference fragments. Sensitivity depends strongly on modification type and query duration. Pitch shifting degrades performance in a fluctuating pattern because Constant-Q bins span 33 cents, causing degradation at shifts such as +/-49.5 cents and +/-148.5 cents; Audfprint does not recover after pitch shifts above 3 percent. Time stretching degrades performance because time-bin granularity does not adapt, but more than one third of queries still resolve correctly after 8 percent stretching. Combined time-scale modification is harder and degrades severely above 8 percent. Effects robustness is useful for echo, flanger, tremolo, and band-pass, but chorus and GSM are difficult; GSM improves from about 30% on 20 s fragments to about 65% on 60 s fragments. *(p.262-p.263)*

## Limitations
- Performance drops when time modification exceeds about 8 percent. *(p.264)*
- Very low-energy spectrograms and spectrograms with energy evenly spread across the range are problematic. *(p.264)*
- Extremely repetitive music, producing spectrograms like repeated Dirac impulses, is problematic. *(p.264)*
- Redesigning time parameters in the hash might mitigate time-modification failures, but would reduce hash discriminative power. *(p.264)*
- Chorus is difficult because it blurs the spectrogram and makes matches hard to find. *(p.263)*
- GSM compression is difficult for short fragments. *(p.263)*

## Arguments Against Prior Work
- Some previous systems handle pitch shift only, not time-scale modification. *(p.259)*
- Zhu et al. handle time-scale and pitch shifts with an image-processing algorithm, but the approach is computationally expensive because it iterates the whole dataset to find a match. *(p.259)*
- Malekesmaeili et al. allow extreme pitch shift and time stretching, but have the same whole-dataset iteration problem. *(p.259-p.260)*
- Audfprint is unable to cope with combined time-scale modification because both frequency and time change. *(p.263)*

## Design Rationale
- Constant-Q representation is chosen because every octave has the same number of bins, making pitch shifts act like vertical translations and preserving frequency differences. *(p.261)*
- Triplets are chosen so time ratios can be stored; ratios remain stable under local time stretching while absolute times change. *(p.261)*
- Exact hash matching is retained to preserve scalability for large reference databases. *(p.261)*
- The hash stores discriminative but transformation-invariant components, while side fields store information needed to recover transformation amounts. *(p.261-p.262)*
- MapDB is selected because disk storage overhead is low and Java integration is simple. *(p.262)*

## Testable Properties
- The image/page lane should yield between 24 and 60 event points per second after local maxima and tile filtering. *(p.260)*
- Fingerprint generation should retain only 8 to 20 fingerprints per second. *(p.261)*
- A matching implementation should reject candidate audio ids with fewer than about three or four matching hashes. *(p.261)*
- The same matching audio should produce a near-constant `f'_1 - f_1` across residual matches. *(p.262)*
- The same matching audio should produce a near-constant `t_o` across residual matches. *(p.262)*
- A 4-minute song at 8 fingerprints/s and 128 bits/fingerprint should store to about 30 KB before index overhead. *(p.261)*
- A 1-million-song industrial dataset should require about 23 GB before storage-index overhead under the paper's assumptions. *(p.261)*
- A 40 s query against a 30,000-song reference should match in about 75 ms after extraction on the reported hardware. *(p.263)*

## Relevance to Project
This paper provides a concrete implementation path for an audio fingerprinting engine that needs transformation-aware matching without abandoning hash-table scalability. The most reusable pieces are the Constant-Q triplet fingerprint schema, the side-channel storage for offset and transform recovery, the count-threshold candidate filter, and the alignment checks that convert raw hash collisions into reliable matches.

## Open Questions
- [ ] What Constant-Q parameters, hop sizes, and bin widths best match the current project's audio domain?
- [ ] How should the time-ratio hash component be quantized to balance tolerance and false positives?
- [ ] Can a modern key-value store reproduce or improve on the reported MapDB storage and lookup performance?
- [ ] Would redesigning time parameters improve >8% time-scale robustness without making hashes too weak?
- [ ] How do the reported triplet heuristics compare with modern learned embeddings on the same distortions?

## Related Work Worth Reading
- Avery L. Wang, "An Industrial-Strength Audio Search Algorithm" for the scalable baseline. *(p.264)*
- Fenet, Richard, and Grenier, "A Scalable Audio Fingerprint Method with Robustness to Pitch-Shifting" for Constant-Q pitch-shift handling. *(p.264)*
- Arzt, Bock, and Widmer, "Fast identification of piece and score position via symbolic fingerprinting" for triplet timing ideas. *(p.264)*
- Sonnleitner and Widmer's later quad-based method for a more robust successor using astronomy-style quads.

## Collection Cross-References

### Already in Collection
- [An Industrial-Strength Audio Search Algorithm](../Wang_2003_IndustrialStrengthAudioSearch/notes.md) - cited as the Wang/Shazam exact-hash baseline; Panako keeps scalable sparse-peak hashing but changes the fingerprint representation to recover pitch and time-scale changes.
- [A Highly Robust Audio Fingerprinting System](../Haitsma_2002_RobustAudioFingerprinting/notes.md) - cited as a robust fingerprinting predecessor; useful contrast because Haitsma handles many codec/noise distortions but large linear speed changes require prescaling.
- [A Review of Audio Fingerprinting](../Cano_2005_ReviewAudioFingerprinting/notes.md) - cited as the broad audio fingerprinting review that summarizes the identification, robustness, and search requirements Panako specializes for pitch/time-scale changes.
- [Content-based Identification of Audio Material Using MPEG-7 Low Level Description](../Allamanche_2001_Content-BasedIdentificationAudio/notes.md) - cited as an early content-based audio identification system using MPEG-7 low-level descriptors before Panako's Constant-Q triplet-hash design.

### New Leads (Not Yet in Collection)
- Fenet, Richard, and Grenier (2011) - "A Scalable Audio Fingerprint Method with Robustness to Pitch-Shifting" - Constant-Q pitch-shift robust fingerprinting.
- Arzt, Bock, and Widmer (2012) - "Fast identification of piece and score position via symbolic fingerprinting" - event-triplet timing idea adapted by Panako.
- Brown and Puckette (1992) - "An Efficient Algorithm for the Calculation of a Constant Q Transform" - implementation reference for Constant-Q analysis.

### Now in Collection (previously listed as leads)
- [A Novel Audio Fingerprinting Method Robust to Time Scale Modification and Pitch Shifting](../Zhu_2010_NovelAudioFingerprintingMethod/notes.md) - time-scale and pitch-shift robust audio fingerprinting via SIFT local descriptors over spectrogram images; Panako keeps the same geometric insight that pitch shifts act like vertical translations, but replaces exhaustive image-descriptor search with scalable Constant-Q triplet hashing.
- [AudioPrint: An Efficient Audio Fingerprint System Based on a Novel Cost-Less Synchronization Scheme](../Ramona_2013_AudioPrintEfficientAudioFingerprint/notes.md) - AudioPrint/Audfprint comparison baseline that improves dense Bark-band temporal codes with cosine filters and low-cost energy-based frame synchronization; Panako contrasts with it by using sparse Constant-Q triplet hashes for explicit pitch/time-scale transform recovery.

### Cited By (in Collection)
- [Neural Audio Fingerprint for High-Specific Audio Retrieval Based on Contrastive Learning](../Chang_2020_NeuralAudioFingerprintHigh-specific/notes.md) - cites Panako as a scalable fingerprinting system handling time-scale and pitch modification.
- [Robust Quad-Based Audio Fingerprinting](../Sonnleitner_2016_RobustQuad-BasedAudioFingerprinting/notes.md) - cites Panako as the scalable triplet/Constant-Q predecessor and comparison point for stronger scale-distortion robustness.
- [Landmark-Based Audio Fingerprinting for DJ Mix Monitoring](../Sonnleitner_2016_Landmark-BasedAudioFingerprinting/notes.md) - evaluates Panako as the Constant-Q triplet baseline and finds weak DJ-mix accuracy and specificity relative to Qfp.

### Supersedes or Recontextualizes
- [Robust Quad-Based Audio Fingerprinting](../Sonnleitner_2016_RobustQuad-BasedAudioFingerprinting/notes.md) - recontextualizes Panako's triplet hash as efficient but less robust to severe scale changes; Sonnleitner and Widmer replace quantized triplets with more discriminative continuous quad hashes plus verification.

### Conceptual Links (not citation-based)
- [An Industrial-Strength Audio Search Algorithm](../Wang_2003_IndustrialStrengthAudioSearch/notes.md) - strong connection: both use sparse spectrogram peak hashes and scalable lookup, but Panako changes the hash content so matching can estimate pitch and time-scale transformations rather than only aligned offset.
- [A Highly Robust Audio Fingerprinting System](../Haitsma_2002_RobustAudioFingerprinting/notes.md) - strong connection: Panako directly targets the speed/pitch-scale failure mode that Haitsma-style BER subfingerprints leave to prescaling or scale search.
- [Neural Audio Fingerprint for High-Specific Audio Retrieval Based on Contrastive Learning](../Chang_2020_NeuralAudioFingerprintHigh-specific/notes.md) - moderate connection: both target robust segment retrieval at scale, but Panako uses hand-engineered transformation-invariant hashes while Chang et al. learn embedding-space robustness from augmentation.

## Collection Cross-References

### Already in Collection
- [An Industrial-Strength Audio Search Algorithm](../Wang_2003_IndustrialStrengthAudioSearch/notes.md) - cited as the scalable baseline that Panako compares against through the Audfprint implementation.

### New Leads (Not Yet in Collection)
- Fenet, Richard, and Grenier - "A Scalable Audio Fingerprint Method with Robustness to Pitch-Shifting" - relevant for Constant-Q pitch-shift handling.
- Arzt, Bock, and Widmer - "Fast identification of piece and score position via symbolic fingerprinting" - relevant for triplet timing ideas.

### Supersedes or Recontextualizes
- (none)

### Cited By (in Collection)
- [Neural Audio Fingerprint for High-Specific Audio Retrieval Based on Contrastive Learning](../Chang_2020_NeuralAudioFingerprintHigh-specific/notes.md) - cites this paper as a scalable acoustic fingerprinting system handling time-scale and pitch modification.

### Conceptual Links (not citation-based)
- (none added in this pass)
