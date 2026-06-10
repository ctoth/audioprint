---
title: "AudioPrint: An Efficient Audio Fingerprint System Based on a Novel Cost-Less Synchronization Scheme"
authors: "Mathieu Ramona and Geoffroy Peeters"
year: 2013
venue: "ICASSP"
doi_url: null
pages: 5
---

# AudioPrint: An Efficient Audio Fingerprint System Based on a Novel Cost-Less Synchronization Scheme

## One-Sentence Summary
This paper updates IRCAM's AudioPrint fingerprint by replacing rectangular short-term band filters with cosine filters for pitch-shift robustness and by anchoring long-frame positions to spectral-energy peaks for near-zero-cost synchronization. *(p.1-p.4)*

## Problem Addressed
AudioPrint uses relatively long temporal scope to encode the evolution of spectral-band energies, which supports robust item occurrence detection but makes frame placement and pitch-shift sensitivity important. A pitch-shifted broadcast sample can move energy from one band to a neighbor, and regular-frame synchronization can create large time offsets between occurrence and item codes. The paper seeks improved robustness without the extra computational cost of onset-detection synchronization. *(p.1-p.4)*

## Key Contributions
- Introduces cosine short-term spectral filters to smooth band boundaries and reduce pitch-shift sensitivity. *(p.2)*
- Replaces onset-based synchronization with an energy-based frame-position anchoring scheme that preserves regular frame count and nearly matches regular-frame computational cost. *(p.2-p.3)*
- Introduces SyncOccur, a public corpus of 10,000 aligned item/occurrence audio sample pairs from broadcast radio streams. *(p.3)*
- Reports real-world broadcast performance rising from 94.0% for baseline AudioPrint to 96.2% with cosine filters and 98.0% with cosine filters plus energy synchronization, outperforming Shazam and Philips baselines in their reported comparison. *(p.4)*

## Study Design
- **Type:** Algorithm evaluation on a synthetic/aligned public corpus and a real-world broadcast-monitoring corpus. *(p.3-p.4)*
- **Population:** SyncOccur contains 10,000 item/occurrence pairs of 20 s audio excerpts. The real-world corpus contains 10 whole days, or 240 hours, of broadcast radio streams encoded in WMA at about 10 kbps, with around 2,000 occurrences searched against 10,000 training items. *(p.3-p.4)*
- **Intervention(s):** Cosine filters for short-term bands; energy-based synchronization for frame positions. *(p.2-p.4)*
- **Comparator(s):** Baseline AudioPrint, AudioPrint with onset synchronization, Philips method, and Shazam method. *(p.3-p.4)*
- **Primary endpoint(s):** Miss rate under pitch/time shifts for code search; false rejection (FR), false alarm (FA), and result score (RES) on the real-world corpus. *(p.3-p.4)*
- **Secondary endpoint(s):** Computational cost in milliseconds for regular, energy-synchronized, and onset-synchronized methods. *(p.3)*
- **Follow-up:** Not applicable; this is a static benchmark study. *(p.3-p.4)*

## Methodology
AudioPrint computes a two-level time-frequency representation. It first performs an STFT on 100 ms frames with 25 ms hop, maps energy into six Bark-scale short-term spectral bands, then performs a second temporal Fourier transform for each band over 2 s long windows with 0.5 s hop. The resulting 6 short-term by 6 long-term spectral energies form a 36-dimensional code. Search retrieves nearest neighbors per code, treats item/time pairs as candidates in a sliding window, and validates candidates whose timestamp differences are correlated across at least `Q` frames. *(p.1-p.2)*

## Key Equations / Statistical Models

$$
B_k(m)
$$

Where: `B_k(m)` is the `k`-th spectral-band sone-scaled energy for short-term frame `m`; the paper defines this quantity as the input to the second temporal Fourier transform. *(p.2)*

$$
E(m) = \frac{1}{D_S} \sum_{k=1}^{D_S} B_k(m)
$$

Where: `E(m)` is the mean spectral energy at short-term frame `m`, and `D_S = 6` is the number of short-term spectral bands. This signal drives the energy-maxima synchronization method. *(p.2)*

$$
P(m) = \max_{j \in [m-3, m+3]} E(j)
$$

Where: `P(m)` is the plateau signal implied by the paper's description: each value is the maximum of `E(m)` in a 7-frame window around `m`. Values with `P(m) = E(m)` are kept as local maxima. *(p.3)*

$$
\frac{H_L}{4} = 125 \text{ ms}
$$

Where: `H_L = 0.5 s` is the long-frame hop. Under uniformly distributed item occurrences and regular frames, the average distance between an occurrence frame and the closest database code is 125 ms. *(p.2, p.4)*

## Parameters

| Name | Symbol | Units | Default | Range | Page | Notes |
|------|--------|-------|---------|-------|------|-------|
| Short-term frame length | L_S | ms | 100 | - | 1 | Blackman-window STFT frame duration. |
| Short-term hop size | H_S | ms | 25 | - | 1,4 | Also sets minimum synchronization precision; any precision below 25 ms cannot be reached. |
| Number of short-term spectral bands | D_S | bands | 6 | - | 1 | Bark-scale bands around 1000 Hz. |
| Long-term window length | L_L | s | 2 | - | 2 | Rectangular window over time for each short-term band. |
| Long-term hop size | H_L | s | 0.5 | - | 2 | Baseline regular-frame hop. |
| Long-term spectra estimation support | - | short-term frames | 80 | - | 2 | About 80 short-term frames per long-term frame. |
| Number of long-term spectral bands | D_L | bands | 6 | - | 2 | Linearly spaced around 2 Hz. |
| AudioPrint code dimensionality | D_S x D_L | energies | 36 | - | 2 | Six short-term bands by six long-term spectral bands. |
| Candidate sliding window size | P | codes | not specified | - | 2 | Items appearing several times in a sliding window of `P` codes become candidates. |
| Candidate validation threshold | Q | frames | not specified | `Q <= P` | 2 | Candidate validated if at least `Q` frames have correlated item/query timestamp differences. |
| Local-maxima window size | - | frames | 7 | - | 3 | `P(m)` is the max of `E(m)` in a 7-frame window around `m`. |
| Regular method computation time | - | ms | 1438 | - | 3 | 5 minute audio sample, Table 1. |
| Energy synchronization computation time | - | ms | 1497 | - | 3 | Near regular-frame cost. |
| Onset synchronization computation time | - | ms | 3297 | - | 3 | About twice regular-frame cost. |
| SyncOccur corpus size | - | pairs | 10000 | - | 3 | Item/occurrence pairs, 20 s each. |
| Pitch-shift code-pair evaluation set | - | pairs | 5000 | - | 3 | Synchronized code pairs from SyncOccur. |
| Random distractor codes | n | codes | 50000 | - | 3 | Used in pitch-shift and time-shift nearest-neighbor evaluations. |
| Nearest-neighbor values | k | neighbors | 1, 5, 20 | 1-20 | 3-p.4 | Evaluated in Figures 4 and 5. |
| Real-world corpus duration | - | hours | 240 | - | 4 | 10 whole days of broadcast radio stream. |
| Real-world bitrate | - | kbps | 10 | - | 4 | WMA at very low bitrate. |
| Real-world occurrence count | - | occurrences | about 2000 | - | 4 | Searched against 10,000 training items. |
| Real-world reference item duration | - | s | 30 | - | 4 | Reference items are excerpts of same quality. |

## Effect Sizes / Key Quantitative Results

| Outcome | Measure | Value | CI | p | Population/Context | Page |
|---------|---------|-------|----|---|--------------------|------|
| Pitch-shift miss-rate reduction | Miss rate | 64.0% to 38.5% | - | - | 94% pitch shift, `k = 20`, rectangular vs cosine filters | 4 |
| Time-shift miss rate | Miss rate | 14.8% | - | - | no time shift, `k = 1` | 4 |
| Time-shift miss rate | Miss rate | 30% | - | - | average regular-frame distance `H_L/4 = 125 ms`, `k = 1` | 4 |
| Time-shift miss rate | Miss rate | 50% | - | - | maximum regular-frame distance `H_L/2 = 0.25 s`, `k = 1` | 4 |
| Median nearest-frame distance | Distance | 125 ms | - | - | regular frames on SyncOccur | 4 |
| Median nearest-frame distance | Distance | 33 ms | - | - | energy synchronization on SyncOccur | 4 |
| Real-world Shazam result | RES | 84.6% | - | - | 240 h broadcast corpus | 4 |
| Real-world Shazam false rejection | FR | 15.4% | - | - | 240 h broadcast corpus | 4 |
| Real-world Shazam false alarm | FA | 0.1% | - | - | 240 h broadcast corpus | 4 |
| Real-world Philips result | RES | 89.5% | - | - | 240 h broadcast corpus | 4 |
| Real-world Philips false rejection | FR | 10.5% | - | - | 240 h broadcast corpus | 4 |
| Real-world Philips false alarm | FA | 0.0% | - | - | 240 h broadcast corpus | 4 |
| Real-world baseline AudioPrint result | RES | 94.0% | - | - | 240 h broadcast corpus | 4 |
| Real-world baseline false rejection | FR | 5.9% | - | - | 240 h broadcast corpus | 4 |
| Real-world baseline false alarm | FA | 0.1% | - | - | 240 h broadcast corpus | 4 |
| Real-world cosine-filter result | RES | 96.2% | - | - | 240 h broadcast corpus | 4 |
| Real-world cosine-filter false rejection | FR | 3.8% | - | - | 240 h broadcast corpus | 4 |
| Real-world cosine-filter false alarm | FA | 0.0% | - | - | 240 h broadcast corpus | 4 |
| Real-world cosine plus onset sync result | RES | 97.1% | - | - | 240 h broadcast corpus | 4 |
| Real-world cosine plus onset sync false rejection | FR | 2.9% | - | - | 240 h broadcast corpus | 4 |
| Real-world cosine plus onset sync false alarm | FA | 0.0% | - | - | 240 h broadcast corpus | 4 |
| Real-world cosine plus energy sync result | RES | 98.0% | - | - | 240 h broadcast corpus | 4 |
| Real-world cosine plus energy sync false rejection | FR | 2.0% | - | - | 240 h broadcast corpus | 4 |
| Real-world cosine plus energy sync false alarm | FA | 0.0% | - | - | 240 h broadcast corpus | 4 |

## Methods & Implementation Details
- The baseline code uses sone-scaled band energies so loudness perception is approximated; log-like scaling also makes the fingerprint robust to common linear filters such as gain or equalization because log-scaled energy turns filter contribution into a constant offset. *(p.2)*
- The double-nested Fourier transform computes short-term spectral-band energies, then for each short-term band computes a second temporal spectrum over long windows; the final code is the set of `D_S x D_L = 36` long-term band energies. *(p.1-p.2)*
- Code search retrieves the `k` nearest neighbors in the database for each processed code. Each nearest neighbor corresponds to an item index and timestamp pair. *(p.2)*
- Candidate items are those appearing several times in a sliding window of `P` codes; post-processing validates a candidate when at least `Q` frames in the window have nearest neighbors whose item timestamp differences correlate with the query frame timestamp differences. *(p.2)*
- Rectangular short-term filters are vulnerable to pitch shifting because spectral peaks near a band boundary can move into a neighboring band and significantly change both band energies. *(p.2)*
- Cosine filters replace rectangular filters with smooth overlapping shapes that reach 0 at the middle of neighboring bands, creating continuous energy changes instead of staircase discontinuities. *(p.2)*
- Energy synchronization computes `E(m)` as the mean over short-term band energies, normalizes `E(m)` by subtracting median offset and dividing by standard deviation over a 20-frame sliding window, then detects local maxima from a 7-frame plateau signal. *(p.2-p.3)*
- The anchoring process keeps regular long-frame counts but adjusts offsets to nearby spectral-energy peaks. Peaks are examined in descending amplitude order; if the nearest regular frame offset has not already been updated, that offset is assigned to the peak position. *(p.3)*
- The anchoring process preserves global homogeneity over time while prioritizing predominant peaks over neighboring peaks. *(p.3)*
- SyncOccur was generated by automatically aligning original items and annotated occurrences from broadcast radio, estimating time-scale factor and exact stream position, cutting occurrences, and unstretching them to synchronize with originals. *(p.3)*

## Figures of Interest
- **Fig. 1 (p.2):** Search post-processing: confirmed detection when multiple nearest-neighbor code timestamps align to the same item, and no detection when they do not.
- **Fig. 2 (p.2):** Short-term filter profiles comparing rectangular filters and cosine filters.
- **Fig. 3 (p.3):** Energy-peak anchoring process: energy mean, plateau, detected peaks, regular frames, and anchored frames.
- **Fig. 4 (p.3):** Miss rate under pitch shift for rectangular vs cosine filters and `k = 1, 5, 20`; cosine filters consistently reduce misses.
- **Fig. 5 (p.4):** Miss rate under time shifts up to `H_L/2 = 0.25 s`, showing synchronization sensitivity.
- **Fig. 6 (p.4):** Distribution of distances between nearest item and occurrence frames; energy sync concentrates distances below 50 ms and reduces median distance from 125 ms to 33 ms.

## Results Summary
Cosine filters substantially improve pitch-shifted code search; at 94% pitch shift and `k = 20`, miss rate drops from 64.0% to 38.5%, a roughly 40% relative gain. Time-shift evaluation shows frame synchronization is a major issue: for `k = 1`, miss rate rises from 14.8% with no time shift to 30% at the average regular-frame offset `H_L/4 = 125 ms` and up to 50% at `H_L/2 = 0.25 s`. Energy synchronization shifts the nearest-frame distance distribution toward short offsets, reducing median distance from 125 ms to 33 ms. On a 240-hour real-world broadcast corpus, baseline AudioPrint reports 94.0% RES, cosine filters improve this to 96.2%, and cosine filters plus energy synchronization reach 98.0% with 2.0% false rejection and 0.0% false alarm. *(p.3-p.4)*

## Limitations
- The paper does not report the full distance metric or normalization used for the 36-dimensional code nearest-neighbor search; it refers to prior work for more detail. *(p.1-p.2)*
- Search parameters `P` and `Q` are defined conceptually but not numerically specified. *(p.2)*
- Energy synchronization cannot provide precision below the short-term hop size `H_S = 25 ms`. *(p.4)*
- The pitch-shift experiment evaluates code-level nearest-neighbor miss rates rather than full end-to-end item detection on all transformations. *(p.3)*
- Future work is left for additional robustness to noise and time stretching. *(p.4)*

## Arguments Against Prior Work
- Philips-style 32-bit sub-band energy differences and Shazam-style peak pairs are described as compact and effective but not the focus of AudioPrint's longer temporal modeling. *(p.1)*
- The previous onset-based synchronization scheme improved alignment but required external onset detection, adding substantial computation; the paper's timing table shows onset sync at 3297 ms versus 1438 ms regular and 1497 ms energy sync. *(p.2-p.3)*
- Regular frames have uniformly distributed offsets relative to unknown occurrence times, yielding an average nearest-code distance of `H_L/4 = 125 ms`, which produces high miss rates. *(p.2, p.4)*
- Rectangular filters are criticized because pitch shift can abruptly move energy between adjacent bands. *(p.2)*

## Design Rationale
- AudioPrint uses a large temporal scope of a few seconds because it directly models evolution of audio characteristics over time in one code, unlike methods that model instantaneous properties with more codes. *(p.1)*
- Sone/log-like scaling is used because it approximates human loudness perception and makes common linear filtering appear as a constant offset. *(p.2)*
- Cosine filters are chosen because smooth overlap converts pitch-shift effects into gradual energy changes rather than discontinuous band switches. *(p.2)*
- Energy synchronization is chosen over onset synchronization because it uses already-computed AudioPrint short-term band energies and therefore adds nearly no computational cost. *(p.2-p.3)*
- Anchoring detected energy peaks to regular frame offsets keeps the same number of frames and maintains global frame homogeneity over time. *(p.3)*

## Testable Properties
- A baseline AudioPrint implementation should produce 36-dimensional codes from `D_S = 6` short-term bands and `D_L = 6` long-term bands. *(p.2)*
- Long-frame computation should use `L_L = 2 s` and `H_L = 0.5 s`; short-term STFT should use `L_S = 100 ms` and `H_S = 25 ms`. *(p.1-p.2)*
- Energy sync should compute frame-energy maxima from `E(m) = (1/D_S) sum_k B_k(m)`, normalize over a 20-frame sliding window, and use a 7-frame local-maxima window. *(p.2-p.3)*
- Energy synchronization should have runtime near regular frames: about 1497 ms versus 1438 ms for a 5 minute sample, not the 3297 ms onset-sync cost. *(p.3)*
- On the real-world corpus, cosine filters plus energy sync should reach about 98.0% RES with 2.0% FR and 0.0% FA. *(p.4)*
- Energy synchronization should reduce median nearest item/occurrence frame distance from roughly 125 ms to roughly 33 ms on SyncOccur. *(p.4)*

## Relevance to Project
This is a direct AudioPrint implementation paper. It specifies the core representation dimensions, time constants, search post-processing structure, and two robustness improvements that are cheap enough for production systems: cosine bands and energy-peak frame anchoring. It is especially useful if this repository aims to reimplement or reverse-engineer the IRCAM AudioPrint design rather than only generic landmark hashing.

## Open Questions
- [ ] What exact nearest-neighbor metric and quantization/index structure are used for the 36-dimensional AudioPrint code?
- [ ] What values of `P`, `Q`, and `k` are used in the final real-world evaluation?
- [ ] How should cosine-filter Bark bands be parameterized at frequencies beyond the figure's displayed range?
- [ ] Does energy synchronization remain stable under heavy additive noise or reverberation, which the authors leave for future work?
- [ ] How much of the 98.0% RES depends on the proprietary Yacast corpus characteristics versus the public SyncOccur corpus?

## Related Work Worth Reading
- Haitsma and Kalker 2002 for Philips robust sub-band fingerprints. *(p.5)*
- Wang 2003 for Shazam-style peak-pair search. *(p.5)*
- Fenet, Richard, and Grenier 2011 for scalable pitch-shift robust audio fingerprints. *(p.5)*
- Ramona and Peeters 2011 for the earlier AudioPrint system based on onset synchronization. *(p.5)*
- Ramona et al. 2012 for public audio identification evaluation framework and broadcast monitoring corpus context. *(p.5)*

## Provenance
Read via local page images generated from `paper.pdf`: `pngs/page-000.png` through `pngs/page-004.png`. The PDF was retrieved from the user-supplied direct URL; the HTTPS host failed with TLS/cipher errors, so the same path was downloaded over HTTP as the retriever fallback.

## Collection Cross-References

### Already in Collection
- [A Highly Robust Audio Fingerprinting System](../Haitsma_2002_RobustAudioFingerprinting/notes.md) - cited as the Philips robust 32-bit sub-band energy-difference fingerprint predecessor.
- [An Industrial-Strength Audio Search Algorithm](../Wang_2003_IndustrialStrengthAudioSearch/notes.md) - cited as the Shazam peak-pair industrial search baseline.
- [Content-based Identification of Audio Material Using MPEG-7 Low Level Description](../Allamanche_2001_Content-BasedIdentificationAudio/notes.md) - cited as the Fraunhofer/MPEG-7 vector-quantization identification line.
- [A Novel Audio Fingerprinting Method Robust to Time Scale Modification and Pitch Shifting](../Zhu_2010_NovelAudioFingerprintingMethod/notes.md) - cited as a spectrogram-image method robust to time-scale modification and pitch shifting.

### New Leads (Not Yet in Collection)
- Fenet, Richard, and Grenier (2011) - "A scalable audio fingerprint method with robustness to pitch-shifting" - pitch-shift robust predecessor from the same broader research line.
- Moravec and Cox (2011) - "A comparison of extended fingerprint hashing and locality sensitive hashing for binary audio fingerprints" - binary fingerprint search comparison.
- Ramona and Peeters (2011) - "Audio identification based on spectral modeling of bark-bands energy and synchronization through onset detection" - prior AudioPrint system with onset synchronization.
- Zwicker and Terhardt (1980) - critical-band rate and bandwidth formula used for Bark-scale band design.
- Robel (2006), Bello et al. (2005), and Ramona/Peeters (2011 DAFx) - onset detection and alignment references behind the synchronization comparison and SyncOccur construction.
- Ramona et al. (2012) - public audio identification evaluation framework for broadcast monitoring.

### Supersedes or Recontextualizes
- (none)

### Cited By (in Collection)
- [Panako - A Scalable Acoustic Fingerprinting System Handling Time-Scale and Pitch Modification](../Six_2014_PanakoScalableAcousticFingerprinting/notes.md) - cites AudioPrint as an Audfprint comparison baseline.
- [Robust Quad-Based Audio Fingerprinting](../Sonnleitner_2016_RobustQuad-BasedAudioFingerprinting/notes.md) - cites AudioPrint as a cost-less synchronization fingerprinting baseline.
- [Landmark-Based Audio Fingerprinting for DJ Mix Monitoring](../Sonnleitner_2016_Landmark-BasedAudioFingerprinting/notes.md) - cites AudioPrint/Audfprint as a comparison baseline in DJ-mix monitoring.

### Conceptual Links (not citation-based)
- [Robust Frequency-Based Audio Fingerprinting](../Dupraz_2010_RobustFrequency-BasedAudioFingerprinting/notes.md) - strong connection: both add low-cost robustness mechanisms to frequency-based fingerprints; Dupraz handles speed-induced frequency scaling in short peak fingerprints, while AudioPrint handles pitch-shifted band-energy leakage and frame-position synchronization.
- [Panako - A Scalable Acoustic Fingerprinting System Handling Time-Scale and Pitch Modification](../Six_2014_PanakoScalableAcousticFingerprinting/notes.md) - moderate connection: both are transform-robust classical systems, but AudioPrint uses dense Bark-band temporal spectra plus synchronized frame positions while Panako uses sparse Constant-Q peak triplet hashes with explicit time/pitch transform recovery.
- [Robust Quad-Based Audio Fingerprinting](../Sonnleitner_2016_RobustQuad-BasedAudioFingerprinting/notes.md) - moderate connection: both aim at stronger robustness than Shazam-style landmarks, but AudioPrint improves dense code construction and synchronization while Qfp uses continuous geometric quad hashes and verification.
- [A Novel Audio Fingerprinting Method Robust to Time Scale Modification and Pitch Shifting](../Zhu_2010_NovelAudioFingerprintingMethod/notes.md) - moderate connection: both address pitch/time transformations, but Zhu treats spectrograms as images for SIFT matching while AudioPrint smooths band filters and adjusts frame anchoring inside a compact code pipeline.
