---
title: "Landmark-Based Audio Fingerprinting for DJ Mix Monitoring"
authors: "Reinhard Sonnleitner, Andreas Arzt, Gerhard Widmer"
year: 2016
venue: "Proceedings of the 17th International Society for Music Information Retrieval Conference"
doi_url: "https://doi.org/10.5281/zenodo.1417008"
pages: "185-191"
---

# Landmark-Based Audio Fingerprinting for DJ Mix Monitoring

## One-Sentence Summary
This paper evaluates Audfprint, Panako, and a quad-based fingerprinting method on real DJ mixes, showing that DJ monitoring stresses both robustness and specificity and that the quad-based method performs best, especially when verification is active. *(p.185-p.190)*

## Problem Addressed
DJ mixes contain pitch shifting, tempo modification, cross-fading, beat matching, and added effects that are more severe and more combined than ordinary radio/TV broadcast monitoring distortions. Automated systems must identify played reference tracks when present, but also avoid false claims during mix portions whose tracks are absent from the reference database. *(p.185)* The paper targets revenue-distribution monitoring for discotheque DJ performances, where false revenue assignment is a practical failure mode. *(p.185)*

## Key Contributions
- Evaluates three landmark-based systems, Audfprint, Panako, and Qfp, on real DJ-mix recordings instead of synthetic modifications alone. *(p.185-p.188)*
- Publishes a Creative Commons mixotic DJ-mix dataset with reference tracks and song-border annotations to support future evaluations. *(p.185-p.187)*
- Defines a second evaluation case for "not identifiable" mix regions where the reference track is absent, adding specificity as a key metric for DJ monitoring. *(p.188)*
- Shows that Qfp has substantially higher accuracy, precision, and specificity than Audfprint and Panako on the tested datasets. *(p.188-p.190)*
- Demonstrates that Qfp verification is crucial for specificity, while range-query neighborhood settings trade accuracy against precision/specificity. *(p.189)*

## Study Design
- **Type:** Comparative algorithm evaluation on annotated DJ mixes. *(p.185-p.188)*
- **Population:** Two datasets: a private disco set and a public CC-licensed mixotic set. Disco has 8 mixes, 148 played tracks, 92 referenced played tracks, 18,720 referenced seconds, and 7,420 non-referenced seconds. Mixotic has 10 mixes, 143 played tracks, 118 referenced played tracks, 34,217 referenced seconds, and 6,803 non-referenced seconds. *(p.186)*
- **Intervention(s):** Each method processes non-overlapping 20-second query snippets extracted from DJ mixes. *(p.187)*
- **Comparator(s):** Audfprint, Panako v1.4, and Qfp with standard settings; Qfp is also evaluated without verification (`Q^v`) and with reduced range-query neighborhood (`Q^e`). *(p.187-p.189)*
- **Primary endpoint(s):** Accuracy and precision on identifiable portions, specificity on non-identifiable portions. *(p.188)*
- **Follow-up:** Not applicable; this is an offline benchmark. *(p.185-p.190)*

## Methodology
The data is split into non-overlapping 20-second query snippets. Snippets are created from DJ mixes using SoX with switches to prevent clipping, then converted into `.wav` files. Each tested method processes every snippet. For comparability, the reported match file ID is assigned to the whole 20-second query, even when Qfp or Audfprint can report only the exact matching subrange. *(p.187)*

Evaluation is performed at one-second resolution against ground truth. For every second of a DJ mix, the authors check whether the query result is correct. They distinguish `C1`, identifiable regions where a song is present in the reference database, from `C2`, not-identifiable regions where no database reference exists. `C1` uses `TP`, `FP`, and `FN`; there are no true negatives in `C1`, so `TP + FP + FN = N`. `C2` uses `TN` and `FP` to measure whether systems correctly abstain from false matches. *(p.188)*

The compared methods are all landmark-based but differ in representation. Audfprint uses quantized hash fingerprints built from pairs of spectral peaks, with hashes described by the time-frequency position of the first peak and its distance to the second peak. Panako uses Constant-Q event triplets, robust to small time and pitch scale modifications and capable of reporting scale changes. Qfp uses non-isotropic scale-invariant quad descriptors over tuples of two-dimensional point coordinates, range queries against a spatial index, and a verification stage that rejects false matches unless expected spectral peaks also occur in the query. *(p.187)*

## Key Equations / Statistical Models

$$
Accuracy = \frac{TP}{TP + FP + FN} = \frac{TP}{N}
$$

Where `TP` is seconds correctly identified, `FP` is seconds assigned to a wrong track, `FN` is seconds with no reported result despite an identifiable reference, and `N` is identifiable seconds. *(p.188)*

$$
Precision = \frac{TP}{TP + FP}
$$

Where precision measures the proportion of reported identifications that are correct; high precision means few false positives. *(p.188)*

$$
Specificity = \frac{TN}{TN + FP}
$$

Where `TN` is seconds where no result is produced and the reference track is absent, and `FP` is seconds where a system reports a match despite no reference being present. *(p.188)*

## Parameters

| Name | Symbol | Units | Default | Range | Page | Notes |
|------|--------|-------|---------|-------|------|-------|
| Query snippet length | - | seconds | 20 | fixed | p.187 | Non-overlapping queries from DJ mixes. |
| Evaluation resolution | - | seconds | 1 | fixed | p.188 | Ground truth comparison per second of mix audio. |
| Disco mixes | - | mixes | 8 | - | p.186 | Private discotheque recordings. |
| Disco played tracks | - | tracks | 148 | - | p.186 | Across all disco mixes. |
| Disco referenced played tracks | - | tracks | 92 | - | p.186 | Played tracks present in reference database. |
| Disco referenced audio | + | seconds | 18720 | - | p.186 | Seconds with database reference present. |
| Disco non-referenced audio | - | seconds | 7420 | - | p.186 | Seconds with no reference track in database. |
| Mixotic mixes | - | mixes | 10 | - | p.186 | Public CC-licensed DJ mixes. |
| Mixotic played tracks | - | tracks | 143 | - | p.186 | Across all mixotic mixes. |
| Mixotic reference database tracks | - | tracks | 723 | - | p.186 | Collected references for mixotic evaluation. |
| Mixotic referenced played tracks | - | tracks | 118 | - | p.186 | Actually played and present in reference DB. |
| Mixotic referenced audio | + | seconds | 34217 | - | p.186 | Seconds with database reference present. |
| Mixotic non-referenced audio | - | seconds | 6803 | - | p.186 | Seconds with no reference track in database. |
| Extended reference database | - | full-length songs | 430000 | - | p.189 | Almost entire Jamendo corpus, Qfp-only test. |
| Qfp reduced pitch neighborhood | - | descriptor distance | 0.001 | - | p.189 | Reduced from 0.0035. |
| Qfp reduced time neighborhood | - | descriptor distance | 0.001 | - | p.189 | Reduced from 0.012. |

## Effect Sizes / Key Quantitative Results

| Outcome | Measure | Value | CI | p | Population/Context | Page |
|---------|---------|-------|----|---|--------------------|------|
| Audfprint, disco identifiable | accuracy | 0.419 | - | - | `TP=7838`, `FP=7440`, `FN=3442` | p.188 |
| Audfprint, disco identifiable | precision | 0.513 | - | - | Disco C1 | p.188 |
| Audfprint, disco non-identifiable | specificity | 0.487 | - | - | `TN=3611`, `FP=3809` | p.188 |
| Panako, disco identifiable | accuracy | 0.247 | - | - | `TP=4624`, `FP=5596`, `FN=8500` | p.188 |
| Panako, disco identifiable | precision | 0.452 | - | - | Disco C1 | p.188 |
| Panako, disco non-identifiable | specificity | 0.746 | - | - | `TN=5539`, `FP=1881` | p.188 |
| Qfp, disco identifiable | accuracy | 0.741 | - | - | `TP=13879`, `FP=1253`, `FN=3588` | p.188 |
| Qfp, disco identifiable | precision | 0.917 | - | - | Disco C1 | p.188 |
| Qfp, disco non-identifiable | specificity | 0.942 | - | - | `TN=6996`, `FP=424` | p.188 |
| Qfp no verification, disco | accuracy / precision / specificity | 0.765 / 0.904 / 0.888 | - | - | `Q^v` | p.188-p.189 |
| Qfp reduced neighborhood, disco | accuracy / precision / specificity | 0.183 / 0.957 / 0.999 | - | - | `Q^e` | p.188-p.189 |
| Audfprint, mixotic identifiable | accuracy | 0.637 | - | - | `TP=21783`, `FP=10233`, `FN=2201` | p.188 |
| Audfprint, mixotic identifiable | precision | 0.680 | - | - | Mixotic C1 | p.188 |
| Audfprint, mixotic non-identifiable | specificity | 0.255 | - | - | `TN=1735`, `FP=5068` | p.188 |
| Panako, mixotic identifiable | accuracy | 0.360 | - | - | `TP=12326`, `FP=16181`, `FN=5710` | p.188 |
| Panako, mixotic identifiable | precision | 0.432 | - | - | Mixotic C1 | p.188 |
| Panako, mixotic non-identifiable | specificity | 0.349 | - | - | `TN=2371`, `FP=4432` | p.188 |
| Qfp, mixotic identifiable | accuracy | 0.876 | - | - | `TP=29985`, `FP=1262`, `FN=2970` | p.188 |
| Qfp, mixotic identifiable | precision | 0.959 | - | - | Mixotic C1 | p.188 |
| Qfp, mixotic non-identifiable | specificity | 0.927 | - | - | `TN=6304`, `FP=499` | p.188 |
| Qfp no verification, mixotic | accuracy / precision / specificity | 0.889 / 0.948 / 0.647 | - | - | `Q^v` | p.188-p.189 |
| Qfp reduced neighborhood, mixotic | accuracy / precision / specificity | 0.570 / 0.982 / 0.987 | - | - | `Q^e` | p.188-p.189 |
| Qfp extended DB, disco standard evaluation | accuracy / precision / specificity | 0.69 / 0.80 / 0.71 | - | - | 430,000-song DB | p.189 |
| Qfp extended DB, mixotic standard evaluation | accuracy / precision / specificity | 0.83 / 0.87 / 0.56 | - | - | 430,000-song DB, impacted by duplicate song | p.189 |
| Qfp extended DB, respecting reported start/end | accuracy / precision / specificity | 0.60 / 0.88 / 0.89 | - | - | Disco | p.189 |
| Qfp extended DB, respecting reported start/end | accuracy / precision / specificity | 0.76 / 0.93 / 0.80 | - | - | Mixotic | p.189 |

## Methods & Implementation Details
- Audfprint hashes spectral-peak pairs and looks query hashes up in a reference hash table; matched hashes with constant peak-time offset identify the reference audio and query location. *(p.187)*
- Panako transforms audio to Constant-Q time-frequency coordinates and extracts triplets that are robust to small time and pitch scale changes; it is evaluated here as version 1.4. *(p.187)*
- Qfp uses non-isotropic scale-invariant quad descriptors over 2-D point-coordinate tuples, range queries over a spatial data structure, and a verification stage requiring spectral peaks around candidate matches to appear in the query. *(p.187)*
- The authors use Audfprint and Panako as published, without tuning to DJ mixes, because their standard parameters were reported suitable for general use. Qfp uses the same parameters as prior work, with runtime-only improvements that do not affect identification results. *(p.187)*
- No temporal smoothing is applied to per-query results; the paper evaluates raw identification performance of each individual query. *(p.188)*
- The evaluation penalizes a method if it returns the correct track ID but assigns it to the full 20-second query when only part of that query overlaps the referenced song; later extended-database analysis shows results can change if start/end positions are respected. *(p.187-p.189)*

## Figures of Interest
- **Table 1 (p.186):** Dataset properties for eight disco mixes and ten mixotic mixes, including played tracks, referenced tracks, referenced seconds, and non-referenced seconds.
- **Table 2 (p.188):** Main result table for Audfprint, Panako, Qfp, Qfp without verification, and Qfp with reduced range-neighborhood.
- **Fig 1 (p.190):** Query visualization for mixotic set-ID 222 from seconds 1500-4300. Audfprint and Panako produce scattered predictions; Qfp produces cleaner trajectories over successive queries. TP/TN are above the horizontal line and FP/FN below it.

## Results Summary
Qfp is the strongest tested method. On disco it reaches 0.741 accuracy, 0.917 precision, and 0.942 specificity; on mixotic it reaches 0.876 accuracy, 0.959 precision, and 0.927 specificity. Audfprint and Panako both have substantially lower precision and specificity, with Panako especially low in identifiable accuracy and Audfprint especially poor at abstaining when the track is absent. *(p.188-p.189)*

Verification improves Qfp specificity. Turning verification off yields comparable or slightly higher accuracy and precision, but lowers mixotic specificity from 0.927 to 0.647. Reducing the range-query neighborhood strongly raises precision and specificity but sharply lowers accuracy, especially on disco where accuracy drops to 0.183. *(p.188-p.189)*

The extended 430,000-song Jamendo test shows Qfp remains usable but suffers more false positives. The mixotic result is partly affected by a duplicate song in the DJ mix and Jamendo corpus: Qfp finds "Aksumatiq - Scamos" in the extended corpus, but the evaluation counts it as false positive because the ground truth marks it absent. *(p.189)*

## Limitations
Song-border annotations cannot be exact because DJ transitions include long fades and homogeneous track transitions. *(p.186-p.187)* The evaluation assigns an entire 20-second query to a reported match file ID for comparability, even though some systems can report a narrower matching interval; this can understate performance around boundaries or partial-query matches. *(p.187-p.189)* The authors do not tune Audfprint or Panako to the task, which is reasonable for general-use comparison but may not show their best possible DJ-mix performance. *(p.187)* The authors also note that duplicates in large reference corpora complicate false-positive interpretation. *(p.189)*

## Arguments Against Prior Work
- Existing robust systems are often evaluated on synthetic or standard degradations, but DJ mixes combine tempo, pitch, fades, beat matching, effects, and missing-reference periods in ways that expose false positives. *(p.185-p.186)*
- Audfprint descriptors are described as too general for this task, leading it to claim matches in many non-reference cases. *(p.189)*
- Panako's triplets are more specific than Audfprint's descriptors, but still produce lower accuracy, precision, and specificity than Qfp on both datasets. *(p.188-p.189)*

## Design Rationale
- Use real DJ mixes because manually crafted synthetic test cases cannot fully reflect combinations of DJ manipulations. *(p.185)*
- Use specificity as a primary metric because royalty allocation requires abstention when the correct track is absent from the reference database. *(p.185-p.188)*
- Evaluate without smoothing so the benchmark measures raw query-level identification behavior and does not hide method-level confusions. *(p.188)*
- Favor Qfp because it couples robust quad descriptors with verification, making its fingerprints specific enough to avoid many false matches while remaining robust to DJ transformations. *(p.187-p.189)*

## Testable Properties
- A benchmark implementation should split mixes into non-overlapping 20-second snippets and score outputs at one-second resolution. *(p.187-p.188)*
- Identifiable regions must be evaluated with `Accuracy = TP / (TP + FP + FN)` and `Precision = TP / (TP + FP)`. *(p.188)*
- Non-identifiable regions must be evaluated with `Specificity = TN / (TN + FP)`. *(p.188)*
- Qfp verification should improve specificity substantially relative to the no-verification ablation, especially on mixotic. *(p.188-p.189)*
- Shrinking Qfp range neighborhoods should increase precision/specificity but reduce accuracy. *(p.188-p.189)*
- A system suitable for DJ-monitoring revenue allocation must optimize false-positive avoidance, not only top-1 recognition on present-reference excerpts. *(p.185-p.190)*

## Relevance to Project
This is directly relevant to audioprint as an evaluation blueprint for real-world monitoring: it adds absent-reference specificity and boundary-aware DJ-mix annotations to the usual recognition-accuracy story. It also clarifies that robust fingerprinting backends need verification or abstention logic, not only transformation-tolerant candidate generation.

## Open Questions
- [ ] How much would Audfprint and Panako improve with DJ-specific parameter tuning? *(p.187)*
- [ ] How should duplicate songs or alternate releases be represented in ground truth so correct duplicate matches are not counted as false positives? *(p.189)*
- [ ] Can temporal smoothing improve deployment performance without hiding the raw false-positive behavior that matters for evaluation? *(p.188-p.190)*
- [ ] Which DJ effects or effect combinations most often prevent correct identification? The authors propose collecting software/controller timestamps to answer this. *(p.190)*

## Related Work Worth Reading
- Wang (2003), "An industrial-strength audio search algorithm," for Shazam-style landmark hashing. *(p.191)*
- Six and Leman (2014), "Panako - a scalable acoustic fingerprinting system handling time-scale and pitch modification," for the Constant-Q triplet system evaluated here. *(p.191)*
- Sonnleitner and Widmer (2016), "Robust quad-based audio fingerprinting," for the full Qfp method and parameter study. *(p.191)*
- Zhu et al. (2010), "A novel audio fingerprinting method robust to time scale modification and pitch shifting," for spectrogram/SIFT local descriptors. *(p.191)*

## Collection Cross-References

### Already in Collection
- [A Review of Audio Fingerprinting](../Cano_2005_ReviewAudioFingerprinting/notes.md) - cited as an overview of audio fingerprinting requirements and system families.
- [An Industrial-Strength Audio Search Algorithm](../Wang_2003_IndustrialStrengthAudioSearch/notes.md) - cited as the Shazam-style landmark-hashing representative and as the basis for Audfprint-style peak-pair hashing.
- [Panako - A Scalable Acoustic Fingerprinting System Handling Time-Scale and Pitch Modification](../Six_2014_PanakoScalableAcousticFingerprinting/notes.md) - cited and evaluated as the Constant-Q triplet system.
- [Robust Quad-Based Audio Fingerprinting](../Sonnleitner_2016_RobustQuad-BasedAudioFingerprinting/notes.md) - cited as the full Qfp method whose DJ-monitoring behavior is evaluated here.
- [A Novel Audio Fingerprinting Method Robust to Time Scale Modification and Pitch Shifting](../Zhu_2010_NovelAudioFingerprintingMethod/notes.md) - cited as a spectrogram/SIFT image-descriptor method for robust music identification.

### New Leads (Not Yet in Collection)
- Baluja and Covell (2007) - "Audio fingerprinting: Combining computer vision & data stream processing" - predecessor to Waveprint-style image/data-stream fingerprinting.
- Indyk and Motwani (1998) - approximate nearest-neighbor theory for range/near-neighbor search.
- Lang et al. (2010) - "Astrometry.net: Blind astrometric calibration of arbitrary astronomical images" - inspiration for geometric quad matching.
- Malekesmaeili and Ward (2014) - local fingerprinting approach for audio copy detection.

### Now in Collection (previously listed as leads)
- [Robust Frequency-Based Audio Fingerprinting](../Dupraz_2010_RobustFrequency-BasedAudioFingerprinting/notes.md) - playback-speed and pitch-scale robustness baseline that adds frequency-ratio speed correction plus candidate ranking to a short peak-frequency matcher.
- [AudioPrint: An Efficient Audio Fingerprint System Based on a Novel Cost-Less Synchronization Scheme](../Ramona_2013_AudioPrintEfficientAudioFingerprint/notes.md) - Audfprint/AudioPrint comparison baseline that improves dense Bark-band temporal codes with cosine filters and energy-based frame synchronization.
- [SIFT-based local spectrogram image descriptor: a novel feature for robust music identification](../Zhang_2015_SIFT-basedLocalSpectrogramImage/notes.md) - spectrogram-image SIFT descriptor baseline for robust music identification under time stretching, pitch shifting, and time scaling; useful as an image-feature comparison point for landmark systems evaluated on DJ mixes.

### Cited By (in Collection)
- (none found)

### Supersedes or Recontextualizes
- [Panako - A Scalable Acoustic Fingerprinting System Handling Time-Scale and Pitch Modification](../Six_2014_PanakoScalableAcousticFingerprinting/notes.md) - recontextualizes Panako's pitch/time-scale robustness under DJ-mix monitoring where absent-reference specificity is poor.
- [Robust Quad-Based Audio Fingerprinting](../Sonnleitner_2016_RobustQuad-BasedAudioFingerprinting/notes.md) - recontextualizes Qfp as not only robust to synthetic transformations but also substantially stronger than Audfprint and Panako on real DJ mixes.

### Conceptual Links (not citation-based)
- [Waveprint: Efficient wavelet-based audio fingerprinting](../Baluja_2008_WaveprintEfficientWavelet-basedAudio/notes.md) - moderate connection: both inherit computer-vision retrieval ideas for audio fingerprints, but this paper shifts the evaluation target from forced-choice distorted snippets to DJ-monitoring with absent-reference specificity.
- [A Novel Audio Fingerprinting Method Robust to Time Scale Modification and Pitch Shifting](../Zhu_2010_NovelAudioFingerprintingMethod/notes.md) - moderate connection: Zhu and Zhang-style SIFT spectrogram descriptors are part of the image-feature lineage that motivates robust landmark/image matching, while this paper evaluates scalable landmark systems on DJ mixes.
- [An Industrial-Strength Audio Search Algorithm](../Wang_2003_IndustrialStrengthAudioSearch/notes.md) - moderate connection: both use landmark-style audio identification, but DJ monitoring adds the requirement to abstain during non-referenced portions rather than always returning the strongest matching song.
