---
title: "Robust Frequency-Based Audio Fingerprinting"
authors: "Elsa Dupraz and Gael Richard"
year: 2010
venue: "ICASSP"
doi_url: null
pages: 4
---

# Robust Frequency-Based Audio Fingerprinting

## One-Sentence Summary
This paper extends a short-duration frequency-peak audio fingerprint by adding speed-change normalization plus candidate preselection/ranking, reducing search cost while preserving robustness to additive noise and speed changes up to 5%. *(p.1, p.4)*

## Problem Addressed
Frequency-based fingerprints can identify very short excerpts and resist noise/compression, but database matching is expensive and small frequency shifts caused by speed changes can severely reduce accuracy. Longer fingerprints can reduce ambiguity but increase response time and lose the ability to identify short events; the authors instead keep 1 s query fingerprints and improve matching. *(p.1)*

## Key Contributions
- Adds a speed-change robustness unit that estimates a constant frequency shift factor before time-difference matching. *(p.2)*
- Adds candidate preselection and ranking strategies that reduce the number of reference fingerprints searched. *(p.2)*
- Evaluates the system on 303-file and 1772-file music databases under noise and speed-change conditions. *(p.3)*
- Reports candidate ranking reducing mean response time on ID_1772 from 9.1 s to 2.0 s while increasing recognition from 90% to 98%. *(p.3)*

## Study Design
- **Type:** Algorithm evaluation on music excerpt databases. *(p.3)*
- **Population:** ID_303 has 303 files; ID_1772 has 1772 files. Both contain 10 s music excerpts from rock, pop, jazz, rap, metal, and classical genres sampled at 16 kHz. *(p.3)*
- **Intervention(s):** Candidate preselection, candidate ranking, and speed-change robustness modules are added to the frequency-based fingerprint baseline. *(p.2-p.3)*
- **Comparator(s):** The authors compare against their own implementation of the original sinusoidal-modeling algorithm [7], plus variants without ranking or speed-change normalization. *(p.1, p.3-p.4)*
- **Primary endpoint(s):** Recognition rate and mean response time. *(p.3)*
- **Secondary endpoint(s):** True-positive/false-positive behavior under 5% speed change and recognition under additive white Gaussian noise. *(p.4)*
- **Follow-up:** Not applicable; this is a static retrieval benchmark. *(p.3-p.4)*

## Methodology
The system extracts predominant spectral peaks from overlapping Fourier analysis frames, stores each fingerprint as a set of localized frequency peaks, and matches a query fingerprint against references by finding common frequencies, accumulating time differences, scoring the strongest time-difference count, and applying a decision threshold. The paper adds a frequency-ratio estimator for speed changes and two database-search accelerators: preselection by common-frequency count and ranking by common-frequency overlap. *(p.1-p.2)*

## Key Equations / Statistical Models

$$
f_r \in [f_c - T_f, f_c + T_f]
$$

Where: `f_c` is a peak frequency from the test/query fingerprint, `f_r` is a peak frequency from a reference fingerprint, and `T_f` is the chosen frequency tolerance for associating peaks. *(p.2)*

$$
\hat{K}_{c,r} = \frac{f_c}{f_r}
$$

Where: `\hat{K}_{c,r}` is the estimated speed/frequency shift associated with one matched test/reference frequency pair. *(p.2)*

$$
O(N \times n)
$$

Where: `N` is the number of reference fingerprints and `n` is the number of peaks in the fingerprint to identify. This is the initial matching complexity because many references are compared even when they cannot be selected. *(p.2)*

$$
O(N_s \times n)
$$

Where: `N_s` is the number of selected reference candidates after preselection; the reduction comes from `N_s` being much smaller than `N`. *(p.2-p.3)*

## Parameters

| Name | Symbol | Units | Default | Range | Page | Notes |
|------|--------|-------|---------|-------|------|-------|
| Analysis window duration | - | ms | 64 | - | 1,3 | Used for Fourier-domain fingerprint extraction with 50% overlap. |
| Analysis window overlap | - | percent | 50 | - | 1 | Overlap for fingerprint extraction. |
| Successive-frame group duration | - | s | 1 | - | 1 | `L` successive frames are grouped to form a short query fingerprint. |
| Number of frames per 1 s query | L | frames | 30 | - | 1 | `L = 30` for the 1 s unlabeled signal. |
| Retained salient peaks in query fingerprint | n | peaks | 100 | - | 3 | Query uses 100 peaks, twice as many peaks per second as the reference. |
| Retained peaks in 10 s reference | n | peaks | 500 | - | 3 | About 50 peaks/s for reference fingerprints. |
| Reference excerpt duration | - | s | 10 | - | 3 | One reference fingerprint per 10 s extract. |
| Query segment duration | - | s | 1 | - | 3 | One randomly selected 1 s segment is used for identification. |
| Audio sampling rate | - | kHz | 16 | - | 3 | Database excerpts sampled at 16 kHz. |
| Frequency association tolerance | T_f | Hz or bin units | chosen | - | 2 | Tolerance used to associate `f_c` and `f_r`; exact numeric value is not reported. |
| Preselection ratio example | - | percent | 30 | 0-60 | 2-3 | Selected candidates must have at least the specified percentage of their peak frequencies in common with the query. |
| Noise SNR levels | SNR | dB | - | 10, 20 | 3-4 | Additive white Gaussian noise experiments. |
| Speed-change test factor | - | percent | 5 | 1-5 | 3-4 | Test signals are accelerated or slowed by up to 5%. |
| Test machine CPU | - | GHz | 2.4 | - | 3 | Intel Core 2 Duo used for mean response-time measurements. |
| Test machine RAM | - | GB | 1.98 | - | 3 | Non-optimized Matlab implementation. |

## Effect Sizes / Key Quantitative Results

| Outcome | Measure | Value | CI | p | Population/Context | Page |
|---------|---------|-------|----|---|--------------------|------|
| Preselection recognition | Recognition rate | 99% | - | - | ID_303, 0% preselection | 3 |
| Preselection recognition | Recognition rate | 97% | - | - | ID_303, 30% preselection | 3 |
| Preselection recognition | Recognition rate | 95% | - | - | ID_303, 40% preselection | 3 |
| Preselection recognition | Recognition rate | 93% | - | - | ID_303, 50% preselection | 3 |
| Preselection recognition | Recognition rate | 82% | - | - | ID_303, 60% preselection | 3 |
| Preselection response time | Mean response time | 7.9 s | - | - | ID_303, 0% preselection | 3 |
| Preselection response time | Mean response time | 6.7 s | - | - | ID_303, 30% preselection | 3 |
| Preselection response time | Mean response time | 3.1 s | - | - | ID_303, 40% preselection | 3 |
| Preselection response time | Mean response time | 2.5 s | - | - | ID_303, 50% preselection | 3 |
| Preselection response time | Mean response time | 1.2 s | - | - | ID_303, 60% preselection | 3 |
| Candidate ranking recognition | Recognition rate | 98% | - | - | ID_1772, with ranking, preceded by 50% preselection | 3 |
| Candidate ranking response time | Mean response time | 2.0 s | - | - | ID_1772, with ranking, preceded by 50% preselection | 3 |
| No-ranking recognition | Recognition rate | 90% | - | - | ID_1772, without ranking | 3 |
| No-ranking response time | Mean response time | 9.1 s | - | - | ID_1772, without ranking | 3 |
| Speed-change robustness | True positive | 98% | - | - | ID_303, 0% speed change | 4 |
| Speed-change robustness | False positive | 2% | - | - | ID_303, 0% speed change | 4 |
| Speed-change robustness | True positive | 96% | - | - | ID_303, 1% speed change | 4 |
| Speed-change robustness | False positive | 4% | - | - | ID_303, 1% speed change | 4 |
| Speed-change robustness | True positive | 89% | - | - | ID_303, 5% speed change | 4 |
| Speed-change robustness | False positive | 11% | - | - | ID_303, 5% speed change | 4 |

## Methods & Implementation Details
- Fingerprint extraction first transforms the signal to the Fourier domain using 64 ms windows with 50% overlap. Predominant peaks are extracted for each frame and grouped across `L` successive frames. *(p.1)*
- The query/unlabeled signal uses `L = 30` successive frames, corresponding to 1 s; the reference database can be fingerprinted from part of a file or the full audio, while identification uses only 1 s of query audio. *(p.1)*
- Fingerprint size is reduced by retaining only the `n` most salient peaks across the grouped frames. The paper notes that reference and query fingerprints can use different peak counts. *(p.1)*
- Baseline matching identifies common peak frequencies between query and reference fingerprints under tolerance `T_f`, builds a table of time differences between peaks at the same frequency, and scores the match by the maximum count of any observed time difference. *(p.2)*
- Identification is granted when the score exceeds a predefined threshold; otherwise the next reference fingerprint is tried. *(p.2)*
- Speed-change normalization assumes a constant multiplicative shift `K` of all frequencies. Candidate frequency pairs produce `\hat{K}_{c,r} = f_c/f_r`; an overall `\hat{K}` is accepted if the same value appears more often than a threshold. *(p.2)*
- Once `\hat{K}` is accepted, all query peak frequencies are multiplied by `\hat{K}` before normal fingerprint matching. *(p.2)*
- Candidate preselection first counts frequencies that are more frequent in a reference than in the query, then keeps only references whose fingerprints share at least a chosen percentage of common frequencies with the query. *(p.2)*
- Candidate ranking orders references by their number of common frequencies with the query and searches in that order until the matching threshold is reached. This avoids hard discarding references with few common frequencies but high match scores. *(p.2)*
- Experimental protocol builds one reference fingerprint per 10 s extract, then randomly selects a 1 s query segment and treats retrieval of the original 10 s extract as positive. A match localized inside the correct 10 s extract also counts as positive, so the authors call the evaluation slightly conservative because precise segment localization is not evaluated. *(p.3)*

## Figures of Interest
- **Fig. 1 (p.2):** Full comparison pipeline: common-frequency extraction, speed-change robustness unit, time differences, score, and decision.
- **Fig. 2 (p.2):** Search pipeline with preselection, ranking, and fingerprint-by-fingerprint comparison.
- **Fig. 3 (p.4):** Recognition rate under no noise, 20 dB SNR, and 10 dB SNR, with and without ranking.
- **Fig. 4 (p.4):** Original algorithm true-positive/false-positive curve under 5% speed change, showing no satisfactory threshold operating point.

## Results Summary
Preselection alone reduces response time but degrades accuracy as the preselection ratio rises; for example, ID_303 drops from 99% recognition at 0% preselection to 82% at 60% preselection while response time drops from 7.9 s to 1.2 s. Candidate ranking is more favorable: on ID_1772, ranking with a light 50% preselection reaches 98% recognition and 2.0 s mean response time versus 90% and 9.1 s without ranking. Noise robustness remains acceptable even at 10 dB SNR, around 70% correct identification for 1 s fingerprints. Under speed changes, the original algorithm has poor threshold behavior, but the proposed speed-change unit reaches 96% true positives at 1% speed change and 89% at 5% speed change. *(p.3-p.4)*

## Limitations
- The evaluation databases are much smaller than the largest industrial audio fingerprint databases; the authors explicitly state that future work should scale the approach to very large databases. *(p.3-p.4)*
- ID_1772 is used only for candidate-ranking evaluation because implementation complexity made full candidate-selection/ranking-free evaluation burdensome. *(p.3)*
- The implementation is non-optimized Matlab on a modest CPU/RAM configuration, so response times are useful for relative comparisons rather than production throughput estimates. *(p.3)*
- Performance under adverse conditions such as low SNR background music identification or highly reverberant environments is left for future improvement. *(p.4)*
- Exact thresholds for `T_f`, accepting `\hat{K}`, and decision scoring are referenced to prior work rather than fully specified in this short ICASSP paper. *(p.2)*

## Arguments Against Prior Work
- Energy-difference, spectral-magnitude, MPEG-7, sinusoidal-onset, and related spectro-temporal fingerprints can be highly accurate but degrade under additive noise, compression, or speed changes. *(p.1)*
- Traditional longer fingerprints reduce ambiguity but increase response latency and cannot identify short events. *(p.1)*
- Sinusoidal-model fingerprints can be accurate with short durations but have two drawbacks: high database-search complexity and sensitivity to small frequency-content shifts induced by speed changes. *(p.1)*
- Hard preselection based only on common-frequency count can eliminate correct candidates, especially in adverse conditions where the true pair has few common frequencies. *(p.3)*

## Design Rationale
- Keeping 1 s query fingerprints preserves short-event identification and low-latency use cases. *(p.1)*
- Frequency-ratio speed normalization is cheaper than a full database search and fits the observed effect of speed changes as a constant frequency scaling. *(p.2)*
- Ranking is preferred over hard preselection because correct candidates with few common frequencies can still be tested if high-ranked candidates fail. *(p.2-p.3)*
- A light preselection before ranking is used on ID_1772 for complexity reasons, keeping ranking efficient while avoiding the severe accuracy drop of aggressive hard preselection. *(p.3)*

## Testable Properties
- A query fingerprint extracted from 1 s of audio should contain 100 retained peaks under the paper's evaluation settings. *(p.3)*
- A reference fingerprint for a 10 s excerpt should contain 500 retained peaks under the paper's evaluation settings. *(p.3)*
- With candidate ranking on ID_1772, mean response time should be about 2.0 s and recognition about 98% in the reported Matlab benchmark. *(p.3)*
- On ID_303 with 60% preselection, response time should improve to about 1.2 s but recognition should drop to about 82%. *(p.3)*
- Under a 5% speed change using the proposed speed-change unit, true positives should be around 89% and false positives around 11%. *(p.4)*
- Without the speed-change unit, a 5% speed-change ROC should lack a satisfactory operating threshold because high true positive coincides with high false positive. *(p.4)*

## Relevance to Project
This paper is directly relevant to audioprint because it gives implementation-level knobs for a short-query frequency-peak fingerprint: peak counts, frame grouping, frequency-ratio speed correction, candidate preselection, and ranking. It is especially useful for building a classical baseline that can trade database-search cost against recall while keeping 1 s query support.

## Open Questions
- [ ] What numeric tolerance `T_f` and `\hat{K}` acceptance threshold were used in the experiments?
- [ ] How does the candidate-ranking approach scale when the reference database grows from thousands to millions of tracks?
- [ ] Can the speed-change unit be made robust to pitch-shift without tempo change, or does it assume speed and pitch change together?
- [ ] What exact score threshold produced Table 3's true-positive/false-positive points?

## Related Work Worth Reading
- Cano et al. 2005 review for audio fingerprinting architecture and system taxonomy. *(p.4)*
- Haitsma and Kalker 2002 for robust subfingerprint hashing and speed-change resistant variants. *(p.4)*
- Wang 2003 for sparse landmark hashing and industrial audio search. *(p.4)*
- Betser, Collen, and Rault 2007/2008 for the underlying sinusoidal-model audio identification approach. *(p.4)*
- Bellettini and Mazzini 2008 for pitch-shifted automatic recognition. *(p.4)*

## Provenance
Read via local page images generated from `paper.pdf`: `pngs/page-000.png` through `pngs/page-003.png`. The PDF was retrieved from the user-supplied direct URL using the paper-retriever fallback path after the installed metadata resolver failed on the PDF URL.

## Collection Cross-References

### Already in Collection
- [A Review of Audio Fingerprinting](../Cano_2005_ReviewAudioFingerprinting/notes.md) - cited as the broad survey of audio fingerprinting approaches and requirements.
- [A Highly Robust Audio Fingerprinting System](../Haitsma_2002_RobustAudioFingerprinting/notes.md) - cited as a robust energy-difference fingerprinting predecessor and as a speed-change resistant comparison line through the Haitsma/Kalker family of work.
- [Content-based Identification of Audio Material Using MPEG-7 Low Level Description](../Allamanche_2001_Content-BasedIdentificationAudio/notes.md) - cited as an MPEG-7 descriptor based identification predecessor.
- [An Industrial-Strength Audio Search Algorithm](../Wang_2003_IndustrialStrengthAudioSearch/notes.md) - cited for Shazam-style sparse-peak industrial audio search.

### New Leads (Not Yet in Collection)
- Laroche (2001) - "Process for identifying audio content" - patent reference for audio-content identification.
- Pinquier and Andre-Obrecht (2004) - "Jingle detection and identification in audio documents" - jingle-identification predecessor.
- Betser, Collen, and Rault (2007) - "Audio identification using sinusoidal modelling, and application to jingle detection" - the sinusoidal-model system extended by this paper.
- Betser (2008) - "Modelisation sinusoidales et applications a l'indexation sonore" - thesis background for the sinusoidal-model fingerprint.
- Bellettini and Mazzini (2008) - "Reliable automatic recognition for pitch-shifted audio" - pitch-shifted recognition reference.
- Haitsma and Kalker (2003) - "Speed-change resistant audio fingerprinting using auto-correlation" - speed-change robustness predecessor not currently collected.

### Supersedes or Recontextualizes
- (none)

### Cited By (in Collection)
- [Robust Quad-Based Audio Fingerprinting](../Sonnleitner_2016_RobustQuad-BasedAudioFingerprinting/notes.md) - cites this paper as a playback-speed and pitch-scale robustness baseline in the trajectory toward stronger transform-invariant peak geometry.
- [Landmark-Based Audio Fingerprinting for DJ Mix Monitoring](../Sonnleitner_2016_Landmark-BasedAudioFingerprinting/notes.md) - cites this paper as a playback-speed and pitch-scale robustness baseline for DJ-mix monitoring comparisons.

### Conceptual Links (not citation-based)
- [AudioPrint: An Efficient Audio Fingerprint System Based on a Novel Cost-Less Synchronization Scheme](../Ramona_2013_AudioPrintEfficientAudioFingerprint/notes.md) - strong connection: both come from the IRCAM/Telecom ParisTech line and address low-cost robustness additions to frequency-based fingerprints; Dupraz estimates global speed/frequency shifts for 1 s peak fingerprints, while Ramona/Peeters smooth band filters and anchor frame positions for AudioPrint codes.
- [Audio fingerprinting based on normalized spectral subband centroids](../Seo_2005_AudioFingerprintingNormalizedSpectral/notes.md) - moderate connection: both are compact frequency-domain classical fingerprints with explicit robustness tests for speed changes, but Seo uses normalized spectral subband centroids and stochastic thresholding while Dupraz uses peak-frequency time-difference matching plus speed normalization.
- [Panako - A Scalable Acoustic Fingerprinting System Handling Time-Scale and Pitch Modification](../Six_2014_PanakoScalableAcousticFingerprinting/notes.md) - moderate connection: both target speed/time-scale sensitivity in classical fingerprints, but Panako encodes transform recovery into Constant-Q peak triplets whereas Dupraz adds a frequency-ratio correction to a sinusoidal peak matcher.
