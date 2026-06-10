---
title: "Identifying 'Cover Songs' with Chroma Features and Dynamic Programming Beat Tracking"
authors: "Daniel P. W. Ellis and Graham E. Poliner"
year: 2007
venue: "IEEE International Conference on Acoustics, Speech and Signal Processing (ICASSP)"
doi_url: null
pages: 4
---

# Identifying 'Cover Songs' with Chroma Features and Dynamic Programming Beat Tracking

## One-Sentence Summary
This paper gives a compact cover-song retrieval pipeline: dynamic-programming beat tracking, per-beat 12-bin chroma extraction using instantaneous-frequency spectral peaks, exhaustive chroma transposition, whole-song cross-correlation over beat skew, high-pass filtering of correlation profiles, and reciprocal peak scoring. *(p.1-p.4)*

## Problem Addressed
The task is to find alternate performances of the same underlying song or piece despite changes in tempo, instrumentation, key, local structure, and style. The authors focus on matching the same piece rather than generic genre/style/instrumentation similarity, because cover versions may retain melody and lyrics while changing many low-level signal statistics. *(p.1)*

## Key Contributions
- Beat-synchronous representation: one feature vector per detected beat, so moderate tempo changes are normalized away when both versions share the same beat phase. *(p.1-p.2)*
- 12-dimensional chroma features that fold all octaves into semitone bins, emphasizing melody and harmonic accompaniment while reducing octave/register sensitivity. *(p.1-p.2)*
- Direct whole-song matching by cross-correlating beat-by-chroma matrices over relative beat skew and all 12 chroma rotations, then using a high-pass-filtered correlation peak as the distance. *(p.1-p.3)*
- Evaluation on a 15-pair development set, a 94-pair personal-collection test set, and the MIREX 2006 cover-song evaluation. *(p.3-p.4)*

## Study Design
- **Type:** Algorithm/prototype evaluation for cover-song retrieval. *(p.3-p.4)*
- **Population:** Development set of 15 pop-music cover pairs extracted from the uspop2002 duplicate-title subset; test set of 94 cover pairs from personal collections; MIREX 2006 evaluation with 30 songs, 11 versions each, giving 330 test songs. *(p.3-p.4)*
- **Intervention(s):** Beat-synchronous chroma matching with variants for chroma features, filtering breakpoints, tempo candidates, and matching strategy. *(p.2-p.4)*
- **Comparator(s):** P-Chroma peak-picking chroma, two-tempo variants, 120 BPM bias, and MIREX 2006 competing systems. *(p.3-p.4)*
- **Primary endpoint(s):** Accuracy for the 94-pair test set; MRR and number of covers identified for MIREX 2006. *(p.4)*
- **Secondary endpoint(s):** Development-set correctness and top-10 retrieval ranking. *(p.3-p.4)*
- **Follow-up:** Not applicable.

## Methodology
Audio is first converted to an onset-strength signal sampled at 250 Hz. The beat tracker estimates a global tempo by autocorrelating onset strength with a log-time Gaussian preference window, then dynamic programming finds the beat-time sequence that jointly optimizes onset strength at each beat and transition spacing consistent with the global tempo. Beat-synchronous chroma vectors are then computed using instantaneous-frequency spectral components, aggregated per beat, adjusted for tuning offset, and compared between songs by cross-correlation over beat skew and transposition. *(p.2-p.3)*

## Key Equations / Statistical Models

No full formal equations are printed in the paper, but the implementation-implied scoring model is:

$$
d(A,B)=\frac{1}{\max_{\tau,r}\operatorname{HPF}_{0.1}(\operatorname{corr}(C_A,\operatorname{rot}_r(C_B)))[\tau]}
$$

Where `C_A` and `C_B` are beat-by-12 chroma matrices, `r` is one of 12 semitone rotations, `tau` is relative beat skew, `corr` is length-normalized cross-correlation, and `HPF_0.1` is a high-pass filter on the cross-correlation function with a 3 dB point at 0.1 rad/sample. This equation is reconstructed from the described scoring procedure, not printed as an equation. *(p.2-p.3)*

## Parameters

| Name | Symbol | Units | Default | Range | Page | Notes |
|------|--------|-------|---------|-------|------|-------|
| Onset-strength sample rate | - | Hz | 250 | - | 2 | Beat-tracker onset envelope sampling rate. |
| Mel-spectrogram channels | - | channels | 40 | - | 2 | Onset strength uses first-order differences along time in a log-magnitude 40-channel Mel spectrogram. |
| High-pass cutoff for onset strength | - | Hz | 0.5 | - | 2 | Removes slowly varying gain offsets in the onset-strength signal. |
| Beat tempo preference center | - | BPM | variable | 24-120 | 2 | Center of tempo preference window was varied to obtain metrical hierarchy segmentations. |
| Tempo transition search window | - | ratio | - | 0.5x-2.0x target period | 2 | Candidate predecessor beat times are searched around half to double the target beat period. |
| Chroma dimensions | - | bins | 12 | 12 semitones/octave | 1-2 | One chroma bin per semitone class, all octaves folded. |
| Tuning correction | - | semitones | 0 | +/-0.5 | 2 | Frequency-to-chroma mapping is adjusted per piece so the strongest spectral peak lines up with a chroma center. |
| Transposition rotations | r | semitones | all | 12 rotations | 1-3 | Cross-correlation is performed for every possible chroma rotation. |
| Beat skew search | tau | beats | all | -500 to +500 shown | 3 | Figure 2 illustrates relative beat skews from -500 to +500 beats. |
| Correlation high-pass 3 dB point | - | rad/sample | 0.1 | - | 3 | Emphasizes sharp local maxima and suppresses broad correlations from dominant chroma bins. |
| Development pairs | - | pairs | 15 | - | 3 | Manual cover pairs from uspop2002 duplicate names. |
| Test pairs | - | pairs | 94 | - | 3 | Personal-collection cover pairs; many compare live and studio performances. |
| MIREX 2006 songs | - | songs | 30 | - | 4 | 11 versions per song, 330 test songs. |
| MIREX 2006 maximum possible covers | - | covers | 3300 | - | 4 | Total possible cover tracks across query lists. |

## Effect Sizes / Key Quantitative Results

| Outcome | Measure | Value | CI | p | Population/Context | Page |
|---------|---------|-------|----|---|--------------------|------|
| Standard system test accuracy | Accuracy | 59% | - | - | 94-pair test set | 4 |
| Standard system reciprocal rank | MRR | 0.63 | - | - | 94-pair test set | 4 |
| P-Chroma test accuracy | Accuracy | 29% | - | - | 94-pair test set | 4 |
| P-Chroma reciprocal rank | MRR | 0.40 | - | - | 94-pair test set | 4 |
| Two-tempos test accuracy | Accuracy | 35% | - | - | 94-pair test set | 4 |
| Two-tempos reciprocal rank | MRR | 0.50 | - | - | 94-pair test set | 4 |
| 120 BPM test accuracy | Accuracy | 51% | - | - | 94-pair test set | 4 |
| 120 BPM reciprocal rank | MRR | 0.53 | - | - | 94-pair test set | 4 |
| MIREX covers identified | Count | 761 | - | significant vs all others | MIREX 2006, 330 queries | 4 |
| MIREX mean reciprocal rank | MRR | 0.49 | - | significant vs all others | MIREX 2006 | 4 |
| Next-best MIREX covers identified | Count | 365 | - | - | MIREX 2006 competing system | 4 |
| Next-best MIREX mean reciprocal rank | MRR | 0.22 | - | - | MIREX 2006 competing system | 4 |

## Methods & Implementation Details
- Compute onset strength from positive first-order time differences in a log-magnitude 40-channel Mel spectrogram, summed across frequency after discarding negative differences. *(p.2)*
- Remove slow gain variations in the onset-strength signal with a high-pass filter at about 0.5 Hz. *(p.2)*
- Estimate approximate global tempo by autocorrelating onset strength, applying a Gaussian log-time tempo preference window, and choosing the largest windowed-autocorrelation period. *(p.2)*
- Use dynamic programming over candidate beat times; local score is onset strength at the beat, transition score favors spacing near the global tempo, and the predecessor table enables backtrace of the best beat path. *(p.2)*
- Represent each recording as a 12-by-number-of-beats matrix of normalized chroma vectors. *(p.1-p.2)*
- Use instantaneous frequency/phase derivative within FFT bins instead of coarse FFT-bin-to-chroma mapping, retaining only components up to 1 kHz for chroma extraction. *(p.2)*
- Adjust per-piece frequency-to-chroma mapping by up to +/-0.5 semitones so a strong peak aligns exactly with a chroma bin center. *(p.2)*
- Cross-correlate whole beat-chroma matrices over all relative beat skews and all 12 chroma rotations; normalize by shorter segment length so correlations are bounded between zero and one. *(p.3)*
- Suppress broad, spurious correlations from dominant chroma bins by high-pass filtering the cross-correlation profile; final distance is reciprocal of the high-pass-filtered peak. *(p.3)*
- Optional two-tempo representation includes the original track and a double-beat-length version around 120 BPM, but this hurt accuracy in their test table. *(p.3-p.4)*

## Figures of Interest
- **Fig. 1 (p.2):** Mel spectrogram, onset strength, per-frame chroma, and per-beat chroma for the first 20 seconds of Elliott Smith's "Drink Up Baby"; illustrates syncopation between strong onsets and perceived beats.
- **Fig. 2 (p.3):** Beat-chroma matrices and cross-correlation for two versions of "Between the Bars"; shows raw broad correlation and high-pass-filtered sharp local peak after +2 semitone transposition.

## Results Summary
The authors' standard system returned 59% top-1 accuracy and 0.63 MRR on the 94-pair test set. P-Chroma, two-tempo, and 120 BPM variants underperformed the standard system. In MIREX 2006, an earlier version identified 761 covers with MRR 0.49; the next-best system found 365 covers with MRR 0.22, and significance testing indicated the system was superior to all other submissions. *(p.4)*

## Limitations
The approach is computationally expensive for large databases because query-by-direct-comparison initially took up to 30 seconds per pair; a 100x speedup was achieved but still constrains database size. Matching can fail when feature extraction tracks different musical relations, such as one version producing twice as many beats per phrase as another. Whole-song cross-correlation rewards long aligned passages but does not explicitly handle strong structural reordering or missing sections. *(p.3-p.4)*

## Arguments Against Prior Work
- Systems that collapse signal statistics across time lose sequential melodic/harmonic content that is crucial for covers. *(p.1)*
- Time-insensitive feature-distribution models are faster and typical for artist classification, but they are poorly matched to cover-song retrieval where order matters. *(p.1-p.4)*
- Fragment-based matching required slow tuning of fragment sizes; whole-piece cross-correlation was simpler and performed better in the authors' experiments. *(p.2)*

## Design Rationale
- Beat-synchronous features are chosen to absorb tempo differences while preserving the number of beats in common phrases. *(p.1-p.2)*
- Chroma folding is chosen because cover versions tend to preserve tonal material more than instrumentation or register. *(p.1-p.2)*
- Instantaneous-frequency chroma is chosen because coarse FFT-bin mapping blurs low-frequency pitch classes; only spectral components up to 1 kHz worked best. *(p.2)*
- High-pass filtering the correlation function is chosen because genuine matches produce narrow local maxima, while unrelated or weakly related tracks can produce broad correlations from dominant chroma bins. *(p.3)*
- Exhaustive 12-rotation matching is chosen to handle key transposition without relying on a separate key-estimation stage. *(p.1-p.3)*

## Testable Properties
- The beat tracker should produce one chroma vector per beat and preserve a phrase's beat count across cover versions when the beat phase is comparable. *(p.1-p.2)*
- Chroma extraction should use 12 semitone bins and correct tuning offsets within +/-0.5 semitones. *(p.2)*
- Whole-song correlation should search all 12 chroma rotations. *(p.1-p.3)*
- Correlation high-pass filtering should reduce broad background slopes while retaining sharp local peaks around true alignments. *(p.3)*
- On the 94-pair test set, the standard system should be close to 59% accuracy and 0.63 MRR if reimplemented with the same data and defaults. *(p.4)*
- On the MIREX 2006 task, the method should identify substantially more covers and produce higher MRR than the competing systems reported in the paper. *(p.4)*

## Relevance to Project
This is a compact classical cover-song baseline for audioprint work when exact fingerprinting is too brittle. It specifies a deployable path for beat-level chroma fingerprints, transposition-invariant scoring, and correlation-based retrieval, but it also makes clear that direct pairwise scoring needs indexing or fragment dictionaries before it can scale.

## Open Questions
- [ ] What exact dynamic-programming beat-tracker parameters and weights were used beyond the qualitative description?
- [ ] How was the 100x speedup implemented, and can its dictionary/index-term plan be recovered from related LabROSA code?
- [ ] How sensitive is performance to the "only components up to 1 kHz" chroma decision on modern music catalogs?
- [ ] Can high-pass correlation peak scoring be turned into a sublinear candidate-generation index for large collections?

## Related Work Worth Reading
- Bartsch and Wakefield 2001 for chroma-based chorus matching. *(p.4)*
- Muller, Kurth, and Clausen 2005 for chroma-based statistical audio matching. *(p.4)*
- Tsai, Yu, and Wang 2005 for query-by-example cover retrieval with similar melodies. *(p.4)*
- Ellis 2006 MIREX beat-tracking description for implementation details of the dynamic-programming beat tracker. *(p.4)*

## Collection Cross-References

### Already in Collection
- [Audio Matching via Chroma-Based Statistical Features](../Muller_2005_AudioMatchingChroma/notes.md) — cited as a chroma-statistical audio matching predecessor; Muller et al. use longer-window CENS statistics, while Ellis and Poliner use beat-synchronous chroma and whole-song cross-correlation for cover retrieval.

### New Leads (Not Yet in Collection)
- Bartsch and Wakefield (2001) — "To catch a chorus: Using chroma-based representations for audio thumbnailing" — relevant for chroma representations and chorus/summary matching.
- Tsai, Yu, and Wang (2005) — "A query-by-example technique for retrieving cover versions of popular songs with similar melodies" — relevant as a melody-oriented cover retrieval comparator.
- Gomez (2006) — "Tonal description of polyphonic audio for music content processing" — relevant for chroma/tonal feature extraction details.
- Ellis (2006) — "Beat tracking with dynamic programming" — relevant for the beat tracker only summarized in this paper.

### Supersedes or Recontextualizes
- [Chroma Binary Similarity and Local Alignment Applied to Cover Song Identification](../Serra_2008_ChromaBinarySimilarity/notes.md) — recontextualizes this paper as a strong baseline, then shows that 36-bin HPCP, OTI transposition, binary similarity, and local alignment outperform the beat-synchronous whole-song cross-correlation approach.

### Cited By (in Collection)
- [Chroma Binary Similarity and Local Alignment Applied to Cover Song Identification](../Serra_2008_ChromaBinarySimilarity/notes.md) — cites this paper as the direct cross-correlation/beat-synchronous chroma baseline for cover-song identification.
- [Large-Scale Cover Song Recognition Using Hashed Chroma Landmarks](../Bertin-Mahieux_2011_HashedChromaLandmarks/notes.md) — cites this paper as the chroma + alignment/correlation predecessor that motivates replacing direct pairwise comparison with hash retrieval at million-song scale.
- [Large-Scale Cover Song Recognition Using the 2D Fourier Transform Magnitude](../Bertin-Mahieux_2012_Large-ScaleCoverSongRecognition/notes.md) — cites this paper as an earlier chroma/beat-tracking cover-recognition baseline before the 2DFTM fixed-vector approach.

### Conceptual Links (not citation-based)
- [Audio Matching via Chroma-Based Statistical Features](../Muller_2005_AudioMatchingChroma/notes.md) — both papers use chroma sequences to match different performances; Muller et al. smooth and downsample into CENS features for classical matching, while Ellis and Poliner align beat-synchronous chroma across cover versions.
- [Echoprint: An Open Music Identification Service](../Ellis_2011_EchoprintOpenMusic/notes.md) — later Ellis work moves from chroma-vector analysis toward onset-timing hashes and indexed lookup for exact music identification, contrasting cover-version similarity with scalable identification.
