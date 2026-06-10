---
title: "Waveprint: Efficient wavelet-based audio fingerprinting"
authors: "Shumeet Baluja, Michele Covell"
year: 2008
venue: "Pattern Recognition"
doi_url: "https://doi.org/10.1016/j.patcog.2008.05.006"
pages: 10
note: "Page images read from the Google-hosted PDF whose title page reads Content Fingerprinting Using Wavelets."
---

# Waveprint: Efficient wavelet-based audio fingerprinting

## One-Sentence Summary
Waveprint builds robust audio fingerprints by converting overlapping spectrogram slices into sparse top-wavelet signatures, compressing them with MinHash, retrieving candidates with LSH, and enforcing temporal consistency with dynamic programming. *(p.1-p.6)*

## Problem Addressed
Naive audio or spectrogram comparison fails when query and reference audio differ in bit representation, compression, equalization, recording quality, codec, timing offset, speed, or playback channel. The system must identify short snippets without watermarks or exact alignment, and must scale to large databases while using compact memory. *(p.1)*

## Key Contributions
- Introduces Waveprint, a content fingerprinting system that uses computer-vision-style wavelet image retrieval on audio spectrogram snippets. *(p.1-p.2)*
- Uses only the signs/locations of top wavelet coefficients, then MinHash, to make sparse bit-vector signatures compact and robust to small audio degradations. *(p.3-p.4)*
- Uses LSH over MinHash signatures to avoid full comparison against the database, then scores remaining candidates by exact byte-level agreement and temporal track constraints. *(p.4-p.6)*
- Reports 97.9% forced-choice retrieval accuracy on a 10,000-song database with 60-second query snippets under multiple distortions. *(p.7-p.9)*

## Study Design
- **Type:** Algorithmic retrieval benchmark with forced-choice identification. *(p.6)*
- **Population:** 10,000-song database, average song duration 3.5 minutes; 1000 independent probe snippets with distortions equally represented. *(p.6, p.9)*
- **Intervention(s):** Query snippets degraded by offset, echo, equalization, MP3, GSM-AMR, structured noise, speed changes, and time-scale changes. *(p.6)*
- **Comparator(s):** Ke's extension of Haitsma/Kalker-style audio fingerprinting, including original and modified variants. *(p.9)*
- **Primary endpoint(s):** Correct song selected in a forced-choice task over 10,000 equally probable songs; random chance is 0.01%. *(p.6)*
- **Secondary endpoint(s):** Memory use and computation measured as full comparisons required per probe snippet, plus speed relative to real time. *(p.7-p.9)*

## Methodology
The database path converts each song to a spectrogram, extracts 371 ms spectral images at a fixed database stride, keeps top wavelet coefficients, binarizes the sparse representation, applies the same MinHash permutations used later for probing, and inserts subfingerprints into LSH hash tables. Query processing repeats the same feature extraction but uses random overlapping query segments rather than uniform segments to avoid unlucky alignment. Candidate subfingerprints are retrieved from LSH bins, filtered by a minimum vote threshold, scored by Hamming/byte agreement against the query subfingerprint, and accumulated across time. *(p.2-p.5)*

## Key Equations / Statistical Models

$$
Sim(v_1, v_2) = \frac{a}{a + b + c}
$$
Where `a` is the number of bit positions where both vectors contain 1, `b` positions where vector 1 is 1 and vector 2 is 0, and `c` positions where vector 1 is 0 and vector 2 is 1; positions where both are 0 are ignored because sparse-vector zeros dominate. *(p.3)*

$$
P(first\_one\_occurrence(v_1) = first\_one\_occurrence(v_2)) = \frac{a}{a + b + c}
$$
Where a random known permutation of bit positions is applied, and the first position with a 1 is the MinHash value. Repeating the process `p` times produces the signature. *(p.3-p.4)*

$$
Memory = O(l N M / s) + O(l b) + O((p + \alpha) N M / s) + Temporal\_Constraint\_Overhead
$$
Where `l` is the number of hash tables, `N` is number of songs, `M` is average song length, `s` is database stride, `b` is bins per hash table, `p` is MinHash signature length, and `alpha` is bookkeeping storage tying a fingerprint to its song position. *(p.9)*

## Parameters

| Name | Symbol | Units | Default | Range | Page | Notes |
|------|--------|-------|---------|-------|------|-------|
| Spectral image duration | 11.6*w | ms | 371 | - | p.2 | Spectral image length, using 11.6 ms frame spacing. |
| Spectrogram frame stride | - | ms | 11.6 | - | p.2 | Slices are 371 ms long and taken every 11.6 ms before spectral-image extraction. |
| Frequency bins | - | bins | 32 | 318 Hz-2 kHz | p.2 | Log-spaced frequency bins chosen because coarse frequency sampling makes exact band edges less important. |
| Retained wavelets | t | wavelets | 200 | 50-800 | p.3, p.7 | Top-magnitude wavelets retained; too many reduce sparsity, too few lose signal. |
| MinHash signature length | p | bytes / permutations | 100 | 0-255 per byte | p.4, p.9 | Each MinHash value is 0-255 and can be stored in 1 byte. |
| Hash tables | l | tables | 20 | 20-25 best operating points | p.7-p.9 | LSH partitions the subfingerprint into `l` subvectors. |
| Hash bins | b | bins | 100,000 | - | p.9 | Used for Waveprint-1 memory estimate. |
| Database stride, Waveprint-1 | s | seconds | 0.9 | - | p.7, p.9 | Larger stride lowers memory; Waveprint-1 still keeps 97.9% accuracy. |
| Query duration, Waveprint-1 | y | seconds | 60 | 10-60 | p.7-p.9 | Longer queries improve accuracy. |
| Query stride, Waveprint-1 | d | ms | 46 | - | p.7 | Smaller query stride increases comparisons and accuracy. |
| Vote threshold, Waveprint-1 | v | percent | 7 | - | p.7 | Candidate must receive enough LSH votes. |
| Hash tables, Waveprint-2 | l | tables | 25 | - | p.7 | More hashes than Waveprint-1. |
| Vote threshold, Waveprint-2 | v | percent | 17 | - | p.7 | 17% voting equals 5 votes in the described setting. |
| Echo delay | - | ms | 100 | - | p.6 | Echo retains 90% of original signal level. |
| Echo gain | - | percent | 90 | - | p.6 | Relative to original signal level. |
| Linear speed modification | - | percent | 2 | -2 to +2 | p.6 | Playback speed changed up or down by 2%. |
| Time-scale modification | - | percent | 10 | -10 to +10 | p.6 | Tempo changed without changing pitch. |
| Dynamic programming tempo cone | - | percent | 10 | +/-10 | p.6 | Allows global tempo changes in temporal matching. |
| Max matches retained per subfingerprint | - | candidates | 20 | fewer if less pass criteria | p.6 | Limits dynamic-programming state growth. |

## Effect Sizes / Key Quantitative Results

| Outcome | Measure | Value | CI | p | Population/Context | Page |
|---------|---------|-------|----|---|--------------------|------|
| Best operating accuracy | forced-choice accuracy | 97.9% | - | - | 10,000-song database, best operating curve | p.7 |
| Lower-compute operating accuracy | forced-choice accuracy | 97.5% | - | - | Waveprint-2 point, nearly 1/13 computation and <20% more memory than Waveprint-1 | p.7-p.8 |
| Full test, Waveprint-1 10 sec | accuracy | 94.3% | - | - | All distortions, 10-second probe | p.9 |
| Full test, Waveprint-1 30 sec | accuracy | 96.5% | - | - | All distortions, 30-second probe | p.9 |
| Full test, Waveprint-1 60 sec | accuracy | 97.9% | - | - | All distortions, 60-second probe | p.9 |
| Full test, Waveprint-2 10 sec | accuracy | 89.5% | - | - | All distortions, 10-second probe | p.9 |
| Full test, Waveprint-2 30 sec | accuracy | 96.2% | - | - | All distortions, 30-second probe | p.9 |
| Full test, Waveprint-2 60 sec | accuracy | 97.5% | - | - | All distortions, 60-second probe | p.9 |
| Modified test, Waveprint-1 60 sec | accuracy | 96.9% | - | - | Test set excluding speed/time-scale degradation | p.9 |
| Modified test, Waveprint-2 60 sec | accuracy | 96.9% | - | - | Test set excluding speed/time-scale degradation | p.9 |
| Ke modified 60 sec | accuracy | 90.0% | - | - | Modified test set | p.9 |
| Memory estimate, Waveprint-1 | database size without disk | 47,000 songs | - | - | Standard 2 GB machine | p.9 |
| Memory estimate, Waveprint-2 | database size without disk | 43,000 songs | - | - | Standard 2 GB machine | p.9 |
| Processing speed, 10 sec probe | faster than real time | 286x | - | - | Excludes spectrogram creation | p.9 |
| Processing speed, 30 sec probe | faster than real time | 94x | - | - | Excludes spectrogram creation | p.9 |
| Processing speed, 60 sec probe | faster than real time | 47x | - | - | Excludes spectrogram creation | p.9 |

## Methods & Implementation Details
- Use log-frequency spectrograms with 32 bins between 318 Hz and 2 kHz, because detailed band-edge locations are unlikely to matter under coarse frequency sampling. *(p.2)*
- Extract 371 ms spectral images to preserve temporal structure while avoiding excessive susceptibility to gradual timing changes. *(p.2)*
- Keep only the top `t` wavelets by magnitude and store their signs/positions as a sparse binary vector; do not retain coefficient magnitudes. *(p.3)*
- Use MinHash because it estimates sparse-vector similarity while preserving discrimination over positions where at least one vector has a 1; zeros common to both vectors are uninformative. *(p.3-p.4)*
- Store each spectral image as `p` 8-bit integers after MinHash, making `p > 50` naive full comparison impractical at scale. *(p.4)*
- Partition the MinHash signature into `l` subvectors and index each subvector in one of `l` separate hash tables for LSH retrieval. *(p.4)*
- For a probe subfingerprint, count hash-table votes across matching bins; retain candidates whose vote count meets threshold `v`; if `v = 1` use union, if `v = l` use intersection. *(p.4)*
- Score retained candidates by counting exact byte matches between the query signature and candidate signature; the maximum score is the best match for that spectral image. *(p.5)*
- Simple voting accumulates Hamming similarity per song but ignores temporal order; it rewards reversed local order and tempo-changed sequences equally. *(p.6)*
- Dynamic programming enforces temporal constraints with no local time inversions, no many-to-one probe/database match, and no pairs outside the database-stride tolerance of a +/-10% tempo cone. *(p.6)*
- A* pruning keeps only the top candidate matches per probe subfingerprint and tracks current hypothesized time sequences within each song. *(p.6)*
- The temporal figure of merit normalizes away partial-track length, uses best subfingerprint match plus average sequence match, and adds a small global-tempo-change penalty. *(p.6)*
- Experiments intentionally avoided heuristics such as unequal protection over time to expose general system behavior. *(p.6)*
- The most expensive operation is computing and sorting wavelets, about 90% of cost; the authors expect reuse across successive subfingerprints could speed it by 16-32x. *(p.9-p.10)*

## Figures of Interest
- **Fig. 1 (p.3):** Shows consecutive spectral frames for three songs, with original spectrograms, wavelet magnitudes, and top-200 wavelets. The top wavelets form visually distinctive sparse patterns by song.
- **Fig. 2 (p.5):** End-to-end retrieval architecture: spectral-image extraction, wavelet computation, top-wavelet binarization, MinHash signature, LSH lookup, vote filtering, signature comparison, and dynamic programming.
- **Fig. 3 (p.8):** Memory/computation operating curves for >97% and >50% forced-choice accuracy; labels Waveprint-1 and Waveprint-2 operating points.

## Results Summary
Waveprint-1 reaches 97.9% accuracy on 60-second queries over the full distortion set, while Waveprint-2 reaches 97.5% with substantially less computation. Accuracy improves with longer probes: Waveprint-1 moves from 94.3% at 10 seconds to 97.9% at 60 seconds, and Waveprint-2 from 89.5% to 97.5%. On the modified test set without time-scale and speed-modification degradation, both Waveprint variants reach 96.9% at 60 seconds and outperform Ke's original and modified systems. *(p.7-p.9)*

## Limitations
The reported timing excludes spectrogram creation. The system still had not been scaled to much larger databases in the reported work. The authors identify memory/computation tradeoffs outside the paper's scope, and automatic methods for selecting stable hash-bin and top-wavelet distributions remained future work. *(p.9-p.10)*

## Arguments Against Prior Work
- MFCC/BFCC-style subfingerprints compare frame differences but represent shorter temporal spans than Waveprint and do not exploit the image-like structure of 2D time-frequency data. *(p.1-p.2)*
- Ke's AdaBoost boxlet approach learns 32 rectangular features and then searches within Hamming distance 2, but it depends on learned feature selection and does not use Waveprint's MinHash/LSH sparse-vector retrieval path. *(p.2)*
- DDA/OPCA produces richer noise-tolerant features but assumes distorted training samples are available and requires continuous-valued modeling that Waveprint avoids. *(p.2-p.4)*

## Design Rationale
- Use wavelets because they provide localized multi-resolution support over time and frequency, and image-retrieval work showed wavelet signatures work for degraded images. *(p.2-p.3)*
- Use top wavelet signs instead of coefficients because sparse sign positions carry enough distinctiveness while saving memory. *(p.3)*
- Use MinHash rather than PCA/LDA because the required property is discriminative power across sparse top-wavelet signatures, not descriptive continuous-valued modeling. *(p.4)*
- Use random query segment offsets because fixed query sampling can repeatedly miss well-aligned database samples. *(p.5)*
- Use dynamic programming rather than pure voting because robust retrieval needs temporal coherence and tempo tolerance, not only per-subfingerprint matches. *(p.6)*

## Testable Properties
- A Waveprint implementation should produce sparse binary top-wavelet signatures before MinHash; retaining too many wavelets should reduce sparsity and make MinHash less effective. *(p.3, p.8)*
- Candidate retrieval with `v = 1` must be equivalent to the union of matching LSH-bin candidate sets; `v = l` must be equivalent to their intersection. *(p.4)*
- Waveprint-1 parameters should be `t=200`, `l=20`, `s=0.9 sec`, `y=60 sec`, `d=46 ms`, `v=7%`, and temporal constraints enabled. *(p.7-p.8)*
- Waveprint-2 should change to `l=25` and `v=17%` while leaving other Waveprint-1 parameters unchanged. *(p.7-p.8)*
- Forced-choice accuracy should improve as query duration increases from 10 to 60 seconds. *(p.9)*
- The memory formula should be dominated by hash-table pointers and stored subfingerprints, with temporal constraint overhead minor by comparison. *(p.9)*

## Relevance to Project
This is directly relevant to audioprint as a classical robust audio-fingerprinting design that sits between Haitsma-style compact frame hashes and Shazam-style peak landmarking. It provides concrete implementation parameters for wavelet-derived subfingerprints, MinHash/LSH candidate lookup, and tempo-tolerant temporal verification.

## Open Questions
- [ ] How well do Waveprint signatures behave on modern streaming/audio-codec distortions beyond the paper's MP3-32Kbps and GSM-AMR tests? *(p.6)*
- [ ] Can modern approximate-nearest-neighbor indexes replace the hand-built LSH tables without losing sparse-signature behavior? *(p.4-p.5)*
- [ ] What is the practical speedup from reusing wavelet computations across successive overlapping subfingerprints? *(p.10)*
- [ ] How should hash-bin stability and top-wavelet distributions be automatically selected during database creation? *(p.10)*

## Related Work Worth Reading
- Haitsma and Kalker 2002 for compact BFCC subfingerprints and Hamming-distance matching. *(p.1-p.2, p.10)*
- Ke, Hoiem, and Sukthankar 2005 for AdaBoost-selected spectrogram boxlet features for music identification. *(p.2, p.10)*
- Burgess, Platt, and Jana 2003 for DDA/OPCA noise-tolerant audio features. *(p.2, p.10)* -> NOW IN COLLECTION: [Distortion Discriminant Analysis for Audio Fingerprinting](../Burges_2003_DistortionDiscriminantAnalysis/notes.md)
- Jacobs et al. 1995 for wavelet-based image retrieval that motivates Waveprint's spectral-image treatment. *(p.2-p.3, p.10)*

## Collection Cross-References

### Already in Collection
- [A Highly Robust Audio Fingerprinting System](../Haitsma_2002_RobustAudioFingerprinting/notes.md) - cited as the compact BFCC/subfingerprint baseline that Waveprint extends with longer wavelet-based time-frequency signatures and MinHash/LSH lookup.

### New Leads (Not Yet in Collection)
- Ke, Hoiem, and Sukthankar (2005) - "Computer Vision for Music Identification" - direct AdaBoost/boxlet predecessor that Waveprint builds on.
- Jacobs, Finkelstein, and Salesin (1995) - "Fast Multiresolution Image Querying" - wavelet image-retrieval source for the core Waveprint representation.
- Gionis, Indyk, and Motwani (1999) - "Similarity search in high dimensions via hashing" - LSH theory source for candidate retrieval.
- Cohen et al. (2001) - "Finding interesting associations without support pruning" - MinHash/data-stream signature source.

### Now in Collection (previously listed as leads)
- [Distortion Discriminant Analysis for Audio Fingerprinting](../Burges_2003_DistortionDiscriminantAnalysis/notes.md) - supplies the DDA/OPCA noise-tolerant feature-learning alternative that Waveprint contrasts against its sparse wavelet/MinHash representation.

### Supersedes or Recontextualizes
- (none)

### Cited By (in Collection)
- [Neural Audio Fingerprint for High-Specific Audio Retrieval Based on Contrastive Learning](../Chang_2020_NeuralAudioFingerprintHigh-specific/notes.md) - cites Waveprint as a classical audio-fingerprinting baseline before replacing handcrafted hashes with learned segment embeddings and MIPS.
- [Robust Quad-Based Audio Fingerprinting](../Sonnleitner_2016_RobustQuad-BasedAudioFingerprinting/notes.md) - lists Waveprint as an efficient wavelet-based audio fingerprinting predecessor among robust handcrafted systems.

### Conceptual Links (not citation-based)
- [An Industrial-Strength Audio Search Algorithm](../Wang_2003_IndustrialStrengthAudioSearch/notes.md) - strong connection: both build scalable lookup from compact local audio evidence plus temporal aggregation, but Wang uses sparse peak-pair landmark hashes while Waveprint uses dense spectrogram slices, top wavelets, MinHash, and LSH.
- [Panako - A Scalable Acoustic Fingerprinting System Handling Time-Scale and Pitch Modification](../Six_2014_PanakoScalableAcousticFingerprinting/notes.md) - moderate connection: both address time/speed robustness beyond simple frame hashes, but Panako encodes Constant-Q peak triplets to recover pitch/time-scale while Waveprint uses top-wavelet MinHash signatures plus dynamic-programming temporal constraints.
- [Robust Quad-Based Audio Fingerprinting](../Sonnleitner_2016_RobustQuad-BasedAudioFingerprinting/notes.md) - moderate connection: both use image/geometric retrieval ideas to improve audio fingerprint robustness, but Sonnleitner uses continuous quad hashes and geometric verification while Waveprint uses wavelet signatures and LSH.
- [Neural Audio Fingerprint for High-Specific Audio Retrieval Based on Contrastive Learning](../Chang_2020_NeuralAudioFingerprintHigh-specific/notes.md) - moderate connection: both target robust segment retrieval under degradations, but Chang learns compact L2-normalized embeddings with contrastive augmentation whereas Waveprint hand-engineers sparse wavelet/MinHash signatures.
