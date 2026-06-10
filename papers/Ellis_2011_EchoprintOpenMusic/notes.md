---
title: "Echoprint: An Open Music Identification Service"
authors: "Daniel P. W. Ellis, Brian Whitman, Alastair Porter"
year: 2011
venue: "ISMIR 2011 late-breaking/demo paper"
doi_url: "https://doi.org/10.7916/D8W09G8W"
pages: 2
---

# Echoprint: An Open Music Identification Service

## One-Sentence Summary
Echoprint describes an open-source, open-data music-identification service that replaces chroma-vector analysis with beat-like onset timing hashes, stores those hashes in a Solr-backed inverted index, and ranks candidates by query-document hash count plus time-offset consistency. *(p.1-2)*

## Problem Addressed
The paper targets large-scale music identification for stores and services that need to resolve uploaded or indexed audio against a catalog, adjust poor metadata, and handle over-the-air recordings without relying on The Echo Nest Analyze processing pipeline. The earlier Echo Nest Musical Fingerprint worked for different encodings of the same track but did not handle stronger spectral distortions common in OTA microphone/speaker/room recordings and was computationally expensive when Analyze had not already run. *(p.1)*

## Key Contributions
- Provides an open-source and open-data identification service that generates dozens of hashes per second from microphone or file input and matches them through a large-scale inverted index. *(p.1)*
- Uses relative timing between beat-like onsets detected independently in eight low MPEG-Audio-32 frequency bands, making the fingerprint more robust to channel and noise conditions than detailed chroma vectors. *(p.1)*
- Builds query matching around 60-second indexed document segments, Solr code-term lookup, candidate top-15 retention, and time-offset histogram scoring. *(p.2)*
- Reports practical database scale: 5 GB of index disk per 100,000 tracks, 15 GB of storage per 100,000 tracks, roughly 100 ms query execution after code-string computation, and code computation under 0.1 s on contemporary hardware. *(p.2)*

## Study Design (empirical papers)
- **Type:** Engineering system description with benchmark-style perturbation evaluation. *(p.2)*
- **Population:** Test set of 100,000 reference tracks and 2,000 known non-database tracks. *(p.2)*
- **Intervention(s):** Query manipulations include 30-second WAV, 60-second WAV, recompressed MP3 at unspecified settings, 30-second MP3, and 30-second MP3 at 96 kbps. *(p.2)*
- **Comparator(s):** Probability-of-error weighted by false reject and false accept rates; no direct named system baseline in the reported table. *(p.2)*
- **Primary endpoint(s):** Probability of error `P(E)` from database-weighted false reject and non-database-weighted false accept. *(p.2)*
- **Secondary endpoint(s):** False positives, false negatives, false accepts, true positives, true negatives as ingredients of `P(E)`. *(p.2)*
- **Follow-up:** Not applicable; offline evaluation only. *(p.2)*

## Methodology
The code generator whitens the audio, detects beat-like onsets independently in eight low-frequency bands, hashes pairs of successive inter-onset intervals, stores hashes with their local time, and queries an inverted index. Matching first retrieves document IDs with the most query-code overlaps, then rescoring uses histograms of time-offset differences so matches from different song sections can still be recognized even when absolute offsets differ. *(p.1-2)*

## Key Equations / Statistical Models

$$
P(E)=\left(\frac{D}{D+N} R_r\right)+\left(\frac{N}{D+N} R_a\right)
$$

Where `D` is the database size, `N` is the known non-database set size, `R_r` is false reject rate, and `R_a` is false accept rate. The paper uses `D = 100000` and `N = 2000`. *(p.2)*

$$
R_r=\frac{fp+fn}{tp+fp+fn}
$$

Where `fp` is false positives, `fn` is false negatives, and `tp` is true positives. *(p.2)*

$$
R_a=\frac{fa}{fa+tn}
$$

Where `fa` is false accepts and `tn` is true negatives. *(p.2)*

## Parameters

| Name | Symbol | Units | Default | Range | Page | Notes |
|------|--------|-------|---------|-------|------|-------|
| Onset-analysis frequency bands | - | bands | 8 | - | p.1 | Lowest eight MPEG-Audio-32 bands, nominally 0 to 5512.5 Hz. |
| New-onset threshold multiplier | - | ratio | 1.05 | - | p.1 | Magnitude must exceed exponentially decaying threshold; threshold is then increased to `1.05 * new signal peak`. |
| Target onset rate | - | onset/s/band | 1 | - | p.1 | Adaptive threshold decay rate is adjusted to approach this inter-onset interval target. |
| IOI quantization unit | - | ms | 23.2 | - | p.1 | Successive inter-onset intervals are quantized in these units before hashing. |
| Onsets considered per onset | - | count | 4 | - | p.1 | Each onset is paired with four successors for robustness to spurious or missed onsets. |
| Hashes per onset | - | hashes | 6 | - | p.1 | All possible pairs of successor onsets chosen from four successors. |
| Hash rate | - | hashes/s | 48 | - | p.1 | Approximately `8 bands * 1 onset/s * 6 hashes/onset`. |
| Quantized IOI information | - | bits | 5-6 | - | p.1 | Since onsets are roughly one second apart, `1 / 0.0232 = 43` quantization bins. |
| Onset-pair information | - | bits | 12 | - | p.1 | Pair of quantized IOIs before adding band ID. |
| Band index information | - | bits | 3 | - | p.1 | Added to raw hash to identify the analysis band. |
| LPC whitening order | - | poles | 40 | - | p.1 | Estimated from autocorrelation of one-second signal blocks. |
| LPC smoothing decay constant | - | s | 8 | - | p.1 | Smoothing constant for LPC autocorrelation estimates. |
| Indexed segment duration | - | s | 60 | - | p.2 | Each track is split into 60-second documents. |
| Indexed segment overlap | - | s | 30 | - | p.2 | Adjacent sections overlap by 30 seconds. |
| Query hash keys for 30 s query | - | hashes | 800 | - | p.2 | Approximate number of keys in a 30-second query. |
| Candidate documents retained | - | documents | 15 | - | p.2 | Top matches by code-term count are rescored. |
| Reference tracks | D | tracks | 100000 | - | p.2 | Used as the database size in evaluation. |
| Known non-database tracks | N | tracks | 2000 | - | p.2 | Used as known not-in-database negative queries. |
| Index storage | - | GB/100k tracks | 5 | - | p.2 | Disk space for inverted index. |
| Backing storage | - | GB/100k tracks | 15 | - | p.2 | Disk space for the storage layer. |
| Query execution time after code computation | - | ms | 100 | - | p.2 | Practical server query time. |
| Code computation time | - | s | <0.1 | - | p.2 | Reported for contemporary hardware. |

## Effect Sizes / Key Quantitative Results

| Outcome | Measure | Value | CI | p | Population/Context | Page |
|---------|---------|-------|----|---|--------------------|------|
| Identification error | P(E) | 0.0109 | - | - | 30-second WAV query | p.2 |
| Identification error | P(E) | 0.0030 | - | - | 60-second WAV query | p.2 |
| Identification error | P(E) | 0.0136 | - | - | 60-second recompressed MP3 query | p.2 |
| Identification error | P(E) | 0.0163 | - | - | 30-second recompressed MP3 query | p.2 |
| Identification error | P(E) | 0.0260 | - | - | 30-second recompressed MP3 query at 96 kbps | p.2 |

## Methods & Implementation Details
- Compute band-pass magnitudes independently in the lowest eight MPEG-Audio-32 bands, using only onset timing within bands rather than detailed spectral/chroma values. *(p.1)*
- For each band, compare complex band-pass magnitude with an exponentially decaying threshold; record an onset when the magnitude exceeds threshold and then raise threshold to `1.05 * peak`. *(p.1)*
- Adapt the threshold decay rate using the target inter-onset interval: decrease decay rate when real IOIs are too short and increase decay rate when they are too long. *(p.1)*
- For each onset, consider the next four onsets; create six IOI-pair hashes by choosing all possible pairs of successors from those four. *(p.1)*
- Store the raw hash together with the time at which it occurs within the file. *(p.1)*
- Whiten audio before analysis using a 40-pole LPC filter from one-second autocorrelation blocks smoothed with an eight-second decay constant; apply the inverse FIR filter to moderate stationary speaker/microphone/room resonances to near matching-zero. *(p.1-2)*
- Split every track into overlapping 60-second documents with a 30-second overlap; represent each document as code terms in an inverted index. *(p.2)*
- Use unique track ID plus segment number as the Solr document ID so longer songs do not dominate candidate matches merely by contributing more hashes. *(p.2)*
- Query by code terms, retrieve documents with the largest overlap counts, keep the top 15 candidate documents, then compute a histogram of time-offset differences per matching key. *(p.2)*
- Use the sum of the top two time-offset histogram buckets as the "true score" so repeated query codes from a different section of a song can still aggregate under a different absolute offset. *(p.2)*
- Remove duplicate same-track documents from the ordered candidate list before final decision; return the top document only if its score is significantly higher than all other documents, otherwise return no match. *(p.2)*

## Figures of Interest
- No numbered figures are present in the two-page paper. *(p.1-2)*

## Results Summary
The reported weighted error is lowest for 60-second WAV queries (`P(E)=0.0030`) and rises with shorter or more compressed queries, reaching `P(E)=0.0260` for 30-second MP3 at 96 kbps. The authors emphasize practical scale rather than a formal precision/recall curve: hundreds of millions of tracks are the database design target, with approximately 5 GB index and 15 GB backing storage per 100,000 tracks. *(p.2)*

## Limitations
- ENMFP is described as failing under stronger spectral distortions found in OTA recordings; Echoprint is designed to fix that, but the paper does not report a detailed OTA noise/channel ablation. *(p.1)*
- The final positive-match decision depends on whether the top true score is "significantly" higher than competitors, but the numeric gap threshold is not specified. *(p.2)*
- The published results table reports only aggregate `P(E)` values, not separate false-positive, false-negative, false-accept, true-positive, or true-negative counts. *(p.2)*
- The paper describes a server and Solr architecture but does not include low-level schema, analyzer, sharding, or cache details. *(p.2)*

## Arguments Against Prior Work
- Chroma-vector ENMFP was robust to different encodings of the same track but not to stronger spectral distortions from over-the-air recordings, and it was computationally expensive if Analyze had not already run. *(p.1)*
- Echoprint argues that relative timing between beat-like onsets is sufficient for fingerprinting and more channel/noise robust than detailed musical-audio analysis features. *(p.1)*

## Design Rationale
- Use onset timing rather than chroma details because onset timing remains robust under varied channels and noise conditions while still being sufficient for music identification. *(p.1)*
- Generate redundant hashes per onset by pairing all pairs of the next four onsets, improving robustness to spurious or missed onsets. *(p.1)*
- Whiten the signal to reduce stationary OTA resonances before onset detection. *(p.1-2)*
- Segment songs into overlapping 60-second documents so long songs do not bias raw hash-overlap counts. *(p.2)*
- Use time-offset histograms after inverted-index retrieval because true matches should have consistent timing offsets even if the same query hashes appear elsewhere. *(p.2)*

## Testable Properties
- The code generator should produce roughly `8 * 1 * 6 = 48` hashes per second under target onset-rate conditions. *(p.1)*
- Each raw hash should combine two quantized IOIs plus a three-bit band index and a time occurrence. *(p.1)*
- A 30-second query should contain about 800 hash keys, not merely `48 * 30`, indicating later filtering or uniqueness effects. *(p.2)*
- A 60-second WAV query condition should have lower reported `P(E)` than a 30-second WAV query condition. *(p.2)*
- The matcher should abstain if the top candidate's true score is not sufficiently separated from competitors. *(p.2)*

## Relevance to Project
Echoprint is directly relevant as a compact classical baseline for `audioprint`: its implementation surface is small enough to reproduce, its hashes are interpretable, and its architecture links front-end onset hashing to scalable inverted-index retrieval and offset-consistency verification.

## Open Questions
- [ ] What exact "significant" score-gap threshold was used for final acceptance? *(p.2)*
- [ ] How are duplicate hash terms, repeated onsets, and hash collisions encoded in the Solr schema? *(p.2)*
- [ ] What filtering accounts for the difference between the nominal 48 hashes/s and about 800 keys in a 30-second query? *(p.1-2)*
- [ ] How does the whitening stage behave under music with sustained low-frequency energy or rapid timbral changes? *(p.1-2)*

## Related Work Worth Reading
- Ellis, Whitman, Jehan, and Lamere (2010), "The Echo Nest Musical Fingerprint" - direct predecessor based on Analyze/chroma vectors. *(p.2)*
- Haitsma and Kalker (2003), "A highly robust audio fingerprinting system with an efficient search strategy" - robust audio fingerprint baseline. *(p.2)*
- Jehan (2005), "Creating music by listening" - background on Echo Nest Analyze-style musical analysis. *(p.2)*
- Wang (2003), "An industrial strength audio search algorithm" - Shazam-style industrial landmark search baseline. *(p.2)*

## Collection Cross-References

### Already in Collection
- [A Highly Robust Audio Fingerprinting System](../Haitsma_2002_RobustAudioFingerprinting/notes.md) - cited as a prior robust audio fingerprinting system and search strategy. *(p.2)*
- [An Industrial-Strength Audio Search Algorithm](../Wang_2003_IndustrialStrengthAudioSearch/notes.md) - cited as the industrial audio-search baseline that frames practical music recognition. *(p.2)*

### New Leads (Not Yet in Collection)
- Ellis, Whitman, Jehan, and Lamere (2010), "The Echo Nest Musical Fingerprint" - direct predecessor whose chroma/Analyze dependency motivates Echoprint. *(p.1-2)*
- Jehan (2005), "Creating music by listening" - likely useful for understanding the Analyze feature stack Echoprint intentionally avoids. *(p.2)*

### Supersedes or Recontextualizes
- Echoprint recontextualizes the earlier Echo Nest Musical Fingerprint by dropping chroma-vector dependence in favor of onset-timing hashes for OTA robustness. *(p.1)*

### Cited By (in Collection)
- [Panako - A Scalable Acoustic Fingerprinting System Handling Time-Scale and Pitch Modification](../Six_2014_PanakoScalableAcousticFingerprinting/notes.md) - cites Echoprint as an open music-identification service in the lineage of scalable acoustic fingerprinting.
- [Identifying 'Cover Songs' with Chroma Features and Dynamic Programming Beat Tracking](../Ellis_2007_IdentifyingCoverSongs/notes.md) - links Echoprint as later Ellis work that shifts from cover-song chroma alignment toward exact recording identification.
- [Chroma Binary Similarity and Local Alignment Applied to Cover Song Identification](../Serra_2008_ChromaBinarySimilarity/notes.md) - links Echoprint as a contrasting exact-identification system using scalable onset-timing hashes rather than cover-version local alignment.

### Conceptual Links (not citation-based)
- [AudioPrint: An Efficient Audio Fingerprint System Based on a Novel Cost-Less Synchronization Scheme](../Ramona_2013_AudioPrintEfficientAudioFingerprint/notes.md) - both reduce synchronization/search cost by constraining the front-end representation; Echoprint uses onset timing hashes and offset histograms, while AudioPrint uses energy-peak frame anchoring.
- [Landmark-Based Audio Fingerprinting for DJ Mix Monitoring](../Sonnleitner_2016_Landmark-BasedAudioFingerprinting/notes.md) - both emphasize verification after candidate retrieval; Echoprint uses offset histograms and score gaps, while Qfp/Panako/Audfprint evaluations show why verification is crucial for false-positive control.
