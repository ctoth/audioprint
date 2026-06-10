---
title: "Large-Scale Cover Song Recognition Using Hashed Chroma Landmarks"
authors: "Thierry Bertin-Mahieux and Daniel P. W. Ellis"
year: 2011
venue: "2011 IEEE Workshop on Applications of Signal Processing to Audio and Acoustics"
doi_url: null
pages: 4
source_pdf: "paper.pdf"
---

# Large-Scale Cover Song Recognition Using Hashed Chroma Landmarks

## One-Sentence Summary

The paper turns beat-synchronous chroma into sparse, transposition-tolerant "jumpcode" hashes so cover-song candidates can be retrieved from the Million Song Dataset with inverted-index-style lookup instead of pairwise dynamic-programming comparisons *(p.1)*.

## Problem Addressed

Cover-song recognition must compare musical works that preserve tonal structure while changing performer, key, tempo, arrangement, instrumentation, and sometimes form; most published systems before this paper used datasets of only a few hundred or thousand songs and did not scale to a million-track database *(p.1, p.2)*. Direct comparison methods are impractical at large scale because the final alignment/similarity step is effectively \(O(n^2)\) in the number of songs, making full pairwise evaluation on MSD-sized collections infeasible *(p.2)*.

## Key Contributions

- Reports what the authors describe as the first cover-song-recognition result on the Million Song Dataset / SecondHandSongs large-scale setting, using 1M MSD tracks and the SHSD train/test cover split *(p.1, p.3, p.4)*.
- Recasts cover recognition as a fingerprinting-like hash retrieval problem over chroma landmarks rather than a direct all-pairs chroma alignment task *(p.1, p.2)*.
- Defines jumpcodes: hashable descriptions of differences in time and chroma between successive high-valued chroma landmarks inside a window *(p.2, p.3)*.
- Provides concrete operating parameters for two jumpcode systems and reports tradeoffs between accuracy and number of hashes per track *(p.3, p.4)*.
- Documents implementation pressure from very large hash counts, including roughly 150M jumpcodes, roughly 300K SQLite tables, and typical query sizes of 1,000-2,000 jumpcodes including rotations *(p.4)*.

## Study Design

- **Type:** Algorithm benchmark / large-scale retrieval experiment *(p.3, p.4)*.
- **Population:** SecondHandSongs Dataset derived by matching MSD tracks to secondhandsongs.com; training set has 12,960 cover songs from 4,128 cliques, test set has 5,236 tracks in 726 cliques; average training song length is 451 beats with standard deviation 224 *(p.3)*.
- **Intervention(s):** Hashed chroma landmark retrieval using jumpcode parameter settings tuned on 500 binary tasks from the training set *(p.3)*.
- **Comparator(s):** Random baseline, published "correlation" method from Ellis and Poliner 2007, and two jumpcode parameterizations *(p.3, p.4)*.
- **Primary endpoint(s):** Accuracy on 500 binary cover-choice queries and average rank of target covers in the full MSD test setting *(p.3, p.4)*.
- **Secondary endpoint(s):** Number of hashes per track, query/database scale, and implementation time considerations *(p.4)*.

## Methodology

The method starts from Echo Nest Analyze API features: segment-level 12-bin chroma vectors, segment-to-beat aggregation, and beat-synchronous chroma matrices. Each chroma bin corresponds to a semitone class in one octave; the authors normalize each beat-chroma vector by its maximum and explicitly do not use segment loudness in the reported best system *(p.2)*. The algorithm then detects sparse chroma landmarks using an adaptive per-bin threshold, forms local jumpcode sequences between landmarks, encodes each jumpcode as a single integer, stores weighted jumpcodes in SQLite, and retrieves candidate covers by matching query jumpcodes to reference jumpcodes within a relative weight margin *(p.2, p.3)*.

## Key Equations / Statistical Models

Adaptive threshold decay:

$$
T_i^{t+1} = \psi T_i^t
$$

Where \(T_i^t\) is the threshold for chroma bin \(i\) at time frame \(t\), and \(\psi\) is the decay factor controlling how quickly the envelope falls after being set by a landmark value. The threshold vector is initialized as the maximum in each of 12 chroma dimensions over the first 10 time frames, where each time frame covers two beats in this paper's description *(p.2)*.

Jumpcode integer encoding:

$$
H = c_1 + 12((t_2 - t_1) + W((c_2 - c_1) + 12((t_3 - t_2) + W((c_3 - c_2) + \cdots + 12((t_k - t_{k-1}) + W((c_k - c_{k-1})))))))
$$

Where \(H\) is the integer hash, \(k\) is the number of landmarks in the jumpcode, \(t_j\) is landmark time, \(c_j\) is landmark chroma-bin index, and \(W\) is the window length. Chroma differences are handled modulo 12 so the initial chroma value \(c_1\) can be rotated for key transposition *(p.3)*.

Relative weight match condition:

$$
(1-\alpha)w_{query} \leq w \leq (1+\alpha)w_{query}
$$

Where \(w_{query}\) is the query jumpcode weight, \(w\) is a candidate reference jumpcode weight, and \(\alpha\) is the allowed margin around the query weight *(p.3)*.

Jumpcode weight:

$$
w = \frac{\#\text{occurrences of a jumpcode in a song}}{\log_{10}(\#\text{total jumpcodes in that song})}
$$

Where the numerator counts how often the jumpcode appears in that song and the denominator empirically dampens the bias that songs producing more total jumpcodes would otherwise have in retrieval *(p.3)*.

## Parameters

| Name | Symbol | Units | Default | Range | Page | Notes |
|------|--------|-------|---------|-------|------|-------|
| Chroma dimensionality | - | bins | 12 | 12 semitone classes | 2 | Echo Nest chroma folds pitch content into one octave. |
| Initial threshold window | - | time frames | 10 | - | 2 | Threshold vector initialized from maxima over first 10 frames. |
| Beats per hash time frame | - | beats | 2 | - | 2 | The first parameter set aligns chroma vectors every 2 beats. |
| Maximum landmarks per time frame | - | landmarks | 2 | - | 2 | Landmark selection caps landmarks accepted at each time. |
| Jumpcode window length, setting 1 | W | frames | 6 | - | 3 | Used in 500-query setting "jumpcodes 1". |
| Allowed weight margin, setting 1 | alpha | dimensionless | 0.6 | - | 3 | Used in 500-query setting "jumpcodes 1". |
| Threshold decay, setting 1 | psi | dimensionless | 0.96 | - | 3 | Used in 500-query setting "jumpcodes 1". |
| Landmarks per jumpcode, setting 1 | k | landmarks | 1 and 4 | - | 3 | The paper reports "number of landmarks per jumpcode: 1 and 4". |
| Jumpcode window length, setting 2 | W | frames | 3 | - | 3 | Used in practical "jumpcodes 2" setting and full MSD run. |
| Allowed weight margin, setting 2 | alpha | dimensionless | 0.6 | - | 3 | Used in practical "jumpcodes 2" setting. |
| Threshold decay, setting 2 | psi | dimensionless | 0.995 | - | 3 | Used in practical "jumpcodes 2" setting. |
| Landmarks per jumpcode, setting 2 | k | landmarks | 3 | - | 3 | Produces far fewer hashes per track than setting 1. |
| Training binary tasks | - | queries | 500 | - | 3 | Used to tune parameters from the 12,960-song training set. |
| SHSD training covers | - | songs | 12,960 | - | 3 | From 4,128 cliques. |
| SHSD test covers | - | songs | 5,236 | - | 3 | From 726 cliques. |
| Mean training song length | - | beats | 451 | SD 224 | 3 | Average over SHSD training set. |
| Full database size | - | songs | 1,000,000 | - | 1, 4 | Million Song Dataset scale target. |
| Full-run jumpcode pairs | - | pairs | 2,280,031 | - | 3 | Database pairs for training songs under jumpcodes 2 before full-test reporting. |
| Approximate full jumpcodes | - | jumpcodes | 150,000,000 | - | 4 | Implementation pushed SQLite beyond comfort zone. |
| SQLite tables | - | tables | 300,000 | - | 4 | One table per jumpcode. |
| Typical query size | - | jumpcodes | 1,000-2,000 | 1,000-2,000 | 4 | Includes key rotations. |
| Target first-stage retention | - | percent tracks | 1% | 10,000 of 1M | 1 | Long-term goal for candidate filtering before slower refinement. |

## Effect Sizes / Key Quantitative Results

| Outcome | Measure | Value | CI | p | Population/Context | Page |
|---------|---------|-------|----|---|--------------------|------|
| Random baseline on 500 binary tasks | accuracy | 50.0% | - | - | 500-query subset | 4 |
| Jumpcodes 1 on 500 binary tasks | accuracy | 79.8% | - | - | 500-query subset; 11,794 hashes/track | 4 |
| Jumpcodes 2 on 500 binary tasks | accuracy | 77.4% | - | - | 500-query subset; 176 hashes/track | 4 |
| Correlation baseline on 500 binary tasks | accuracy | 76.6% | - | - | Published Ellis/Poliner-style method adapted to subset | 4 |
| Full SHSD/MSD test | average rank | 308,369 | SD 277,697 | - | Full million-song run with SHSD test set | 4 |
| Top-1M rank distribution subset | count | 1,704 query pairs | - | - | Query pairs whose rank was below 10,000; 9.6% of 17,772 queries | 4 |
| Top-100 success | count | 120 tracks | - | - | 0.68% of queries ranked at 100 or better | 4 |
| First-rank hits | count | 12 query tracks | - | - | #1 among one million tracks; some were MSD duplicates | 4 |
| Full jumpcode computation | time | about 3 days | - | - | 5 CPUs from Echo Nest chroma features | 4 |
| Per-track computation | time | little over 1 CPU-second/track | - | - | Full MSD jumpcode computation | 4 |
| Typical query time | time | less than 1 second | - | - | Full MSD search after jumpcode index built | 4 |

## Methods & Implementation Details

- Cover-recognition literature is summarized as five steps: feature extraction, key invariance, tempo invariance, optional structure invariance, and similarity computation; this paper attacks scale by replacing the final expensive comparison with hash retrieval *(p.2)*.
- Echo Nest segment chroma is converted to beat-synchronous chroma by averaging segment chroma over beat times; this representation matches the third step in the Serra/Ellis five-step structure and gives a time-normalized grid for local landmarks *(p.2)*.
- Chroma normalization divides each beat vector by its maximum value; the authors tested alternatives such as segment loudness but report best results with max normalization and no loudness *(p.2)*.
- Landmark detection uses an adaptive threshold per chroma bin; at time \(t\), a bin is a landmark if its value is above threshold, the threshold for that chroma bin is reset to the landmark value, and no more than two landmarks are accepted per time frame *(p.2)*.
- Detection is run forward and backward, keeping only landmarks found in both passes; this filters direction-specific threshold artifacts and makes landmarks more stable *(p.2)*.
- All possible landmark combinations within a window of size \(W\) are considered, but only forward jumps or one-direction jumps inside the same time frame are used to avoid non-informative duplicates *(p.2)*.
- Jumpcodes encode local differences in time and chroma between successive landmarks rather than absolute song position; the paper explicitly does not exploit jumpcode positions because ordered sets would be expensive and covers often alter global structure *(p.2)*.
- A query is run in 12 independent key rotations because the target cover may be in another key; transposition is cheap because the initial chroma \(c_1\) is extracted from the hash and rotated modulo 12 before recombination *(p.3)*.
- Database retrieval stores all positive-weight jumpcodes for all songs; for each query jumpcode, the system retrieves all `(song, jumpcode)` pairs whose jumpcode belongs to the query and whose weight lies within \(\alpha\) of the query weight, then ranks reference songs by how many matched pairs they share with the query *(p.3)*.
- The authors overfit a 500-query subset to find plausible parameters and warn that the searched parameter space is large, so a better configuration may have been missed *(p.3)*.
- SQLite was used for the database, but the authors state it was likely beyond SQLite's comfort zone at roughly 150M jumpcodes and 300K tables; an implementation should treat their schema as a prototype rather than a production architecture *(p.4)*.

## Figures of Interest

- **Figure 1 (p.2):** Beat-aligned chroma image for "Wild Rover"; shows the 12-bin-by-beat matrix used as the algorithm's source representation.
- **Figure 2 (p.3):** Landmarks and jumpcodes for four covers of SHSD work `%4173`; visually supports the claim that jumpcodes mostly follow melody-like chroma movement.
- **Figure 3 (p.4):** Histogram of ranks for the 1,704 query pairs whose targets land in the top 10,000 of one million tracks; shows a long tail and large variance.

## Results Summary

On the 500 binary tasks, jumpcodes 1 had the highest accuracy at 79.8% but produced an impractical 11,794 hashes per track, while jumpcodes 2 had slightly lower accuracy at 77.4% but only 176 hashes per track, making it the practical choice for the full-scale test *(p.4)*. On the full MSD using the SHSD test set, the average target-cover rank was 308,369 with SD 277,697; 1,704 of 17,772 query pairs landed in the top 10,000, 120 landed in the top 100, and 12 ranked first among one million tracks *(p.4)*. The authors frame this as a first benchmark and first-stage filter, not as a complete high-precision cover recognizer *(p.4)*.

## Limitations

- Results are much weaker than smaller-dataset cover-recognition reports because the million-song scale forces a less precise first-stage method *(p.4)*.
- The best-performing jumpcodes 1 setting creates too many hashes per song to be practical at full scale *(p.3, p.4)*.
- The authors acknowledge their parameter search was quick, empirical, and potentially overfit to 500 binary tasks; a better parameter setting may exist *(p.3)*.
- SQLite indexing of one table per jumpcode and roughly 150M jumpcodes is operationally strained and should not be copied directly for production *(p.4)*.
- Some top-ranked successes are actual duplicates in MSD rather than musically distinct covers, so top-1 counts overstate true cover ability *(p.4)*.
- The system ignores global jumpcode positions and ordered structure, which improves scalability but loses information that could improve precision *(p.2)*.

## Arguments Against Prior Work

- Pairwise alignment and dynamic-programming approaches scale as \(O(n^2)\), making them prohibitive for a million-song database *(p.2)*.
- Existing cover-song systems before this paper were tested on only a few hundred or thousand tracks, far smaller than MSD-scale commercial collections *(p.2)*.
- The published correlation method performs similarly on a small subset but cannot by itself solve the full-scale retrieval problem addressed here *(p.3)*.

## Design Rationale

- Chroma is chosen because covers often preserve melody/chord movement even under arrangement and instrumentation changes; it exposes tonal content while ignoring many timbral differences *(p.1, p.2)*.
- Local landmark hashing is chosen because the Shazam-style fingerprint idea supports fast inverted lookup, but the landmarks are pitch/chroma events rather than spectrogram peaks because covers are not exact audio copies *(p.1, p.2)*.
- Key transposition is handled by modulo-12 chroma rotation because covers can be performed in different keys; encoding keeps \(c_1\) separable so rotated jumpcodes are cheap to generate *(p.2, p.3)*.
- Position-free jumpcode matching is chosen because cover versions often alter coarse structure and because ordered-position matching would be computationally expensive *(p.2)*.
- The authors prefer a coarse first-stage filter that keeps about 1% of the database for later refinement, accepting low precision to make million-song search tractable *(p.1, p.4)*.

## Testable Properties

- A beat-chroma vector should be 12-dimensional and max-normalized per beat; no segment loudness term is used in the reported best system *(p.2)*.
- Landmark selection must cap accepted landmarks at two per time frame and update only the selected chroma-bin threshold to the landmark value *(p.2)*.
- Forward and backward landmark passes should be intersected before jumpcode formation *(p.2)*.
- Transposing a query should require only 12 modulo rotations of chroma indices, not recomputing all landmarks from audio *(p.3)*.
- With jumpcodes 2 parameters \(\psi=0.995\), \(W=3\), \(\alpha=0.6\), \(k=3\), expected hash density is roughly 176 hashes per track on the 500-query subset *(p.3, p.4)*.
- If a full-scale implementation creates roughly one table per jumpcode as in the paper, it should be expected to strain SQLite at hundreds of thousands of tables and around 150M jumpcodes *(p.4)*.

## Relevance to Project

This is directly relevant to audioprint as a design point for scalable cover retrieval rather than exact audio identification. It suggests a two-stage architecture: a fast chroma-landmark inverted index to generate rough cover candidates, followed by a stronger local alignment or verification step over only the top 1K-10K candidates.

## Open Questions

- [ ] Would a modern key-value store, columnar store, or ANN-style sparse index replace the paper's SQLite one-table-per-jumpcode design without losing the simple retrieval semantics?
- [ ] How much does Echo Nest beat/chroma quality dominate the reported failure modes, and what happens with modern chroma/CQT extraction?
- [ ] Can jumpcode positions be incorporated cheaply as a second-stage verifier rather than in the first-stage hash?
- [ ] What is the precision/recall tradeoff if the first stage returns top 1K, 10K, or 1% of a modern music collection?

## Related Work Worth Reading

- Wang 2003 for industrial landmark hashing and offset-histogram matching.
- Ellis and Poliner 2007 for chroma + dynamic programming cover recognition.
- Serra 2011 for the broader cover-song-recognition task decomposition.
- Bertin-Mahieux et al. 2012 for the authors' follow-up 2DFTM representation that improves large-scale cover ranking.

## Collection Cross-References

### Already in Collection
- [An Industrial-Strength Audio Search Algorithm](../Wang_2003_IndustrialStrengthAudioSearch/notes.md) — cited as the Shazam-style industrial fingerprinting model whose landmark hashes motivate this paper's chroma jumpcodes.
- [Identifying 'Cover Songs' with Chroma Features and Dynamic Programming Beat Tracking](../Ellis_2007_IdentifyingCoverSongs/notes.md) — cited as the beat-synchronous chroma plus alignment/correlation predecessor that does not scale directly to a million songs.

### New Leads (Not Yet in Collection)
- Serra (2011) — "Identification of versions of the same musical composition by processing audio descriptions" — cited as the complete cover-song-recognition background and five-step task decomposition.
- Casey and Slaney (2007) — "Fast recognition of remixed music audio" — relevant for earlier hashing/indexing ideas on remixed music audio.
- Kim and Narayanan (2008) — "Dynamic chroma feature vectors with applications to cover song identification" — relevant as a prior chroma-change hashing approach at smaller scale.
- The Echo Nest Analyze API — operational source for segment, beat, chroma, and loudness features used by the algorithm.

### Supersedes or Recontextualizes
- (none)

### Cited By (in Collection)
- [Large-Scale Cover Song Recognition Using the 2D Fourier Transform Magnitude](../Bertin-Mahieux_2012_Large-ScaleCoverSongRecognition/notes.md) — cites this paper as the prior large-scale hashed chroma landmark baseline, then improves ranking quality with 2DFTM vector features.

### Conceptual Links (not citation-based)
- [Chroma Binary Similarity and Local Alignment Applied to Cover Song Identification](../Serra_2008_ChromaBinarySimilarity/notes.md) — strong connection: both seek cover-song invariance over key, tempo, and structure, but Serra et al. use high-resolution HPCP and local alignment as a stronger slow verifier while this paper uses sparse jumpcode hashes as a scalable first-stage filter.
- [Audio Matching via Chroma-Based Statistical Features](../Muller_2005_AudioMatchingChroma/notes.md) — moderate connection: both use chroma/harmonic progression as performance-invariant evidence, but Muller et al. aggregate CENS features for interpretation-tolerant excerpt matching while this paper hashes local chroma jumps for million-song candidate retrieval.
