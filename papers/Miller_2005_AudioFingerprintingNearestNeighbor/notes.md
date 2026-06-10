---
title: "Audio Fingerprinting: Nearest Neighbor Search in High Dimensional Binary Spaces"
authors: "Matthew L. Miller, Manuel Acevedo Rodriguez, and Ingemar J. Cox"
year: 2005
venue: "Journal of VLSI Signal Processing Systems for Signal, Image and Video Technology, 41:285-291"
doi_url: "https://doi.org/10.1007/s11265-005-4152-2"
pages: 5
note: "Local PDF is an author-hosted 2002 IEEE Workshop reprint/preprint of the same title and authors from UCL; Springer 2005 DOI landing page was paywalled."
---

# Audio Fingerprinting: Nearest Neighbor Search in High Dimensional Binary Spaces

## One-Sentence Summary
This paper gives an approximate nearest-neighbor search algorithm for 8192-bit audio fingerprints using a compressed 256-ary byte trie and binomial error-rate pruning. *(p.1)*

## Problem Addressed
Given a compact audio fingerprint representation, a recognition system still needs to search a very large database: with roughly 10000 fingerprints per song and perhaps one million songs, the search space can reach about 10 billion fingerprints. The paper focuses on database search, assuming each 5 s audio interval is represented as an 8192-bit binary vector. *(p.1)*

## Key Contributions
- Frames audio fingerprint matching as high-dimensional nearest-neighbor search in binary Hamming space with bit error rate equal to Hamming distance divided by 8192. *(p.1)*
- Builds a 256-ary tree over 1024 bytes per fingerprint, compressing single-child paths to reduce redundancy. *(p.1)*
- Uses a precomputed table `T[level][errors]` to estimate the bit error rate likely beneath a node and prune subtrees that cannot beat the best candidate found so far. *(p.1-p.2)*
- Reports preliminary experiments on 1000 songs, 12,217,111 fingerprints, and 4913 microphone/speaker query snippets. *(p.3)*

## Study Design
- **Type:** Approximate search algorithm plus empirical retrieval evaluation. *(p.1-p.4)*
- **Population:** 1000 songs with 12,217,111 corresponding fingerprints; 4913 queries from randomly selected 5 s song portions played through inexpensive speakers and redigitized with an inexpensive microphone. *(p.3)*
- **Intervention:** Approximate 256-ary tree search with probability-threshold table pruning. *(p.1-p.2)*
- **Comparator(s):** Exhaustive search used to compute ground-truth closest fingerprints; exact search is also represented by a degenerate threshold-table setting. *(p.2-p.3)*
- **Primary endpoints:** Correct nearest-neighbor retrieval, erroneous song detection, and fraction of tree nodes searched. *(p.3-p.4)*

## Methodology
The algorithm stores each 8192-bit fingerprint as 1024 8-bit bytes. Each byte selects one of 256 children in a trie. A root-to-leaf path identifies one fingerprint, but single-child chains are compressed into multi-byte nodes; a node level `l` equals the number of bytes represented by the path from the root to that node. During search, the algorithm tracks cumulative observed bit errors `e` over `b = 8l` compared bits. A probability table maps `(b, e)` to an estimated bit error rate threshold `r_t`, based on a binomial model. If the current best error rate is greater than the table threshold, the child is searched; otherwise, it and descendants are pruned. *(p.1-p.2)*

## Key Equations / Statistical Models

$$
p(x \mid b, r) = {b \choose x} r^x (1-r)^{b-x}
$$
Where `x` is the number of observed bit errors in `b` compared bits and `r` is a hypothesized bit error rate. *(p.1)*

$$
p(e_o \ge E \mid b, r) = 1 - \sum_{0}^{E} p(x \mid b, r)
$$
Where `e_o` is the observed error count and the expression estimates the probability of observing at least `E` errors in `b` bits. *(p.1)*

$$
r_t \text{ such that } p(e_o \le e \mid b, r_t) = p_t
$$
Where `r_t` is the table threshold for a node after observing `e` errors in `b` bits, and `p_t` is a probability threshold. The paper uses `p_t = 0.4` for reported results. *(p.1-p.2)*

$$
\mathrm{BER} = \frac{\mathrm{HammingDistance(query, fingerprint)}}{8192}
$$
Where bit error rate is the normalized Hamming distance over the 8192-bit fingerprint. *(p.1-p.3)*

## Parameters

| Name | Symbol | Units | Default | Range | Page | Notes |
|------|--------|-------|---------|-------|------|-------|
| Fingerprint duration | - | s | 5 | - | 1 | Each five-second interval has one fingerprint. |
| Fingerprint length | - | bits | 8192 | - | 1 | Haitsma et al. representation assumed. |
| Subfingerprints per fingerprint | - | words | 256 | - | 1 | Concatenation of 256 32-bit words. |
| Subfingerprint word length | - | bits | 32 | - | 1 | Derived from thresholded Fourier intervals. |
| Byte count per fingerprint | - | bytes | 1024 | - | 1 | 8192 bits represented as 1024 8-bit bytes. |
| Tree branching factor | - | children | 256 | - | 1 | One child per byte value. |
| Approximate songs per large application | - | songs | 1000000 | - | 1 | Motivating scale estimate. |
| Approximate fingerprints per song | - | fingerprints/song | 10000 | - | 1 | Motivating scale estimate. |
| Motivating total fingerprints | - | fingerprints | 10000000000 | - | 1 | About 10 billion fingerprints at 1M songs. |
| Average song duration assumption | - | min | 3 | - | 1 | Leads to 9216, approximately 10000, fingerprints per song. |
| Search probability threshold | p_t | probability | 0.4 | - | 2-3 | Smaller thresholds search more nodes and approximate exact search more closely. |
| Initial maximum tolerable error rate | best_err_rate | BER | 0.55 | - | 2 | Used before finding first candidate; likely larger than real deployment value. |
| Experimental songs | - | songs | 1000 | - | 3 | Database used in reported experiments. |
| Experimental fingerprints | - | fingerprints | 12217111 | - | 3 | Tree contains these fingerprints. |
| Experimental queries | - | queries | 4913 | - | 3 | Random 5 s song snippets through speakers/microphone. |
| Average nearest-neighbor Hamming distance | - | bits | 1065 | 423-3532 | 3 | Equivalent average BER 13%; range 5%-43%. |
| Average nodes searched | - | nodes | 419380 | - | 3 | 2.53% of tree nodes at p_t = 0.40. |
| Correct nearest-neighbor rate | - | percent | 85 | - | 3 | Exact nearest neighbor found by approximate search. |
| Erroneous song rate | - | percent | 1 | - | 3 | Song-level recognition error despite 85% exact-NN rate. |
| Query Hamming-distance filter | - | bits | 2900 | <2900 | 4 | Gives improved song error and search fraction. |
| Filtered erroneous song rate | - | percent | 0.3 | - | 4 | For queries with nearest-neighbor Hamming distance under 2900. |
| Filtered average nodes visited | - | nodes | 346770 | - | 4 | 2.09% of tree nodes. |
| Filtered song recognition rate | - | percent | 99.7 | - | 4 | For queries with nearest-neighbor Hamming distance under 2900. |

## Effect Sizes / Key Quantitative Results

| Outcome | Measure | Value | CI | p | Population/Context | Page |
|---------|---------|-------|----|---|--------------------|------|
| Inter-song fingerprint distances | Average BER | 0.5 | - | - | Fingerprint from one song vs fingerprints from other songs | 3 |
| Temporal same-song correlation | Duration | 0.33 s | - | - | Strong correlation near a fingerprint in same song | 3 |
| Approximate search effort | Fraction of nodes visited | 2.53% | - | - | 12,217,111-fingerprint tree, p_t = 0.40 | 3 |
| Approximate exact-NN retrieval | Nearest neighbors found | 85% | - | - | Same experiment | 3 |
| Song recognition error | Erroneous song rate | 1% | - | - | Same experiment, song-level metric | 3 |
| Filtered song recognition | Recognition rate | 99.7% | - | - | Queries whose true nearest neighbor is within 2900 Hamming bits | 4 |
| Filtered search effort | Fraction of nodes visited | 2.09% | - | - | Queries whose true nearest neighbor is within 2900 Hamming bits | 4 |

## Methods & Implementation Details
- Represent each 8192-bit fingerprint as 1024 bytes; byte `i` determines the child branch at level `i` in a 256-ary trie. *(p.1)*
- Compress paths of single-child nodes into one node representing multiple bytes, because actual fingerprints are far fewer than all possible byte sequences. *(p.1)*
- During descent, maintain cumulative errors as parent errors plus Hamming distance between the child's byte sequence and the corresponding query bits. *(p.2)*
- Search children in increasing order of child error count to find good candidates early and tighten pruning. *(p.2)*
- At a leaf, compute `err_rate = node.errs / num_bits_in_query`; update `best_fingerprint` and `best_err_rate` if the leaf beats the current best. *(p.2)*
- The same recursive tree walk can implement exact search by setting `T[l][e] = e/8192`, which guarantees that every node capable of beating the current best is searched. *(p.2)*
- The reported pruning table is built by precomputing `r_t` values for `p_t = 0.4` across possible compared-bit counts and error counts. *(p.1-p.2)*
- Search performance depends heavily on the query distance distribution; clean or close queries visit less than 10% of nodes when nearest-neighbor Hamming distance is under 2000. *(p.4)*

## Figures of Interest
- **Table 1 (p.2):** Example threshold table `T` entries for `p_t = 0.4`, indexed by compared bits and errors.
- **Fig. 1 (p.2):** Tree pruning example: a child with 8 observed bit errors over 8 bits gives estimated bit error rate 0.11, worse than current best 0.01, so the child is pruned.
- **Fig. 2 (p.3):** Histogram of bit error rates between a fingerprint from one song and fingerprints from other songs, centered around BER 0.5.
- **Fig. 3 (p.3):** Same-song fingerprint Hamming distances show a strong temporal correlation neighborhood around a query fingerprint.
- **Fig. 4 (p.3):** Distribution of distances between queries and their closest fingerprints; average Hamming distance about 1065.
- **Fig. 5 (p.4):** Nodes examined as a function of known query-to-nearest-neighbor Hamming distance; noisier queries force more search.

## Results Summary
The database tree contains 12,217,111 fingerprints from 1000 songs. With `p_t = 0.40`, the algorithm searches an average of 419,380 nodes, 2.53% of the tree, and finds 85% of exact nearest neighbors. Song recognition error is only 1% because temporal correlation means a non-identical nearest fingerprint from the same song often still identifies the correct song. For queries whose nearest-neighbor Hamming distance is under 2900, erroneous song detection drops to 0.3%, average nodes visited falls to 346,770 or 2.09%, and song recognition reaches 99.7%. *(p.3-p.4)*

## Limitations
- The paper assumes the Haitsma/Kalker 8192-bit representation and does not optimize or evaluate fingerprint extraction itself. *(p.1)*
- The binomial pruning model assumes bit errors are uniformly distributed over the fingerprint, which may not hold under structured distortions. *(p.1-p.2)*
- Results are preliminary, using 1000 songs rather than the million-song scale used as motivation. *(p.3-p.4)*
- Recognition performance depends strongly on query quality; noisier queries with nearest-neighbor Hamming distances from 2000 to 3500 require a much greater fraction of the database to be searched. *(p.4)*
- The authors identify future work on threshold probability, database scaling, and more accurate Bayesian modeling, so the probability table is not final. *(p.4)*

## Arguments Against Prior Work
- Exact high-dimensional nearest-neighbor search is infeasible at large dimension because most algorithms search essentially all of the tree beyond roughly 30 dimensions. *(p.1)*
- Prior approximate Euclidean-space work does not directly apply because this problem is binary and uses Hamming distance, not continuous Euclidean distance. *(p.1)*
- Matching a query to its exact corresponding fingerprint is less important than matching it to the correct song, because songs contain many temporally correlated fingerprints. *(p.1, p.3)*

## Design Rationale
- Use bytes rather than bits as trie symbols to reduce depth from 8192 bit levels to 1024 byte levels while still using Hamming distance within bytes for pruning. *(p.1)*
- Use probabilistic pruning because a partial-path error count can estimate whether descendants are likely to beat the best candidate. *(p.1-p.2)*
- Start with a permissive maximum error rate so the search can find an initial candidate, then progressively tighten based on the best found candidate. *(p.2)*
- Evaluate song-level recognition separately from exact-nearest-neighbor retrieval because the application cares about song identity, not exact fingerprint identity. *(p.3)*

## Testable Properties
- An 8192-bit fingerprint should be encoded as exactly 1024 bytes in the search tree. *(p.1)*
- With exact-search thresholds `T[l][e] = e/8192`, the algorithm should visit all nodes that might beat the current best and therefore find the closest fingerprint. *(p.2)*
- At `p_t = 0.40` on the paper's dataset, average search should visit about 2.53% of tree nodes while finding about 85% of exact nearest neighbors. *(p.3)*
- Inter-song bit error rates should center around 0.5 if fingerprints from different songs are effectively random relative to one another. *(p.3)*
- Same-song fingerprints should show temporal correlation around a query for approximately 0.33 s. *(p.3)*
- Queries with nearest-neighbor Hamming distance under 2900 should achieve about 99.7% song recognition while visiting about 2.09% of tree nodes. *(p.4)*

## Relevance to Project
This paper is directly relevant to audioprint's search backend. It gives a concrete binary-space nearest-neighbor index for Haitsma-style fingerprints, including representation, pruning equations, pseudocode, and realistic search/error tradeoffs. It is especially useful if the project stores dense binary fingerprints rather than sparse landmark hashes.

## Open Questions
- [ ] Does the uniform bit-error assumption hold for current project distortions such as codec changes, reverberation, and microphone capture?
- [ ] What threshold table should be used for modern larger catalogs, and can it be learned from validation queries rather than fixed by a binomial model?
- [ ] How does this 256-ary trie compare with modern Hamming ANN indexes, multi-index hashing, or LSH on the same fingerprints?
- [ ] Can query quality be estimated online to adapt `p_t` or the initial `best_err_rate`?

## Related Work Worth Reading
- Haitsma and Kalker (2002): source of the 8192-bit binary audio fingerprint representation. *(p.1, p.4)*
- Indyk and Motwani (1998): approximate nearest-neighbor theory for escaping the curse of dimensionality. *(p.1, p.4)*
- Kleinberg (1997): nearest-neighbor algorithms in high dimensions. *(p.1, p.4)*
- Yianilos (2000): locality lifting and probabilistic approximate nearest-neighbor search. *(p.1, p.4)*

## Extraction Provenance
Read from page images `pngs/page-000.png` through `pngs/page-004.png` converted from `paper.pdf`; no PDF text extraction was used as the basis for these notes.

## Collection Cross-References

### Already in Collection
- [A Highly Robust Audio Fingerprinting System](../Haitsma_2002_RobustAudioFingerprinting/notes.md) - provides the 8192-bit binary fingerprint representation that this paper assumes as input.

### New Leads (Not Yet in Collection)
- Indyk and Motwani (1998) - "Approximate Nearest Neighbors: Towards Removing the Curse of Dimensionality" - theoretical approximate nearest-neighbor baseline.
- Kleinberg (1997) - "Two Algorithms for Nearest-Neighbor Search in High Dimensions" - high-dimensional nearest-neighbor theory.
- Yianilos (2000) - "Locally lifting the curse of dimensionality for nearest neighbor search" - probabilistic approximate search related to this pruning approach.

### Cited By (in Collection)
- [A Review of Audio Fingerprinting](../Cano_2005_ReviewAudioFingerprinting/notes.md) - cites this work as a nearest-neighbor indexing strategy for binary fingerprints.

### Conceptual Links (not citation-based)
- [Distortion Discriminant Analysis for Audio Fingerprinting](../Burges_2003_DistortionDiscriminantAnalysis/notes.md) - this paper solves the complementary search/indexing side after a fingerprint exists; DDA solves robust learned feature generation.
- [A Highly Robust Audio Fingerprinting System](../Haitsma_2002_RobustAudioFingerprinting/notes.md) - this paper assumes Haitsma/Kalker-style binary fingerprints and focuses on how to search them efficiently at scale.
- [Waveprint: Efficient wavelet-based audio fingerprinting](../Baluja_2008_WaveprintEfficientWavelet-basedAudio/notes.md) - both avoid exhaustive search in large catalogs; Miller uses byte-trie probabilistic pruning over binary fingerprints, while Waveprint uses MinHash/LSH over sparse wavelet features.
- [Robust Quad-Based Audio Fingerprinting](../Sonnleitner_2016_RobustQuad-BasedAudioFingerprinting/notes.md) - both are approximate search systems for robust audio fingerprints, but the data models differ: continuous quad hashes with near-neighbor lookup versus dense binary Hamming vectors.
