---
title: "PeakNetFP: Peak-based Neural Audio Fingerprinting Robust to Extreme Time Stretching"
authors: "Guillem Cortes-Sebastia, Benjamin Martin, Emilio Molina, Xavier Serra, Romain Hennequin"
year: 2025
venue: "ISMIR 2025"
doi_url: "https://arxiv.org/abs/2506.21086"
pages: 9
arxiv_id: "2506.21086"
---

# PeakNetFP: Peak-based Neural Audio Fingerprinting Robust to Extreme Time Stretching

## Extraction Provenance
Read from local page images `pngs/page-000.png` through `pngs/page-008.png` on 2026-06-10. `page-003.png` and `page-005.png` were regenerated with alpha removed because the PDF transparency initially rendered unreadable black backgrounds. No PDF text extraction was used as the basis for these notes.

## One-Sentence Summary
PeakNetFP is a neural audio fingerprinting model that replaces dense spectrogram input with sparse 3D spectral peaks and applies PointNet++-style hierarchical point-set feature extraction plus NeuralFP-style contrastive learning to handle severe time stretching with far smaller inputs and model size. *(p.1, p.4, p.6)*

## Problem Addressed
Traditional peak-based audio fingerprinting systems are lightweight, scalable, and production-ready but struggle under extreme time stretching, especially for short queries. *(p.1-p.3)* Neural AFP models such as NeuralFP are more robust because they learn from dense spectrograms, but they require more input data, training, GPU compute, and inference memory, which is awkward when fingerprints must be generated on constrained client devices or when owners do not want to share dense reusable representations. *(p.1-p.2)* PeakNetFP asks whether the sparse peak representation used by classical systems can be combined with a modern neural representation learner so the resulting system keeps peak-based efficiency while approaching NeuralFP robustness. *(p.1-p.2)*

## Key Contributions
- Introduces PeakNetFP, described as the first neural AFP system designed specifically around sparse spectral peaks rather than dense spectrograms. *(p.1)*
- Adapts PointNet++ hierarchical point-set feature extraction to audio fingerprinting by treating spectral peaks as point clouds and learning local/global peak neighborhoods. *(p.2-p.4)*
- Reuses the NeuralFP contrastive-learning and retrieval framework so the comparison isolates the effect of changing input representation from dense spectrograms to sparse peaks. *(p.2, p.5)*
- Evaluates under time stretching from 0.5x to 2.0x speed and query lengths from 2 s to 10 s, with 1 s queries excluded because stretched versions over 1.0x would become smaller than the NeuralFP window. *(p.5)*
- Reports over 90% HR@1 across 0.5x to 2.0x stretching, near-NeuralFP performance in common 0.7x-1.4x stretching, and much better robustness than QuadFP under extreme factors. *(p.6)*
- Reports efficiency advantages versus NeuralFP: 256 3D peaks as input instead of 256 x 32 spectrograms, 169k trainable parameters instead of 16.9M, and 800 MiB inference memory instead of 2338 MiB for catalog embedding generation on an RTX 3090. *(p.6)*

## Study Design
- **Type:** Algorithm design and benchmark evaluation for neural audio fingerprinting under time stretching. *(p.1-p.6)*
- **Population:** FMA-derived 30-second clips for training and test query/database construction, plus a 100,000-track Test-Dummy-DB reference set with average track length 278 seconds. *(p.5)*
- **Intervention(s):** PeakNetFP trained for 100 epochs with time-stretch augmentation on sparse peak inputs and NT-Xent contrastive learning. *(p.4-p.5)*
- **Comparator(s):** NeuralFP as a dense-spectrogram neural baseline and QuadFP as an advanced traditional peak-based baseline; QuadFP implementation was recreated by the authors because no public implementation was available. *(p.2-p.6)*
- **Primary endpoint(s):** Top-1 hit rate HR@1 under stretching factors 0.5, 0.6, 0.7, 0.8, 0.9, 0.975, 1.0, 1.05, 1.1, 1.2, 1.4, 1.6, 1.8, and 2.0. *(p.5)*
- **Secondary endpoint(s):** Query-length sensitivity, model/input size, trainable parameters, and inference memory. *(p.5-p.6)*
- **Follow-up:** No longitudinal follow-up; this is a controlled benchmark.

## Methodology
PeakNetFP starts from sparse spectral peaks extracted from a Mel spectrogram. The paper uses local maxima in the Mel spectrogram with 3 x 3 kernels and stride 1 as a proxy for traditional AFP peak extraction, selecting the 256 highest-amplitude local maxima per 1-second segment. This intentionally avoids tuning to one legacy peak extractor while preserving the sparse peak interface. *(p.3-p.4)*

The model treats peaks as an unordered point set similar to a computer-vision point cloud. A first Set Abstraction (SA) layer samples anchor peaks, groups neighboring peaks around each anchor by query-ball radius, extracts local features with an MLP and max pooling, and concatenates multi-scale outputs. A second SA layer repeats this with fewer anchors and larger receptive fields. The final SA-like block groups all points into one global 128-dimensional feature vector used as the fingerprint. *(p.4)*

Training follows NeuralFP's NT-Xent contrastive framework on 1-second windows with 50% overlap. Each mini-batch contains `N` samples and `N` augmented replicas of the same samples, yielding `2N` inputs. Positive pairs are the original/augmented versions of the same item; all other `2(N-1)` points in the mini-batch act as negatives. *(p.4-p.5)*

Retrieval follows the NeuralFP evaluation setup: segment embeddings are indexed with an Inverted File Product Quantization index built with Faiss, 20 candidate segments are retrieved, sequence matching compares candidate segment embeddings by inner product, and results are ranked by the sequence matching score. *(p.5)*

## Key Equations / Statistical Models

$$
\ell(i,j) = -\log \frac{\exp(a_{i,j}/\tau)}{\sum_{k=1}^{2N}\mathbf{1}_{k \ne j}\exp(a_{i,k}/\tau)}
$$

Where `z_i` and `z_j` are embeddings for a positive pair, `a_{i,j} = z_i^T z_j` is their similarity, `tau` is the softmax temperature, `2N` is mini-batch size, and the indicator excludes the anchor-positive pair from the denominator as printed in the paper. Computing Top-1 in the softmax is treated as equivalent to maximum inner product search. *(p.5)*

$$
\mathcal{L} = \frac{1}{2N}\sum_{k=1}^{N}\left[\ell(2k-1,2k) + \ell(2k,2k-1)\right]
$$

Where the final loss averages both directions of every positive pair in the mini-batch. *(p.5)*

## Parameters

| Name | Symbol | Units | Default | Range | Page | Notes |
|------|--------|-------|---------|-------|------|-------|
| Input segment duration | - | seconds | 1 | - | p.4 | PeakNetFP/NeuralFP operate on 1-second windows. |
| Segment overlap | - | percent | 50 | - | p.4 | Used in the contrastive framework. |
| Selected peaks per segment | - | peaks | 256 | - | p.4 | Highest-amplitude local maxima per 1-second segment. |
| Local-max kernel | - | bins x frames | 3 x 3 | - | p.3 | Used over Mel spectrogram with stride 1. |
| Local-max stride | - | bins/frames | 1 | - | p.3 | Proxy peak extractor for traditional AFP peaks. |
| SA + MSG 1 anchors | `N` | anchors | 200 | - | p.5 | Table 1 first abstraction layer. |
| SA + MSG 1 sublayer 1 radius | `R` | normalized distance | 0.1 | - | p.5 | Group size `G=4`, MLP dims 16/16/32. |
| SA + MSG 1 sublayer 2 radius | `R` | normalized distance | 0.2 | - | p.5 | Group size `G=8`, MLP dims 32/32/64. |
| SA + MSG 1 sublayer 3 radius | `R` | normalized distance | 0.3 | - | p.5 | Group size `G=16`, MLP dims 32/48/64. |
| SA + MSG 2 anchors | `N` | anchors | 100 | - | p.5 | Table 1 second abstraction layer. |
| SA + MSG 2 sublayer 1 radius | `R` | normalized distance | 0.2 | - | p.5 | Group size `G=4`, MLP dims 32/32/64. |
| SA + MSG 2 sublayer 2 radius | `R` | normalized distance | 0.3 | - | p.5 | Group size `G=8`, MLP dims 64/64/128. |
| SA + MSG 2 sublayer 3 radius | `R` | normalized distance | 0.4 | - | p.5 | Group size `G=16`, MLP dims 64/64/128. |
| Final fingerprint dimension | - | dimensions | 128 | - | p.4-p.5 | Final global feature vector from the last SA block. |
| Final SA MLP dimensions | - | dimensions | 128, 256, 128 | - | p.5 | Table 1 final global block. |
| Training epochs | - | epochs | 100 | - | p.5 | Same for PeakNetFP and NeuralFP. |
| Batch size | - | samples | 240 | - | p.5 | Adam optimizer used. |
| Candidate segments retrieved | - | candidates | 20 | - | p.5 | IVFPQ/Faiss retrieval stage. |
| Query lengths | - | seconds | 2, 3, 5, 6, 10 | - | p.5 | 1-second queries excluded. |
| Positive training segments | - | segments | 2000 | - | p.5 | Same 2000 segments selected from 500 clips as NeuralFP evaluation. |
| Train subset clips | - | clips | 10000 | - | p.5 | 30-second clips extracted from FMA medium. |
| Test-Query/DB clips | - | clips | 500 | - | p.5 | 30-second clips. |
| Test-Dummy-DB size | - | tracks | 100000 | - | p.5 | Full tracks, average length 278 seconds. |
| Time-stretch factors over 1.0 | - | speed factor | - | 1.05, 1.1, 1.2, 1.4, 1.6, 1.8, 2.0 | p.5 | Generated with SOX for testing. |
| Time-stretch factors below 1.0 | - | speed factor | - | 0.975, 0.95, 0.9, 0.8, 0.7, 0.6, 0.5 | p.5 | Factor 2 doubles tempo; factor 0.5 halves tempo. |
| PeakNetFP trainable parameters | - | parameters | 169000 | - | p.6 | About 100x fewer than NeuralFP. |
| NeuralFP trainable parameters | - | parameters | 16.9M | - | p.6 | Dense spectrogram baseline. |
| PeakNetFP inference memory | - | MiB | 800 | - | p.6 | Batch size 125 on one RTX 3090. |
| NeuralFP inference memory | - | MiB | 2338 | - | p.6 | Same RTX 3090 setting. |

## Effect Sizes / Key Quantitative Results

| Outcome | Measure | Value | CI | p | Population/Context | Page |
|---------|---------|-------|----|---|--------------------|------|
| PeakNetFP robustness across full stretch range | HR@1 | >90% | - | - | Stretching factors 0.5 to 2.0 | p.1, p.6 |
| PeakNetFP vs NeuralFP in common stretch range | HR@1 maximum gap | +/-0.7 percentage points | - | - | Stretching factors 0.7 to 1.4 | p.6 |
| PeakNetFP vs NeuralFP at most extreme factor | HR@1 gap | 1.85 percentage points | - | - | Stretch factor 0.5 | p.6 |
| PeakNetFP minimum query length for extreme factors | HR@1 | >0.9 | - | - | Requires at least 5-second queries at extreme factors | p.6 |
| QuadFP at 0.5 stretch | HR@1 | 3.6% | - | - | Figure 4 discussion | p.6 |
| QuadFP custom implementation, 2 s query | HR@1 | 48% | - | - | Authors' FMA evaluation versus 28% in original paper's 2.5 s query setting | p.6 |
| QuadFP custom implementation, 20 s query comparison | HR@1 | 94% | - | - | Slightly worse than 98% in original paper | p.6 |
| PeakNetFP input size reduction | Input representation | 11x smaller | - | - | 256 3D peaks versus NeuralFP 256 x 32 spectrograms | p.6 |
| PeakNetFP parameter reduction | Trainable parameters | 100x fewer | - | - | 169k versus 16.9M | p.6 |
| PeakNetFP inference memory reduction | GPU memory | 800 MiB vs 2338 MiB | - | - | Catalog embedding generation on RTX 3090 | p.6 |

## Methods & Implementation Details
- Input peaks are 3D sparse spectral coordinates extracted from a third-party-style traditional AFP system; the paper's implementation uses Mel-spectrogram local maxima as a neutral proxy. *(p.3-p.4)*
- Peak selection keeps the 256 highest-amplitude local maxima per 1-second segment, so the network sees only prominent sparse spectral events rather than dense spectrogram grids. *(p.4)*
- The architecture is PointNet++-inspired: Set Abstraction layers sample anchor peaks, group local neighborhoods with query balls, apply MLP feature extraction, pool local features, and concatenate multi-scale outputs. *(p.4)*
- Query-ball grouping is important because peak positions are irregular; unlike convolutions over a fixed grid, query balls adapt neighborhoods to actual spatial peak proximity. *(p.4)*
- The G+FE block has three parallel sublayers; for each sublayer `j`, `R_j` is query-ball radius, `G_j` is the number of closest peaks in the group, and `A_j`, `B_j`, `C_j` are the three MLP layer dimensions. *(p.4-p.5)*
- Multi-scale grouping concatenates parallel local features to capture fine and coarse neighborhoods at each abstraction level. *(p.4)*
- The final SA layer groups all points together and emits one 128-dimensional global descriptor, used directly as the fingerprint. *(p.4)*
- Training augmentation uses time stretching at the spectrogram level with bilinear interpolation on the time axis. The authors intentionally avoid waveform-based stretching for training so the model does not overfit quirks of one stretch algorithm. *(p.5)*
- Testing uses SOX to generate realistic time-stretched queries from the DB tracks. *(p.5)*
- The test set is publicly available on Zenodo, and the code/model are linked from the paper footnote. *(p.2, p.5)*
- QuadFP was reimplemented because no public implementation exists; the authors follow original key aspects such as more query quads than reference quads and cascading heuristics for filtering irrelevant quads. *(p.5)*

## Figures of Interest
- **Figure 1 (p.3):** Overview of NeuralFP, PeakNetFP, and QuadFP. It shows PeakNetFP learning from the same sparse peak input as QuadFP but inside the same contrastive framework as NeuralFP.
- **Figure 2 (p.4):** PeakNetFP architecture overview: input peaks -> sampling -> G+FE -> MSG -> repeated abstraction -> final G+FI/global fingerprint.
- **Figure 3 (p.4):** Detailed G+FE block for second layer, showing grouping by query ball, normalization, three-layer MLP, and max pooling.
- **Figure 4 (p.6):** HR@1 versus stretching factor for NeuralFP, PeakNetFP, and QuadFP across query lengths. PeakNetFP tracks NeuralFP closely and remains far above QuadFP outside mild stretch ranges.

## Results Summary
PeakNetFP consistently beats QuadFP under time stretching, especially outside mild tempo changes. QuadFP remains viable near 0.9x-1.1x but collapses near 0.5x and 2.0x because strong stretching appears to leave too few preserved quads. *(p.6)* PeakNetFP approaches NeuralFP for common time-stretch factors, with only a small gap in the 0.7x-1.4x range, but NeuralFP remains stronger at the most extreme factors because it uses dense spectrogram input. *(p.6)* The practical payoff is efficiency: PeakNetFP consumes much smaller input, has many fewer parameters, and needs less inference memory for catalog embedding generation. *(p.6)*

## Limitations
- PeakNetFP still trails NeuralFP at the most extreme stretch factors, with a reported maximum gap of 1.85 HR@1 points at 0.5x. *(p.6)*
- For extreme stretching, PeakNetFP needs at least 5-second queries to keep performance systematically above 0.9 HR@1. *(p.6)*
- Training augmentation stretches spectrograms with bilinear interpolation rather than waveform audio; this is a deliberate anti-overfitting choice but may differ from real algorithms at test time. *(p.5)*
- The work focuses on time stretching; future work is needed for other transformations such as pitch shifting. *(p.6)*
- QuadFP comparison uses the authors' own implementation because there is no public QuadFP implementation, and their reproduction differs from the original paper because datasets and implementation details differ. *(p.5-p.6)*

## Arguments Against Prior Work
- Classical peak-based AFP systems are scalable and do not need training but significantly underperform under extreme conditions such as strong time stretching. *(p.2-p.3)*
- QuadFP is one of the strongest peak-based baselines, but earlier results indicate degraded accuracy for very short queries; the authors expect this to be worse in industrial settings with fewer quads per second. *(p.3)*
- NeuralFP and related representation-learning systems require dense inputs and training/inference resources that may be unsuitable for embedded or client-side fingerprint generation. *(p.1-p.2)*
- Existing time-stretching methods such as Panako, Son, George/Thunjhunwala, and SAMAF either use longer queries, smaller datasets, limited stretch ranges, or lose accuracy under strong stretching. *(p.3)*

## Design Rationale
- Sparse peaks are retained because they are lightweight, widely used in production AFP, hard to repurpose beyond fingerprinting, and align with existing client/server upload constraints. *(p.1-p.2)*
- PointNet++ is selected because peaks form an irregular point cloud, not a dense image grid, so query-ball neighborhood grouping gives a better inductive bias than fixed convolution kernels. *(p.4)*
- The paper keeps NeuralFP's contrastive framework so the experiment isolates whether sparse peaks can support a competitive neural fingerprint when the training/retrieval machinery is held close to the neural baseline. *(p.2, p.5)*
- Training uses spectrogram-domain stretching rather than SOX to reduce overfitting to a particular waveform stretching implementation; test-time uses SOX to represent realistic queries. *(p.5)*

## Testable Properties
- The implementation should select 256 highest-amplitude local maxima per 1-second segment before feeding PeakNetFP. *(p.4)*
- The final fingerprint should be 128-dimensional after the last global grouping block. *(p.4-p.5)*
- The architecture should have two SA+MSG layers with 200 and 100 anchors before the final global SA block. *(p.5)*
- Query-ball group sizes should be 4, 8, and 16 in each MSG layer, with radii 0.1/0.2/0.3 for layer 1 and 0.2/0.3/0.4 for layer 2. *(p.5)*
- Evaluation should include stretch factors from 0.5x to 2.0x and query lengths 2, 3, 5, 6, and 10 seconds. *(p.5)*
- HR@1 should remain above 90% for PeakNetFP across 0.5x-2.0x in the authors' benchmark. *(p.1, p.6)*
- In the common 0.7x-1.4x stretch range, PeakNetFP should be within about +/-0.7 HR@1 points of NeuralFP. *(p.6)*
- PeakNetFP should use about 169k trainable parameters and substantially less inference memory than NeuralFP under the reported implementation. *(p.6)*

## Relevance to Project
This is directly relevant to `audioprint` because it offers an implementation path between classical landmark/peak hashing and dense neural fingerprints: keep sparse peaks as the stable, compact interface, then learn the matching representation over point sets. The most actionable design is a peak-cloud encoder that can share a peak extraction backend with Shazam/Panako/QuadFP-style systems while adding learned robustness for time-stretched queries.

## Open Questions
- [ ] How sensitive is PeakNetFP to the choice of peak extractor once the neutral 3 x 3 local-maximum proxy is replaced with a production peak picker?
- [ ] Does spectrogram-domain stretch augmentation transfer equally well to real DJ/remix time-stretch algorithms beyond SOX?
- [ ] Can the same point-cloud architecture be extended to pitch shift by adding pitch-invariant features or explicit frequency-scale normalization?
- [ ] What are the latency and memory costs on CPU or mobile hardware, not only RTX 3090 catalog embedding generation?
- [ ] Can a hash/index structure exploit the sparse peak origin while using PeakNetFP descriptors?

## Related Work Worth Reading
- NeuralFP/Chang et al. 2021 for the contrastive framework and IVFPQ retrieval backend.
- QuadFP/Sonnleitner and Widmer 2016 for the strongest traditional peak-based baseline under time/frequency scaling.
- Panako/Six and Leman 2014 for time-scale and pitch-modification handling with peak triplets.
- PointNet++/Qi et al. 2017 for hierarchical feature learning on point sets.
- Wang 2003 and Haitsma/Kalker 2002 for classic scalable audio fingerprinting baselines.

## Collection Cross-References

### Already in Collection
- [Neural Audio Fingerprint for High-Specific Audio Retrieval Based on Contrastive Learning](../Chang_2020_NeuralAudioFingerprintHigh-specific/notes.md) - cited as the NeuralFP baseline and reused contrastive training/retrieval framework; PeakNetFP changes the input from dense spectrograms to sparse peak point clouds.
- [Robust Quad-Based Audio Fingerprinting](../Sonnleitner_2016_RobustQuad-BasedAudioFingerprinting/notes.md) - cited as the strongest traditional peak-based comparator for time and frequency scaling robustness.
- [Panako - A Scalable Acoustic Fingerprinting System Handling Time-Scale and Pitch Modification](../Six_2014_PanakoScalableAcousticFingerprinting/notes.md) - cited as a classic Constant-Q peak-triplet fingerprint designed for pitch and time-scale modification.
- [An Industrial-Strength Audio Search Algorithm](../Wang_2003_IndustrialStrengthAudioSearch/notes.md) - cited as the Shazam peak-pair landmark baseline that established scalable industrial audio search.
- [A Highly Robust Audio Fingerprinting System](../Haitsma_2002_RobustAudioFingerprinting/notes.md) - cited as a classic robust subfingerprint baseline.
- [AudioPrint: An Efficient Audio Fingerprint System Based on a Novel Cost-Less Synchronization Scheme](../Ramona_2013_AudioPrintEfficientAudioFingerprint/notes.md) - cited as a broadcast-monitoring audio fingerprint that improves synchronization and pitch-shift robustness.
- [Audio Fingerprinting with Holographic Reduced Representations](../Fujita_2024_AudioFingerprintingHolographicReduced/notes.md) - cited as a neural audio fingerprinting variant; useful contrast because Fujita/Komatsu reduces stored dense embedding count with HRR, while PeakNetFP reduces input/model cost by learning from sparse peaks.

### New Leads (Not Yet in Collection)
- Qi et al. (2017) - "PointNet++: deep hierarchical feature learning on point sets in a metric space" - core point-cloud architecture adapted to sparse spectral peaks.
- Gfeller et al. (2017) - "Now Playing: Continuous low-power music recognition" - low-power neural music recognition predecessor.
- Yao et al. (2018), SAMAF (2020), and George/Thunjhunwala (2015) - time-stretching AFP methods cited as prior specialized baselines.

### Supersedes or Recontextualizes
- (none)

### Cited By (in Collection)
- (none found)

### Conceptual Links (not citation-based)
- [Enhancing Neural Audio Fingerprint Robustness to Audio Degradation for Music Identification](../Araz_2025_EnhancingNeuralAudioFingerprint/notes.md) - Strong connection: Araz et al. provide the realistic degradation, batch construction, and triplet-loss training rules that could be tested on PeakNetFP's sparse-peak neural architecture.
- [Audio Fingerprinting with Holographic Reduced Representations](../Fujita_2024_AudioFingerprintingHolographicReduced/notes.md) - Strong connection: both papers make learned audio fingerprints more deployable than dense NeuralFP/NAFP, but they attack different bottlenecks: HRR compresses stored vectors and PeakNetFP compresses the input/model path.
