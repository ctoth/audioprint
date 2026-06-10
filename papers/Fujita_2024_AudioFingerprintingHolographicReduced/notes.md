---
title: "Audio Fingerprinting with Holographic Reduced Representations"
authors: "Yusuke Fujita, Tatsuya Komatsu"
year: 2024
venue: "arXiv"
doi_url: "https://doi.org/10.48550/arXiv.2406.13139"
pages: 5
arxiv_id: "2406.13139"
---

# Audio Fingerprinting with Holographic Reduced Representations

## Extraction Provenance
Read from local page images `pngs/page-000.png` through `pngs/page-004.png` on 2026-06-10. No PDF text extraction was used as the basis for these notes.

## One-Sentence Summary
This paper reduces neural audio-fingerprint database storage by binding consecutive segment embeddings to HRR position vectors with circular convolution, storing one composite fingerprint per block, and recovering block plus within-block position through maximum inner-product search. *(p.1-p.3)*

## Problem Addressed
Neural audio fingerprinting methods such as NAFP improve robustness and high-specific retrieval, but they store many dense real-valued fingerprints per audio track to preserve short time resolution. *(p.1)* Approximate MIPS tools such as LSH and product quantization reduce search cost but do not reduce the number of fingerprints that must be stored and searched. *(p.1)* Simple aggregation methods can reduce storage, but decimation loses time resolution and summation loses position distinctions within a group. *(p.1, p.3-p.4)* The authors want a representation that stores fewer vectors while preserving enough position information to recover the original segment location. *(p.1)*

## Key Contributions
- Applies holographic reduced representations to audio fingerprint storage by composing a sequence of fingerprints into one block-level vector using circular convolution with learned or initialized position vectors. *(p.1-p.2)*
- Defines a composite-fingerprint search method that binds a query fingerprint with each possible position vector and runs MIPS against stored composite block vectors, returning both block index and within-block position. *(p.2-p.3)*
- Extends the search to multi-segment queries by creating composite query vectors over sliding windows, compensating block offsets, and summing similarities for consistent block indices. *(p.3)*
- Tests the method with the NAFP setup on FMA-derived training/test/distractor data and FAISS IVF-PQ, comparing against no aggregation, summation, and decimation baselines. *(p.3-p.4)*
- Shows that HRR aggregation keeps better one-second exact position accuracy than summation or decimation at the same storage-reduction factor, while longer queries recover much of the no-aggregation accuracy. *(p.4)*
- Tests HRR-aware training of the neural fingerprinter and finds little or no significant improvement, motivating future work on nonlinear aggregation and HRR parameter refinement. *(p.3-p.4)*

## Study Design
- **Type:** Algorithm and benchmark evaluation for audio fingerprint retrieval. *(p.3-p.4)*
- **Population:** FMA-derived audio subsets: `fma_medium` for training, a 500-song 30-second `test-DB`, noisy augmented test queries from `test-DB`, and a 10,000-song 30-second `test-dummy-DB` distractor database from `fma_full`. *(p.3)*
- **Intervention(s):** HRR aggregation of `M` consecutive NAFP-style neural fingerprints into one composite fingerprint, with optional HRR-aware training. *(p.2-p.4)*
- **Comparator(s):** No aggregation, summation aggregation, decimation aggregation, and HRR with or without HRR-aware training. *(p.4)*
- **Primary endpoint(s):** Top-1 hit rate percent for exact retrieval over query lengths of 1, 2, 3, 5, and 10 seconds. *(p.4)*
- **Secondary endpoint(s):** For one-second queries, Top-1 exact match and Top-1 near match rate, where near match uses the paper's +/-500 ms tolerance. *(p.4)*
- **Follow-up:** Not applicable; this is an algorithmic retrieval study.

## Methodology
The baseline neural audio fingerprinter maps a length-`T` audio feature sequence `A in R^{F x T}` to a `D`-dimensional fingerprint `x`. Training follows NAFP's contrastive setup: for each training batch of clean fingerprints `X` and augmented replicas `R`, a contrastive loss makes each original close to its replica and far from other examples. *(p.2)*

The HRR layer starts with `M` position vectors `p^{(1)}, ..., p^{(M)} in R^D`. The database fingerprint sequence is partitioned into blocks of `M` consecutive fingerprints. For each block `k`, the method circularly convolves each segment fingerprint with its position vector and sums the results to form one composite fingerprint `s^{(k)}`. Only `s^{(k)}` is stored, so storage is reduced by a factor of `M` compared with storing all individual fingerprints. *(p.2)*

At query time, a one-segment query fingerprint `q` is bound with each position vector `p^{(m)}`. The system searches all stored composite fingerprints by MIPS and returns the block index and position index that maximize similarity. This exploits the HRR property that if `q` is one constituent of a composite vector, then `q \otimes p^{(m)}` should have high similarity to the corresponding composite fingerprint. *(p.2-p.3)*

For longer queries, the method forms a sequence of composite query fingerprints by sliding a window of length `M` over consecutive query fingerprints. It retrieves top-`K` block candidates for each composite query, compensates the offset by `\hat{k} - i`, and sums similarities assigned to the same compensated block. The final output is the block index with the highest sequence-level score. *(p.3)*

For HRR-aware training, the authors generate composite fingerprints from a training batch using the current network's outputs and position vectors, bind augmented replicas with aligned positions, and replace the original NAFP contrastive loss with losses that include HRR composition noise. The modified loss has one term from composite-to-bound-replica retrieval and one term from bound-replica-to-composite retrieval, with the second term split by position to force one-to-one mapping. *(p.3)*

## Key Equations / Statistical Models

$$
x = f(A)
$$

Where `f` is the neural fingerprinting function, `A in R^{F x T}` is a feature sequence, and `x in R^D` is the output fingerprint. *(p.2)*

$$
r = f(\operatorname{Aug}(A))
$$

Where `Aug(A)` is an augmented replica of the same audio segment and `r` is the replica fingerprint. *(p.2)*

$$
\mathcal{L}(R, X) =
-\sum_{i=0}^{B}
\log
\frac{\exp(\operatorname{sim}(x^{(i)}, r^{(i)})/\tau)}
{\sum_{j=1}^{B}\exp(\operatorname{sim}(x^{(j)}, r^{(i)})/\tau)}
$$

Where `X = {x^{(1)}, ..., x^{(B)}}` is a batch of clean fingerprints, `R = {r^{(1)}, ..., r^{(B)}}` is the corresponding batch of augmented replicas, `sim` is cosine similarity, and `\tau` is the temperature. *(p.2)*

$$
\mathcal{L}_{\mathrm{NAFP}} =
\left(\mathcal{L}(R, X) + \mathcal{L}(R, X)'\right) / 2
$$

Where the reverse-direction loss encourages one-to-one correspondence between clean and replica fingerprints. *(p.2)*

$$
a \otimes b = \mathcal{F}^{-1}(\mathcal{F}(a)\mathcal{F}(b))
$$

Where `\otimes` is circular convolution and `\mathcal{F}` is the discrete Fourier transform. *(p.2)*

$$
e = a \otimes b + c \otimes d \in R^D
$$

Where summation bundles multiple bound vectors into one composite vector with the same dimensionality. *(p.2)*

$$
\hat{a} = e \otimes b^\dagger =
\mathcal{F}^{-1}\left(\mathcal{F}(e)\mathcal{F}\left(\frac{1}{b}\right)\right)
$$

Where `b^\dagger = \mathcal{F}^{-1}(\mathcal{F}(1/b))`; recovering `a` introduces noise from the other bundled vectors. *(p.2)*

$$
s^{(k)} = \sum_{m=1}^{M} x^{(k,m)} \otimes p^{(m)}
\quad \left(1 \le k \le \left\lfloor N/M \right\rfloor\right)
$$

Where `k` is the block index, `M` is block size, `p^{(m)} in R^D` is the `m`-th position vector, and `x^{(k,m)} = x^{((k-1)M + m)}` is the `m`-th fingerprint in the `k`-th block. *(p.2)*

$$
\hat{k}, \hat{m} =
\arg\max_{k,m} \operatorname{sim}\left(q \otimes p^{(m)}, s^{(k)}\right)
\quad (1 \le m \le M)
$$

Where `q in R^D` is a query fingerprint; the output is the block index and within-block position maximizing similarity. *(p.3)*

$$
q'^{(i)} = \sum_{m=1}^{M} q^{(i+m-1)} \otimes p^{(m)}
\quad (1 \le i \le L - M + 1)
$$

Where `L` is the number of consecutive query fingerprints; each `q'^{(i)}` is a composite query over an `M`-fingerprint window. *(p.3)*

$$
v^{(b)} = r^{(b)} \otimes p_{b \bmod M}
\quad (1 \le b \le B)
$$

Where HRR-aware training binds each replica fingerprint to the position vector aligned with its composite-fingerprint batch position. *(p.3)*

$$
\mathcal{L}'(V, S) =
-\sum_{b=1}^{B}
\log
\frac{\exp(\operatorname{sim}(s^{(\lceil b/M \rceil)}, v^{(b)}))}
{\sum_{k=1}^{B/M}\exp(\operatorname{sim}(s^{(k)}, v^{(b)}))}
$$

Where `S = {s^{(1)}, ..., s^{(B/M)}}` is a batch of composite fingerprints and `V = {v^{(1)}, ..., v^{(B)}}` is a batch of position-bound replicas. *(p.3)*

$$
\mathcal{L}''(S, V) =
-\sum_{m=1}^{M}\sum_{k=1}^{B/M}
\log
\frac{\exp(\operatorname{sim}(s^{(k)}, v^{(k,m)}))}
{\sum_{k'=1}^{B/M}\exp(\operatorname{sim}(s^{(k')}, v^{(k,m)}))}
$$

Where `v^{(k,m)} = v^{((k-1)M + m)}`; splitting by position forces one-to-one mapping in the loss calculation. *(p.3)*

$$
\mathcal{L}_{\mathrm{NAFP-HRR}} =
\left(\mathcal{L}'(S, V) + \mathcal{L}''(V, S)\right) / 2
$$

Where the final HRR-aware training loss mixes the composite-to-replica and replica-to-composite terms. *(p.3)*

## Parameters

| Name | Symbol | Units | Default | Range | Page | Notes |
|------|--------|-------|---------|-------|------|-------|
| Fingerprint dimension | `D` | dimensions | 512 | 128 in prior NAFP; 512 used here | p.3-p.4 | Larger than NAFP's 128 because HRR needs enough dimensionality to bind multiple vectors. |
| Aggregation block size | `M` | fingerprints | 2 or 4 | 2-4 tested | p.3-p.4 | Storage reduction factor equals `M`; tables report both values. |
| Training batch size | `B` | fingerprints | 640 | - | p.3 | Used for network training. |
| Initial learning rate | - | - | 1e-4 | - | p.3 | Adam optimizer. |
| Cosine decay floor | - | - | 1e-6 | - | p.3 | Decayed over 100K steps. |
| Training steps | - | steps | 100000 | - | p.3 | For neural fingerprinter training. |
| Temperature | `\tau` | dimensionless | 0.05 | - | p.3 | Contrastive loss temperature. |
| IVF-PQ centroids | - | centroids | 200 | - | p.4 | FAISS inverted file index with product quantization. |
| IVF-PQ code size | - | bytes | 64 | - | p.4 | Code size for FAISS IVF-PQ. |
| IVF-PQ bits per index | - | bits | 8 | - | p.4 | Product-quantization index setting. |
| Query length | - | seconds | varies | 1, 2, 3, 5, 10 | p.4 | Used in Top-1 hit-rate tables. |
| Near-match tolerance | - | ms | +/-500 | - | p.4 | Used only for Table 2 near-match evaluation. |
| Time offset augmentation | - | ms | - | up to +/-200 | p.3 | Used in noisy query augmentation pipeline. |
| Noise SNR augmentation | - | dB | - | 0-10 | p.3 | AudioSet background noise mixing range. |
| Training corpus size | - | songs | 10000 | - | p.3 | `fma_medium` training subset, 30 seconds per song. |
| Test database size | - | songs | 500 | - | p.3 | `test-DB`, 30 seconds per song. |
| Distractor database size | - | songs | 10000 | - | p.3 | `test-dummy-DB`, sampled from `fma_full`, 30 seconds per song. |

## Effect Sizes / Key Quantitative Results

| Outcome | Measure | Value | CI | p | Population/Context | Page |
|---------|---------|-------|----|---|--------------------|------|
| No aggregation, 1 s query | Top-1 hit rate | 71.1% | - | - | `D=512`, `M=1` baseline | p.4 |
| No aggregation, 10 s query | Top-1 hit rate | 99.4% | - | - | `D=512`, `M=1` baseline | p.4 |
| HRR, `M=2`, 1 s query | Top-1 hit rate | 58.8% | - | - | Better than summation 31.2% and decimation 39.0% | p.4 |
| HRR, `M=2`, 10 s query | Top-1 hit rate | 97.8% | - | - | Slightly below no aggregation 99.4% | p.4 |
| HRR, `M=4`, 1 s query | Top-1 hit rate | 31.0% | - | - | Better than summation 3.0% and decimation 19.3% | p.4 |
| HRR, `M=4`, 10 s query | Top-1 hit rate | 96.0% | - | - | Better than summation 89.8% and decimation 92.8% | p.4 |
| HRR, `M=2`, 1 s exact/near | Top-1 exact / near | 58.8% / 60.4% | - | - | Near match does not materially exceed exact | p.4 |
| Summation, `M=2`, 1 s exact/near | Top-1 exact / near | 31.2% / 62.9% | - | - | Near match much better than exact, indicating lost position resolution | p.4 |
| Decimation, `M=2`, 1 s exact/near | Top-1 exact / near | 39.0% / 45.0% | - | - | Time-position loss remains visible | p.4 |
| HRR-aware training, `M=2`, 10 s | Top-1 hit rate | 98.1% | - | - | Slight improvement over HRR 97.8%; not significant by authors' discussion | p.4 |
| HRR-aware training, `M=4`, 10 s | Top-1 hit rate | 97.0% | - | - | Only case where `M=4` HRR-aware training beats base HRR at query length 10 | p.4 |

## Methods & Implementation Details
- Use an existing NAFP-style encoder: log-scaled Mel spectrogram input representing one second of audio with a 0.5-second shift; eight convolutional encoder layers with separable convolution, layer normalization, and ReLU; projection layer; L2 normalization. *(p.3)*
- Store composite fingerprints as block records: each record needs the composite vector `s^{(k)}` and block index `k`; the within-block position is recovered by trying all `p^{(m)}` query bindings. *(p.2-p.3)*
- Initialize `M` position vectors `p^{(m)} in R^D`; the paper does not give a special learned initialization or orthogonalization procedure, so a reimplementation should test random unit vectors and possibly fixed seed reproducibility. *(p.2-p.3)*
- Use circular convolution efficiently in the Fourier domain for both database composition and query binding. *(p.2)*
- For database ingestion, segment each audio item into consecutive fingerprints, group every `M` fingerprints into a block, and compute `s^{(k)}`. If the fingerprint count is not divisible by `M`, the paper's equation uses `floor(N/M)` and does not specify tail handling. *(p.2)*
- For one-segment search, evaluate `M` query variants `q \otimes p^{(m)}` and run MIPS against the composite database; choose the best `(k, m)` pair. *(p.3)*
- For sequence search, form `L-M+1` composite query windows, run top-`K` retrieval per window, compensate each candidate block index by the window offset, and sum similarities by compensated block index. The paper does not state the value of `K`. *(p.3)*
- Use FAISS IVF-PQ for MIPS in the experiments, configured with 200 centroids, code size 64, and 8 bits per index. *(p.4)*
- Query corruption pipeline uses random time offset up to +/-200 ms, AudioSet background noise at 0-10 dB SNR, and impulse-response convolution using two public impulse-response datasets. *(p.3)*
- The evaluation metric is Top-1 hit rate: `Q_hit / Q`, where `Q` is the number of query fingerprints and `Q_hit` is the number whose maximum-similarity query hits as Top-1. *(p.4)*

## Figures of Interest
- **Figure 1 (p.2):** Database composition pipeline: segment-level fingerprints are bound with position vectors, summed, normalized or combined into a stored composite fingerprint, and written to the database with block index `k`.
- **Figure 2 (p.3):** Query pipeline: a query fingerprint is bound to each possible position, searched by MIPS against the database, and decoded to block index plus position.
- **Table 1 (p.4):** Main Top-1 hit-rate comparison across no aggregation, summation, decimation, and HRR for `M=2` and `M=4`.
- **Table 2 (p.4):** Exact versus near-match comparison for one-second query; shows summation can appear reasonable under near-match but fails exact position recovery.
- **Table 3 (p.4):** HRR-aware training ablation; shows little improvement over the pretrained/base HRR method.

## Results Summary
No aggregation remains strongest, reaching 71.1%, 90.4%, 95.1%, 97.9%, and 99.4% Top-1 for 1, 2, 3, 5, and 10-second queries respectively. *(p.4)* HRR with `M=2` reaches 58.8%, 83.8%, 90.9%, 95.1%, and 97.8%, outperforming summation and decimation at every query length. *(p.4)* HRR with `M=4` degrades more sharply at short query lengths but still outperforms summation and decimation at every query length, with 31.0%, 58.3%, 45.0%, 79.0%, and 96.0%. *(p.4)* The `M=4` 3-second result is anomalously lower than 2 seconds, and the paper does not explain the nonmonotonicity. *(p.4)*

The near-match comparison shows why simple summation is not a good replacement for HRR: for `M=2`, summation's one-second Top-1 near match is 62.9% while exact match is only 31.2%, implying it often finds the right neighborhood but loses exact position. *(p.4)* HRR's exact and near match are close, 58.8% and 60.4%, supporting the authors' claim that HRR better discriminates within-block position. *(p.4)* HRR-aware training has at best minor gains: for `M=2`, Top-1 at 10 seconds rises from 97.8% to 98.1%, while some shorter query lengths are flat or worse; for `M=4`, only the 10-second result clearly improves from 96.0% to 97.0%. *(p.4)*

## Limitations
- HRR aggregation still causes accuracy degradation relative to storing every fingerprint, especially for short one-second queries and larger block size `M=4`. *(p.4)*
- HRR-aware training does not produce significant improvement in the reported experiments. *(p.4)*
- The authors hypothesize that HRR's linear operations limit representational capacity, but they do not test nonlinear aggregation methods. *(p.4)*
- The paper evaluates only FMA-derived data and suggests larger and more diverse datasets are needed to assess scalability and applicability. *(p.4)*
- Important implementation details are unspecified: top-`K` for sequence retrieval, position-vector initialization, tail-block handling when `N` is not divisible by `M`, composite-vector normalization, and exact query count. *(p.2-p.4)*

## Arguments Against Prior Work
- Hash-based fingerprinting can be efficient but is affected by noise and distortions in the query audio, causing feature-extraction degradation and incorrect fingerprints. *(p.1)*
- Neural audio fingerprinting improves robustness and exact short-window search but increases storage because it stores dense real-valued vectors at high temporal resolution. *(p.1)*
- LSH and PQ improve computational efficiency for MIPS-like search but do not reduce the number of fingerprints that must be searched. *(p.1)*
- Decimation reduces storage by discarding fingerprints, but losing members of the sequence hurts accuracy and time resolution. *(p.1, p.4)*
- Summation reduces storage but does not preserve within-block position, as shown by the large exact/near gap in Table 2. *(p.4)*

## Design Rationale
- HRR is chosen because circular convolution binds an item vector to a position vector while summation bundles multiple bound items into a single vector in the same dimension. *(p.1-p.2)*
- The method avoids inverse recovery for search; instead of reconstructing each stored member, it checks whether a bound query vector is contained in a composite vector by similarity. This lets existing MIPS infrastructure handle containment search. *(p.2)*
- The position-vector loop preserves time resolution: trying `q \otimes p^{(m)}` for every possible `m` gives a decoded within-block position instead of just a block hit. *(p.3)*
- The model uses pretrained NAFP-style fingerprints because the HRR aggregation can work with any pretrained fingerprinter; HRR-aware training is explored only as an optional improvement. *(p.3)*

## Testable Properties
- Storing HRR composite fingerprints should reduce database vector count by approximately `M` compared with storing all segment-level fingerprints. *(p.2)*
- A one-segment query should require `M` bound query vectors and MIPS searches, one per possible within-block position. *(p.3)*
- With `D=512` and `M=2`, one-second Top-1 exact hit rate should be near 58.8% under the paper's FMA/NAFP/FAISS setup. *(p.4)*
- With `D=512` and `M=2`, ten-second Top-1 hit rate should be near 97.8% for base HRR and 98.1% with HRR-aware training. *(p.4)*
- HRR should have a smaller exact-to-near gap than summation for one-second queries because HRR preserves within-block position. *(p.4)*
- Increasing `M` from 2 to 4 should reduce storage further but substantially hurt short-query accuracy. *(p.4)*
- HRR-aware training should not be assumed to improve performance without a local ablation; the paper's results are mixed and mostly insignificant. *(p.4)*

## Relevance to Project
This is directly relevant if `audioprint` stores dense learned segment embeddings and needs to reduce index size without collapsing temporal localization. The core implementation target is an optional HRR aggregation layer after a neural fingerprinter: bind segment embeddings to position vectors, store composite block embeddings in FAISS, and decode block plus position during query. It is less relevant for sparse landmark-hash systems unless the project adds a dense-vector retrieval path.

## Open Questions
- [ ] What exact random distribution and normalization should be used for the HRR position vectors? *(p.2-p.3)*
- [ ] Should composite fingerprints be normalized before FAISS indexing, and if so at what point? *(p.2-p.4)*
- [ ] What top-`K` was used for multi-segment sequence retrieval? *(p.3)*
- [ ] How should partial trailing blocks be handled when a track length is not divisible by `M`? *(p.2)*
- [ ] Does HRR aggregation work with the project's current classical fingerprints, or only with dense neural embeddings? *(p.2-p.4)*
- [ ] Can nonlinear binding or learned aggregation recover the accuracy lost at `M=4`? *(p.4)*

## Collection Cross-References

### Already in Collection
- [An Industrial-Strength Audio Search Algorithm](../Wang_2003_IndustrialStrengthAudioSearch/notes.md) - cited as the classic industrial sparse-landmark audio search baseline that motivates scalable fingerprint lookup.
- [A Review of Audio Fingerprinting](../Cano_2005_ReviewAudioFingerprinting/notes.md) - cited as the broad survey of audio fingerprinting systems and requirements that frames the storage, robustness, and search tradeoffs.
- [Waveprint: Efficient wavelet-based audio fingerprinting](../Baluja_2008_WaveprintEfficientWavelet-basedAudio/notes.md) - cited as a classical wavelet/LSH fingerprinting system that reduces search cost using compact handcrafted signatures.
- [Neural Audio Fingerprint for High-Specific Audio Retrieval Based on Contrastive Learning](../Chang_2020_NeuralAudioFingerprintHigh-specific/notes.md) - cited as the NAFP architecture, training setup, FMA-derived benchmark, and IVF-PQ retrieval backend reused by this HRR aggregation work.

### New Leads (Not Yet in Collection)
- Gionis, Indyk, and Motwani (1999) - "Similarity search in high dimensions via hashing" - foundational LSH reference for high-dimensional similarity search.
- Jegou, Douze, and Schmid (2011) - "Product quantization for nearest neighbor search" - product-quantization method cited for MIPS/storage efficiency.
- Plate (1995) - "Holographic reduced representations" - core HRR binding/bundling formalism used by the paper.
- Nickel, Rosasco, and Poggio (2016) - "Holographic embeddings of knowledge graphs" - related HRR-style embedding use case cited for background.
- Ganesan et al. (2021) - "Learning with holographic reduced representations" - HRR-aware training precedent that motivates the optional training experiment.
- Johnson, Douze, and Jegou (2019) - "Billion-scale similarity search with GPUs" - FAISS/IVF-PQ infrastructure reference used for scalable MIPS.

### Supersedes or Recontextualizes
- [Neural Audio Fingerprint for High-Specific Audio Retrieval Based on Contrastive Learning](../Chang_2020_NeuralAudioFingerprintHigh-specific/notes.md) - extends the NAFP dense-vector retrieval path by adding an HRR storage-compression layer after the neural fingerprinter; it does not replace NAFP's training objective or beat no-aggregation accuracy.

### Cited By (in Collection)
- [PeakNetFP: Peak-based Neural Audio Fingerprinting Robust to Extreme Time Stretching](../Cortès-Sebastià_2025_PeakNetFPPeak-basedNeuralAudio/notes.md) - cites this paper as a neural audio fingerprinting variant in the broader line of learned fingerprint methods.

### Conceptual Links (not citation-based)
- [Neural Audio Fingerprint for High-Specific Audio Retrieval Based on Contrastive Learning](../Chang_2020_NeuralAudioFingerprintHigh-specific/notes.md) - Strong connection: this paper uses NAFP as the base dense segment-embedding system and targets one of Chang et al.'s open deployment problems, reducing database memory while preserving exact segment timing as much as possible.
- [PeakNetFP: Peak-based Neural Audio Fingerprinting Robust to Extreme Time Stretching](../Cortès-Sebastià_2025_PeakNetFPPeak-basedNeuralAudio/notes.md) - Strong connection: both papers try to make learned audio fingerprints more practical than dense NeuralFP/NAFP, but Fujita/Komatsu compresses stored dense embeddings with HRR while PeakNetFP reduces input/model cost by learning from sparse peaks.
- [Audio Fingerprinting: Nearest Neighbor Search in High Dimensional Binary Spaces](../Miller_2005_AudioFingerprintingNearestNeighbor/notes.md) - Moderate connection: both isolate the search/storage backend as a separable bottleneck after fingerprint extraction, but Miller optimizes dense binary Hamming-space search while this paper compresses dense real-valued neural embeddings before MIPS.
- [Waveprint: Efficient wavelet-based audio fingerprinting](../Baluja_2008_WaveprintEfficientWavelet-basedAudio/notes.md) - Moderate connection: both import vector-search ideas into audio fingerprinting to reduce database search/storage pressure, but Waveprint uses sparse wavelet signatures plus MinHash/LSH while HRR stores composite dense neural vectors.

## Related Work Worth Reading
- Wang 2003 for industrial landmark hashing and offset voting. *(p.5)*
- Chang et al. 2021 NAFP for the neural audio fingerprint baseline used in this paper. *(p.5)*
- Plate 1995 for original HRR formalism. *(p.5)*
- Nickel et al. 2016 for holographic embeddings in knowledge graphs. *(p.5)*
- Johnson et al. 2019 for FAISS billion-scale similarity search. *(p.5)*
