---
title: "Enhancing Neural Audio Fingerprint Robustness to Audio Degradation for Music Identification"
authors: "R. Oguz Araz, Guillem Cortes-Sebastia, Emilio Molina, Joan Serra, Xavier Serra, Yuki Mitsufuji, Dmitry Bogdanov"
year: 2025
venue: "ISMIR 2025"
doi_url: "https://arxiv.org/abs/2506.22661"
pages: 8
arxiv_id: "2506.22661"
---

# Enhancing Neural Audio Fingerprint Robustness to Audio Degradation for Music Identification

## Extraction Provenance
Read from local page images `pngs/page-000.png` through `pngs/page-007.png` on 2026-06-10. No PDF text extraction was used as the basis for these notes.

## One-Sentence Summary
This paper turns Neural Audio Fingerprinting (NAFP) into Neural Music Fingerprinting (NMFP) by fixing unrealistic degradation supervision, correcting evaluation flaws, and replacing NT-Xent with a tuned self-supervised triplet loss to improve music-identification robustness on both synthetic and real microphone-recorded degradations. *(p.1, p.5-p.6)*

## Problem Addressed
Neural AFP systems are typically trained with metric learning, but current training often simulates real-life audio degradation unrealistically and continues to rely on NT-Xent without systematically comparing newer or classical metric-learning losses. *(p.1)* The authors focus on music identification, where real queries may be degraded by room acoustics, microphone responses, background noise, and propagation effects, and where scalable databases require compact fingerprints and careful evaluation at both track and segment level. *(p.1)*

## Key Contributions
- Proposes best practices for self-supervised neural AFP training that better reflect music signal properties, realistic room acoustics, and microphone recordings. *(p.1, p.4)*
- Systematically compares triplet, NT-Xent, DCL, A&U, and KCL losses in the AFP setting and finds a self-supervised triplet adaptation performs best. *(p.4-p.5)*
- Shows that multiple positives per anchor help triplet loss but hurt NT-Xent, creating a concrete batch-construction rule rather than a generic contrastive-learning assumption. *(p.5)*
- Corrects flaws in NAFP evaluation: skewed query track representation and fingerprint sequences crossing track boundaries. *(p.3)*
- Builds a larger synthetic benchmark by expanding the NAFP public test set to 10,000 query tracks and a 95,163-track database, and also evaluates on 3,692 real-world microphone query-reference pairs. *(p.3-p.4)*
- Reports state-of-the-art performance versus public-weight NAFP-LAMB and GraFP baselines at both track and segment level. *(p.6)*

## Study Design
- **Type:** Algorithmic benchmark and ablation study for neural audio/music fingerprinting. *(p.1-p.6)*
- **Population:** Synthetic data from FMA-derived NAFP-style train/test tracks plus real-world microphone recordings in bars, nightclubs, and concert halls. *(p.3-p.4)*
- **Intervention(s):** NMFP training with improved degradation datasets, false-negative elimination, full-duration/past-context IR handling, 160 Hz low-frequency cutoff, and tuned self-supervised triplet loss. *(p.4-p.6)*
- **Comparator(s):** NAFP-Adam, official NAFP-LAMB, GraFP with 500 ms and 100 ms hop durations, and intermediate ablations. *(p.2, p.5-p.6)*
- **Primary endpoint(s):** Track-level Top-1 hit rate on synthetic and real-world data at 1, 2, 5, and 10 s query lengths. *(p.4-p.6)*
- **Secondary endpoint(s):** Segment-level exact and near Top-1 hit rate on synthetic data, loss-function comparison, hyperparameter sensitivity, and number of anchors/positives-per-anchor effects. *(p.5-p.6)*
- **Follow-up:** Not applicable; no human-subject longitudinal follow-up.

## Methodology
The paper builds on NAFP, a real-valued neural AFP system using 8 kHz audio, 1.0 s segments, and 0.5 s hop duration. It modifies the training supervision and evaluation rather than proposing a new encoder architecture from scratch. *(p.2-p.3)*

The degradation chain follows NAFP's three categories: additive background noise, room reverberation, and microphone response. The authors replace NAFP's limited subway/pub background recordings with TUT Acoustic Scenes 2016, use all 143 mono/stereo OpenAIR recordings from 28 environments plus both channels of AIR binaural recordings for 60 room IR measurements from 6 rooms, and use Franco et al.'s microphone IR dataset covering 25 microphones, 38 microphone-polar-pattern combinations, 0.5 m/1.25 m/5 m distances, and multiple angles in 60-degree increments. *(p.2-p.3)*

Training uses the same music as NAFP: 10k 30-second chunks from `fma_medium`. The baseline NAFP audio context is 1 second with 500 ms hop. Positive/anchor pairs receive a random offset initially +/-200 ms, then the authors increase it to +/-250 ms, matching 50% of hop duration. Features follow NAFP's magnitude Mel-spectrogram extraction parameters but use a slightly different power conversion and scale features to `[-1, 1]` over an 80 dB global dynamic range. *(p.3)*

Retrieval is two-stage Faiss search. For each query fingerprint, the system retrieves the top 20 approximately most similar segments; for each unique candidate segment, it constructs a candidate sequence using query position, then scores query/candidate sequences by average similarity. Faiss index type and hyperparameters are unchanged from NAFP. *(p.3)*

The evaluation fixes two NAFP issues. First, original NAFP represented some query tracks up to 11 times and omitted others, skewing results; this paper uses 30-second chunks and six equally spaced indices per chunk, giving 1, 3, 9, and 19 fingerprint sequences corresponding to 1, 2, 5, and 10 s queries. Second, NAFP's fingerprint storage concatenated chunks and ignored track boundaries, causing 12.7% of query sequences to contain fingerprints from two tracks; this implementation keeps each query sequence within one track. *(p.3)*

## Key Equations / Statistical Models

$$
N_B = N_A(1 + N_{PPA})
$$

Where `N_B` is total samples in a batch, `N_A` is the number of anchors, and `N_PPA` is the number of positives per anchor. *(p.2)*

No new retrieval equation is printed beyond the described two-stage Faiss/top-20 candidate sequence scoring. The main quantitative model choices are expressed through batch composition, degradation parameters, and Top-1 hit-rate tables. *(p.3-p.6)*

## Parameters

| Name | Symbol | Units | Default | Range | Page | Notes |
|------|--------|-------|---------|-------|------|-------|
| NMFP sampling rate | `F_S` | Hz | 8000 | - | p.2 | Same as NAFP; lower than 16 kHz systems. |
| NMFP segment duration | `T_L` | seconds | 1.00 | - | p.2 | Table 1. |
| NMFP hop duration | `T_H` | seconds | 0.500 | - | p.2 | Fingerprint generation rate. |
| NAFP segment duration | `T_L` | seconds | 1.00 | - | p.2 | Baseline. |
| NAFP hop duration | `T_H` | seconds | 0.500 | - | p.2 | Baseline. |
| CULAF sampling rate | `F_S` | Hz | 16000 | - | p.2 | Public code unavailable. |
| ABFP sampling rate | `F_S` | Hz | 16000 | - | p.2 | Public code unavailable. |
| GraFP sampling rate | `F_S` | Hz | 16000 | - | p.2 | Public weights/code available. |
| GraFP hop duration | `T_H` | seconds | 0.100 | - | p.2 | Raises extraction/storage/retrieval cost. |
| Train music chunks | - | chunks | 10000 | - | p.3 | 30-second chunks from `fma_medium`. |
| Original positive offset | - | ms | +/-200 | - | p.3 | NAFP-style training offset. |
| Revised positive offset | - | ms | +/-250 | - | p.3 | 50% of hop duration. |
| Feature dynamic range | - | dB | 80 | - | p.3 | Global scaling to `[-1, 1]`. |
| Training epochs | - | epochs | 100 | - | p.3 | Same architecture, optimizer, LR scheduler, SpecAugment, and NT-Xent tau as NAFP-Adam for baseline. |
| Batch anchors example | `N_A` | anchors | 768 | 64-768 tested | p.3-p.5 | Used for baseline and several loss comparisons. |
| Positives per anchor | `N_PPA` | positives | 1 | 1-3 tested | p.2, p.5 | Effects differ by loss. |
| Baseline runtime | - | hours | 15 | - | p.3 | `N_A=768`, `N_PPA=1` on one RTX 4090 plus 20 CPU cores. |
| Candidate segments per query fingerprint | - | candidates | 20 | - | p.3 | Retrieved from Faiss. |
| NAFP public test database | - | full tracks | 93358 | - | p.3 | From `fma_full`, after duplicate removal. |
| Added test tracks | - | tracks | 1205 | - | p.3 | Unique tracks missing from NAFP set. |
| Final synthetic test database | - | tracks | 95163 | - | p.3 | Distinct from training tracks. |
| Additional random query tracks | - | tracks | 9500 | - | p.3 | Added to original 500 to make 10000 query tracks. |
| Synthetic query SNR | - | dB | uniformly sampled | 0-10 | p.3 | Background noise degradation. |
| Real-world query-reference pairs | - | pairs | 3692 | - | p.4 | Human-verified matches from venue microphone recordings. |
| Full IR truncation baseline | `T_IR` | ms | 75 | - | p.4 | NAFP truncates IRs to 75 ms. |
| Revised IR duration | `T_IR` | seconds | 1 | - | p.4 | Truncate to model context length. |
| Past acoustic context | - | seconds | 1 | - | p.4 | Convolve starting from past context and discard past after convolution. |
| Original lower frequency cutoff | `F_LC` | Hz | 300 | - | p.4 | NAFP feature extraction. |
| Revised lower frequency cutoff | `F_LC` | Hz | 160 | - | p.4 | Selected after testing multiple values. |
| Triplet margin | `alpha` | - | 0.5 | 0.3, 0.5, 0.7 tested | p.4-p.5 | Squared Euclidean distance with hard positive and semi-hard negative mining. |
| NT-Xent temperature | `tau` | - | 0.05 | 0.01, 0.02, 0.05, 0.07 tested | p.5 | Smaller tau improves real-world data but triplet still wins. |

## Effect Sizes / Key Quantitative Results

| Outcome | Measure | Value | CI | p | Population/Context | Page |
|---------|---------|-------|----|---|--------------------|------|
| Best-practice stack gain | Track Top-1 improvement | +8.3%, +20.9% | - | - | Synthetic and real-world datasets, respectively | p.4 |
| Correcting degradation datasets | 1 s synthetic / real | 74.4 / 39.4 | - | - | Table 2 row 2 vs baseline 72.2 / 33.6 | p.5 |
| False-negative elimination | 1 s synthetic / real | 76.7 / 45.5 | - | - | Table 2 row 3 | p.5 |
| Full 1 s IRs | 1 s synthetic / real | 77.9 / 49.3 | - | - | Table 2 row 4 | p.5 |
| Past reverberation context | 1 s synthetic / real | 80.1 / 50.6 | - | - | Table 2 row 5 | p.5 |
| 160 Hz lower cutoff | 1 s synthetic / real | 80.5 / 54.5 | - | - | Table 2 row 6 | p.5 |
| Triplet vs NT-Xent, synthetic 1 s | Top-1 | 86.4 vs 84.1 | - | - | `N_A=768`, `N_PPA=1` | p.5 |
| Triplet vs NT-Xent, real 1 s | Top-1 | 63.4 vs 58.7 | - | - | `N_A=768`, `N_PPA=1` | p.5 |
| KCL failure | Top-1 | 38.8 / 60.6 synthetic; 18.2 / 41.1 real | - | - | 1 s / 2 s loss comparison | p.5 |
| Best triplet hyperparameter | Top-1 | 86.6 / 91.7 synthetic; 63.9 / 75.0 real | - | - | `N_A=512`, `N_PPA=2`, `alpha=0.5` | p.5-p.6 |
| NMFP vs NAFP-Adam | Track Top-1 gain | +14.4%, +30.3% | - | - | Synthetic and real-world data | p.6 |
| NMFP vs NAFP-LAMB | Track Top-1 gain | +12.8%, +21.9% | - | - | Synthetic and real-world data | p.6 |
| NMFP vs GraFP-500 ms | Track Top-1 gain | +69.6%, +43.9% | - | - | Synthetic and real-world data | p.6 |
| NMFP vs GraFP-100 ms | Track Top-1 gain | +66.9%, +17.3% | - | - | Synthetic and real-world data | p.6 |
| NMFP segment exact vs NAFP-Adam | Top-1 gain | +13.3% | - | - | Synthetic segment-level, Table 7 | p.6 |
| NMFP segment near vs NAFP-Adam | Top-1 gain | +14.4% | - | - | Synthetic segment-level, Table 7 | p.6 |
| NMFP segment exact vs NAFP-LAMB | Top-1 gain | +8.7% | - | - | Synthetic segment-level, Table 7 | p.6 |
| NMFP segment near vs NAFP-LAMB | Top-1 gain | +12.9% | - | - | Synthetic segment-level, Table 7 | p.6 |

## Methods & Implementation Details
- Use realistic degradation datasets. TUT Acoustic Scenes 2016 broadens background noise beyond NAFP's subway/pub examples; OpenAIR/AIR provide room IR variety; Franco et al. provide microphone IRs. *(p.2-p.3)*
- Partition degradation recordings so measurements of the same room or microphone are not split between train and test, avoiding leakage not respected by public NAFP IR partitions. *(p.3)*
- Eliminate false negatives by ensuring each batch contains one anchor sample per track; otherwise NT-Xent may treat same-track clips with similar musical properties as negatives. *(p.4)*
- Use full-duration IRs up to model context length rather than truncating to 75 ms, because large rooms have late reflections beyond 75 ms. *(p.4)*
- Include past reverberation by convolving from a one-second past context and discarding the past after convolution, so the current segment contains reverberation from earlier events. *(p.4)*
- Lower the feature extraction cutoff from 300 Hz to 160 Hz because bass frequencies can survive crowd noise and many microphones capture them, especially in concert halls and large venues. *(p.4)*
- Compare loss functions under consistent settings: triplet, NT-Xent, DCL, KCL, and A&U; triplet uses hard positive and semi-hard negative mining with squared Euclidean margin `alpha=0.5`. *(p.4-p.5)*
- For NT-Xent, increasing anchors from 64 to 512 improves synthetic data, but increasing to 768 saturates synthetic performance while improving real-world data. *(p.5)*
- For NT-Xent, increasing positives per anchor from 1 to 2 or 3 hurts performance, even when total batch size is held at 1536. *(p.5)*
- For triplet loss, increasing positives per anchor to 2 gives the best results; `N_PPA=3` and `N_PPA=1` are comparable even though `N_PPA=3` halves musical variety in the batch. *(p.5-p.6)*
- Final NMFP chooses triplet loss with `N_A=512`, `N_PPA=2`, and `alpha=0.5`. *(p.6)*

## Figures of Interest
- **Table 1 (p.2):** Real-valued neural AFP model comparison by sampling rate, segment duration, hop duration, and public availability. NMFP keeps NAFP's 8 kHz, 1 s segment, 0.5 s hop setting.
- **Table 2 (p.5):** Incremental best-practice ablation; every row adds one training/evaluation correction and improves real-world results substantially.
- **Table 3 (p.5):** Loss-function comparison showing triplet loss beating NT-Xent, DCL, A&U, and KCL.
- **Table 4 (p.5):** Anchor/positive-per-anchor ablation showing NT-Xent and triplet respond differently to multiple positives.
- **Table 5 (p.5):** Hyperparameter tuning for NT-Xent temperature and triplet margin.
- **Table 6 (p.6):** Final track-level comparison against NAFP and GraFP.
- **Table 7 (p.6):** Segment-level synthetic comparison with exact and near matches.

## Results Summary
Best-practice training changes alone move the NAFP-Adam-style baseline from 72.2/82.8/89.7/92.3 synthetic Top-1 at 1/2/5/10 s to 80.5/88.0/92.6/94.2, and from 33.6/49.9/65.4/71.7 real-world Top-1 to 54.5/70.7/81.0/84.3. *(p.5)* Triplet loss then becomes the strongest loss, and the final NMFP model reaches 86.6/91.7/94.5/95.6 synthetic track-level Top-1 and 63.9/75.0/82.0/84.6 real-world track-level Top-1. *(p.6)* On synthetic segment-level identification, NMFP reaches exact Top-1 of 63.8/74.8/82.0/85.0 and near Top-1 of 75.6/83.5/89.2/92.0 for 1/2/5/10 s queries. *(p.6)*

## Limitations
- GraFP comparison is complicated by different sampling rates and hop durations: NMFP/NAFP use 8 kHz and 500 ms hop, while GraFP uses 16 kHz and 100 ms hop, requiring upsampling for comparison. *(p.6)*
- GraFP is excluded from segment-level comparison because its authors do not report segment-level identification and because its peak picking interacts with silent segments. *(p.6)*
- The real-world dataset is useful for robustness but too small to test scalability. *(p.4)*
- The paper does not present a new architecture; its improvements are training/evaluation/degradation choices and loss selection around NAFP. *(p.3-p.6)*
- Some results may be sensitive to GPU memory constraints because positives per anchor reduce the number of anchors that fit in a batch. *(p.5)*

## Arguments Against Prior Work
- NAFP's degradation datasets lack sufficient diversity, especially background noise, and its public IR partitions can leak measurements of the same room or microphone across train/test splits. *(p.2-p.3)*
- NAFP's evaluation skewed results by repeating some query tracks up to 11 times while omitting others. *(p.3)*
- NAFP's fingerprint storage ignored track boundaries, so 12.7% of query sequences contained fingerprints from two tracks. *(p.3)*
- NT-Xent can create faulty learning signals when different segments from the same track appear in a batch but are treated as negatives. *(p.4)*
- NAFP's 75 ms IR truncation omits late reflections that matter for large rooms. *(p.4)*
- Prior audio degradation procedures often convolve an isolated segment as if sound starts abruptly, missing reverberation from past events. *(p.4)*
- The common assumption that NT-Xent is the best AFP loss is challenged; triplet loss outperforms modern alternatives in this setting. *(p.5-p.6)*

## Design Rationale
- Music identification should exploit low-frequency content because bass frequencies can remain audible through crowd noise and large-venue propagation, and common microphones can capture them. *(p.4)*
- Degradation supervision should imitate real recordings, so room and microphone IRs should be diverse, full enough to include late reflections, and partitioned to avoid measurement leakage. *(p.2-p.4)*
- Track-level and segment-level metrics should both be reported because music identification needs exact matching as well as track recognition. *(p.3, p.6)*
- Batch construction must balance musical diversity against multiple degraded positives. Triplet benefits from multiple positives, while NT-Xent is harmed by them. *(p.5-p.6)*

## Testable Properties
- Batch size should satisfy `N_B = N_A(1 + N_PPA)` for the anchor/positive construction used in the experiments. *(p.2)*
- A clean implementation should prevent multiple anchor samples from the same track in an NT-Xent batch to avoid false negatives. *(p.4)*
- Synthetic query evaluation should use 30-second chunks, six equally spaced indices, and query sequence lengths 1, 3, 9, and 19 fingerprints for 1, 2, 5, and 10 s queries. *(p.3)*
- Query sequences must not cross track boundaries. *(p.3)*
- Final NMFP should use triplet loss with `N_A=512`, `N_PPA=2`, and `alpha=0.5`. *(p.6)*
- The best-practice stack should reach approximately 80.5/88.0/92.6/94.2 synthetic Top-1 and 54.5/70.7/81.0/84.3 real-world Top-1 before the final triplet-loss model. *(p.5)*
- The final NMFP model should reach approximately 86.6/91.7/94.5/95.6 synthetic track Top-1 and 63.9/75.0/82.0/84.6 real-world track Top-1. *(p.6)*

## Relevance to Project
This paper is highly relevant to `audioprint` evaluation and training infrastructure. It gives concrete rules for degradation simulation, batch construction, leakage prevention, track-boundary-safe query generation, loss selection, and segment/track metrics. Even if the project starts with classical fingerprints, these benchmark rules are directly useful for testing robustness under realistic noise, reverberation, and microphone paths.

## Open Questions
- [ ] How much of NMFP's gain comes from better degradation supervision versus the triplet loss when evaluated on non-FMA music catalogs?
- [ ] Can the same best-practice stack improve sparse-peak neural models like PeakNetFP?
- [ ] What is the storage/search latency tradeoff versus classical landmark hashes when the hop is 500 ms?
- [ ] How robust is the 160 Hz low-frequency cutoff across phone microphones, club PA systems, and broadcast mixes?
- [ ] Can a smaller real-world dataset still catch regressions in room/microphone robustness?

## Related Work Worth Reading
- NAFP/Chang et al. 2021 as the base neural AFP method and retrieval implementation.
- GraFP/Bhattacharjee et al. 2025 for a public neural graph-CNN AFP baseline.
- SpecAugment/Park et al. 2019 for training augmentation.
- Faiss/Johnson et al. 2019 for the retrieval backend.
- QuadFP/Sonnleitner and Widmer 2016 and AudioPrint/Ramona and Peeters 2013 for classical robustness baselines.

## Collection Cross-References

### Already in Collection
- [Neural Audio Fingerprint for High-Specific Audio Retrieval Based on Contrastive Learning](../Chang_2020_NeuralAudioFingerprintHigh-specific/notes.md) - cited as NAFP, the base neural audio fingerprinting model, data setup, and retrieval procedure that NMFP corrects and extends.
- [A Highly Robust Audio Fingerprinting System](../Haitsma_2002_RobustAudioFingerprinting/notes.md) - cited as an early robust audio fingerprinting baseline.
- [A Review of Audio Fingerprinting](../Cano_2005_ReviewAudioFingerprinting/notes.md) - cited for broad audio fingerprinting background and system framing.
- [An Industrial-Strength Audio Search Algorithm](../Wang_2003_IndustrialStrengthAudioSearch/notes.md) - cited as Shazam-style industrial music recognition background.
- [Distortion Discriminant Analysis for Audio Fingerprinting](../Burges_2003_DistortionDiscriminantAnalysis/notes.md) - cited as a learned distortion-robust fingerprinting predecessor.
- [Robust Quad-Based Audio Fingerprinting](../Sonnleitner_2016_RobustQuad-BasedAudioFingerprinting/notes.md) - cited as a strong classical robust fingerprint baseline.
- [AudioPrint: An Efficient Audio Fingerprint System Based on a Novel Cost-Less Synchronization Scheme](../Ramona_2013_AudioPrintEfficientAudioFingerprint/notes.md) - cited as a classical synchronization-focused audio fingerprint baseline.

### New Leads (Not Yet in Collection)
- Bhattacharjee, Singh, and Benetos (2025) - "GraFP: A GNN-based approach for audio identification" - public neural AFP comparator used in final track-level results.
- Yu et al. (2020) - "Contrastive unsupervised learning for audio fingerprinting" - CULAF neural AFP predecessor.
- Gfeller et al. (2017) - "Now Playing: Continuous low-power music recognition" - low-power neural music recognition predecessor.
- Mesaros et al. (2016), Murphy and Shelley (2010), Jeub/Schafer/Vary (2009), Franco et al. (2022), and Traer/McDermott (2016) - degradation, room-IR, microphone-IR, and acoustic rationale sources used to build realistic training degradations.
- Chen et al. (2020), Schroff et al. (2015), Khosla et al. (2020), Wang/Isola (2020), Yeh et al. (2022), and Koromilas et al. (2024) - metric-learning and contrastive-loss references behind the loss comparison.

### Supersedes or Recontextualizes
- [Neural Audio Fingerprint for High-Specific Audio Retrieval Based on Contrastive Learning](../Chang_2020_NeuralAudioFingerprintHigh-specific/notes.md) - recontextualizes NAFP by showing that its degradation pipeline, evaluation construction, and default NT-Xent loss are suboptimal for real music identification; NMFP keeps the basic neural fingerprinting path but changes the training/evaluation recipe.

### Cited By (in Collection)
- (none found)

### Conceptual Links (not citation-based)
- [PeakNetFP: Peak-based Neural Audio Fingerprinting Robust to Extreme Time Stretching](../Cortès-Sebastià_2025_PeakNetFPPeak-basedNeuralAudio/notes.md) - Strong connection: NMFP supplies realistic degradation and loss-training practices that could be applied to PeakNetFP's sparse-peak neural fingerprint architecture.
- [CDPAM: Contrastive Learning for Perceptual Audio Similarity](../Manocha_2021_CDPAMContrastiveLearningPerceptual/notes.md) - Moderate connection: both papers compare contrastive and triplet-style audio representation objectives, but CDPAM targets perceptual similarity while NMFP targets exact music identification.
- [Content-based Identification of Audio Material Using MPEG-7 Low Level Description](../Allamanche_2001_Content-BasedIdentificationAudio/notes.md) - Moderate connection: both treat loudspeaker/microphone or room transmission as first-class robustness conditions, though Allamanche uses classical MPEG-7 descriptors and NMFP uses neural metric learning.
