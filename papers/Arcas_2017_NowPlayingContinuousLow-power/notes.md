---
title: "Now Playing: Continuous Low-Power Music Recognition"
authors: "Blaise Aguera y Arcas, Beat Gfeller, Ruiqi Guo, Kevin Kilgour, Sanjiv Kumar, James Lyon, Julian Odell, Marvin Ritter, Dominik Roblek, Matthew Sharifi, Mihajlo Velimirovic"
year: 2017
venue: "NeurIPS 2017 Workshop: Machine Learning on the Phone and other Consumer Devices"
doi_url: "https://arxiv.org/abs/1711.10958"
pages: 5
---

# Now Playing: Continuous Low-Power Music Recognition

## One-Sentence Summary
Now Playing combines a continuously running low-power DSP music detector, a neural network audio fingerprinter, compressed on-device fingerprint search, and adaptive sequence scoring so a phone can passively recognize tens of thousands of songs without server queries and with less than 1% average daily battery use. *(p.1-4)*

## Problem Addressed
Conventional music-recognition apps require user-triggered capture and server-side matching. The paper asks how to make passive recognition practical on a mobile device despite battery, memory, compute, privacy, and offline constraints. *(p.1)*

## Key Contributions
- Presents a continuous recognition architecture in which a DSP-resident music detector wakes the application processor only when music is likely present, then supplies an audio buffer to a recognizer. *(p.1-2)*
- Uses a neural network fingerprinter that emits one compact discriminative embedding per second from a few seconds of audio. *(p.2)*
- Compresses the on-device fingerprint database using a learned hybrid tree/quantization strategy, producing roughly 32x smaller storage than floating-point embeddings while keeping fast approximate retrieval. *(p.2-3)*
- Reports a practical selected-model point: 96-dimensional embeddings, about 3 KB per song on average, and 30% less storage than 128-dimensional embeddings with only slightly worse accuracy. *(p.4)*
- Reports detector and system power numbers on Pixel 2 / Pixel 2 XL: DSP detector standby increase under 0.4 mA, wakeup cost about 2.0 J or 0.139 mAh, about 100 wakeups/day, and total average daily use of 23.5 mAh or about 0.9% of a 2700 mAh battery. *(p.4)*

## Study Design (empirical papers)
- **Type:** Engineering evaluation of on-device recognition, detector accuracy, database compression, sequence scoring, and energy use. *(p.3-4)*
- **Population:** Fingerprinter/matcher evaluated on 20,000 eight-second audio segments from 10,000 songs; detector evaluated on 12,000 short 16-40 s music regions within a 450 h audio test set with background noise. *(p.4)*
- **Intervention(s):** 64-, 96-, and 128-dimensional NNFP embeddings; adaptive scoring versus naive L2 distance-sum sequence scoring; DSP music detector thresholding. *(p.3-4)*
- **Comparator(s):** Lower-dimensional embeddings and naive L2 distance sum. *(p.4)*
- **Primary endpoint(s):** Precision/recall for fingerprint matching and detector recall at a chosen false-positive rate. *(p.4)*
- **Secondary endpoint(s):** Database storage per song, battery/current overhead, wakeup energy, and daily mAh/battery fraction. *(p.4)*
- **Follow-up:** Not applicable; offline and device-system measurements. *(p.4)*

## Methodology
The system is split into a low-power gatekeeper and a more expensive recognizer. A small music detector continuously processes audio on a separate DSP. When detector confidence is high enough for consecutive predictions, it wakes the main application processor and passes a buffer. The recognizer computes neural fingerprints from a few seconds of audio, searches a compressed database for approximate nearest fingerprints, then sequence-scores promising candidate songs with an adaptive metric that accounts for local fingerprint density and adjusts final acceptance threshold from nearby similar sequences. *(p.1-3)*

## Key Equations / Statistical Models

$$
\lVert x-\tilde{x}\rVert_2
$$

Where `x` is a fingerprint vector and `\tilde{x}` is its compressed approximation. At indexing time the system minimizes this quantization error. *(p.2)*

$$
\lVert q-x\rVert_2-\lVert q-\tilde{x}\rVert_2
$$

Where `q` is a query fingerprint, `x` is the original database fingerprint, and `\tilde{x}` is the compressed approximation. The approximation error acts as a proxy for distance-approximation error at search time. *(p.2)*

## Parameters

| Name | Symbol | Units | Default | Range | Page | Notes |
|------|--------|-------|---------|-------|------|-------|
| Fingerprint emission rate | - | embeddings/s | 1 | - | p.2 | NNFP emits a single fingerprint embedding per second. |
| Same-audio alignment tolerance | - | ms | few hundred | - | p.2 | Segments are considered same if starts differ by less than a few hundred ms and are from the same song. |
| Approximate database partitions searched | - | percent | 2 | - | p.2 | Exhaustive search over selected quantizer partitions touches about 2% of the database. |
| Fingerprint compression factor | - | x | 32 | - | p.3 | Stored encoding is approximately 32x smaller than original floating-point representation. |
| Detector input size layer 1 | - | vectors x channels | 446 x 32 | - | p.3 | Table 2c, separable conv2d. |
| Detector input size layer 2 | - | vectors x channels | 222 x 32 | - | p.3 | Table 2c, separable conv2d. |
| Detector input size layer 3 | - | vectors x channels | 110 x 32 | - | p.3 | Table 2c, separable conv2d. |
| Detector input size layer 4 | - | vectors x channels | 54 x 32 | - | p.3 | Table 2c, separable conv2d. |
| Detector input size layer 5 | - | vectors x channels | 26 x 32 | - | p.3 | Table 2c, separable conv2d. |
| Detector input size layer 6 | - | vectors x channels | 12 x 32 | - | p.3 | Table 2c, separable conv2d. |
| Detector flatten size | - | units | 5 x 32 | - | p.3 | Table 2c. |
| Detector fully connected hidden size | - | units | 160 | - | p.3 | Table 2c. |
| Detector output size | - | units | 8 | - | p.3 | Table 2c. |
| Detector convolution kernel/stride | - | - | 4x1, 2 | - | p.3 | All six separable conv2d layers use 4x1 kernel and stride 2. |
| Detector parameters | - | parameters | 8000 | - | p.3 | Detector model has 8k parameters. |
| Detector memory | - | KB | <10 | - | p.3 | Model occupies less than 10 KB. |
| Detector top-layer prediction period | - | frames | 2^6 | - | p.3 | Six stride-2 layers output a prediction every 64 frames. |
| Detector top-layer prediction period | - | ms | 640 | - | p.3 | Same period expressed as time. |
| Fingerprint embedding dimensions evaluated | - | dimensions | 64, 96, 128 | 64-128 | p.4 | Precision/recall curves compare these three sizes. |
| Selected embedding dimension | - | dimensions | 96 | - | p.4 | Chosen tradeoff between accuracy and storage. |
| Storage per song | - | KB/song | <3 | - | p.4 | For 96-dimensional model in database. |
| Storage savings versus 128-dimensional model | - | percent | 30 | - | p.4 | 96-dimensional model uses roughly 30% less storage. |
| Matcher evaluation songs | - | songs | 10000 | - | p.4 | Evaluation corpus for NNFP/matcher. |
| Matcher evaluation segments | - | segments | 20000 | - | p.4 | Eight-second segments. |
| Segment duration | - | s | 8 | - | p.4 | Fingerprinter/matcher evaluation clips. |
| Detector evaluation music regions | - | regions | 12000 | - | p.4 | Short music regions within 450 h audio test set. |
| Detector region duration | - | s | 16-40 | 16-40 | p.4 | Short music regions for detector evaluation. |
| Detector test-set duration | - | h | 450 | - | p.4 | Includes noises such as speech, office, street, walking, train, bike, and car noise. |
| Accepted false-positive rate | - | events/min | 1/20 | - | p.4 | Roughly once every 20 minutes on non-silent audio. |
| Detector recall at accepted FP rate | - | percent | 75.5 | - | p.4 | Recall maintained at that false-positive operating point. |
| DSP detector standby current increase | - | mA | <0.4 | - | p.4 | Pixel 2 and Pixel 2 XL. |
| Wakeup energy | - | J | 2.0 | - | p.4 | Per main-processor wakeup to identify a song. |
| Wakeup charge | - | mAh | 0.139 | - | p.4 | Per wakeup equivalent. |
| Average wakeups | - | wakeups/day | 100 | - | p.4 | Average daily wakeup count. |
| Average daily Now Playing charge | - | mAh/day | 23.5 | - | p.4 | Total daily consumption. |
| Pixel 2 battery | - | mAh | 2700 | - | p.4 | Used for battery percentage calculation. |
| Average battery fraction | - | percent/day | 0.9 | - | p.4 | Less than 1% daily battery use. |

## Effect Sizes / Key Quantitative Results

| Outcome | Measure | Value | CI | p | Population/Context | Page |
|---------|---------|-------|----|---|--------------------|------|
| Detector operating point | recall | 75.5% | - | - | At roughly one false positive per 20 minutes on non-silent audio | p.4 |
| DSP detector overhead | standby current increase | <0.4 mA | - | - | Pixel 2 and Pixel 2 XL | p.4 |
| Recognition wakeup cost | energy | 2.0 J | - | - | Per app-processor wakeup | p.4 |
| Recognition wakeup cost | charge | 0.139 mAh | - | - | Per app-processor wakeup | p.4 |
| Daily use | charge | 23.5 mAh/day | - | - | About 100 wakeups/day | p.4 |
| Daily use | battery fraction | 0.9%/day | - | - | Pixel 2 2700 mAh battery | p.4 |
| Storage | song footprint | <3 KB/song | - | - | Selected 96-dimensional embedding database | p.4 |

## Methods & Implementation Details
- Overall system: ambient audio flows into DSP music detector; only when the detector is confident is an audio buffer sent to the application processor, where the music recognizer/fingerprint matcher runs. *(p.1-2)*
- NNFP analyzes a few seconds of audio and emits one fingerprint embedding per second. A stack of convolutional layers is followed by a two-level divide-and-encode block that splits intermediate representation into branches. All layers except the final divide-and-encode layer use ELU and batch normalization. *(p.2)*
- NNFP training uses triplet loss so same-audio segments are pulled together and all other segments are pushed farther apart. Same-audio segments must be from the same song and have start positions differing by less than a few hundred milliseconds. *(p.2)*
- NNFP training data consists of noisy music segments aligned to corresponding segments in their reference songs. *(p.2)*
- Matching is two-stage: approximate nearest-neighbor search retrieves top-K nearest database fingerprints, then fine-grained sequence scoring reranks candidate sequences. *(p.2)*
- Database compression uses a hybrid of trees and quantization with data-dependent trained parameters, following related quantization work. *(p.2)*
- At indexing time, quantization minimizes `||x - x_tilde||_2`; at search time, vector quantizers select partitions near the query and exhaustive search over those partitions touches about 2% of the database. *(p.2)*
- The compressed encoding is about 32x smaller than floating point; later sequence matching can recover most errors from searching compressed subsets. *(p.3)*
- Sequence scoring reuses promising partial matches from approximate search, retrieves full fingerprint sequences, accounts for search errors, and uses a QIN-inspired adaptive similarity metric where fingerprint similarity is determined by local song-database density. *(p.3)*
- Final acceptance threshold is adjusted based on the set of similar sequences found, rather than using a fixed distance threshold alone. *(p.3)*
- DSP music detector has three stages: log-Mel feature extraction from the audio stream, a small neural network that computes probability of music playing, and temporal smoothing/aggregation of predictions. *(p.3)*
- Detector topology uses six separable convolution layers with stride 2, ReLU activations and batch normalization except the last layer, then flattening and fully connected layers. *(p.3)*
- Detector's six stride-2 convolution layers reduce the input by `2^6`, producing a new prediction every 64 frames or 640 ms. *(p.3)*
- Detector is trained on an AudioSet subset plus additional noise-added audio clips labeled music present/not present; training takes a random sub-clip input and simulates quantized activations. *(p.3)*
- The final detector stage averages neural-network predictions over a sliding window of a few seconds; after `c` consecutive predictions above threshold `t`, detection is registered and the buffered audio is sent to the fingerprinter. *(p.3)*
- Detector smoothing filters neural-network errors and ensures the audio buffer contains enough music for recognition. *(p.3)*

## Figures of Interest
- **Figure 1 (p.2):** Continuous recognition architecture: ambient audio, DSP music detector, audio buffer, application processor recognizer. Shows the power-domain separation central to the system.
- **Figure 2a (p.3):** Music recognizer topology: spectrogram input, convolution stack, split, fully connected branches, concatenate, embeddings.
- **Figure 2b (p.3):** Music detector inference window: highlighted layer vectors needed for the next output at `t + 640 ms`.
- **Figure 2c (p.3):** Music detector topology table with layer input sizes and kernel/stride.
- **Figure 3a (p.4):** Precision/recall for 64-, 96-, and 128-dimensional embeddings; 96 and 128 outperform 64, with 128 only slightly better than 96.
- **Figure 3b (p.4):** Adaptive scoring similarity metric outperforms naive L2 distance sum at high recall.

## Results Summary
The authors select 96-dimensional fingerprints because they are clearly better than 64 dimensions, nearly as strong as 128 dimensions, and reduce storage by about 30% relative to 128 dimensions. The chosen system stores each song in under 3 KB on average and can recognize on-device from a database of tens of thousands of songs. Detector evaluation shows 75.5% recall while accepting roughly one false positive every 20 minutes on non-silent audio. The measured Pixel 2 / Pixel 2 XL system uses less than 0.4 mA extra standby current for the DSP detector and totals about 23.5 mAh/day or 0.9% of a 2700 mAh battery with about 100 recognizer wakeups/day. *(p.4)*

## Limitations
- The paper does not specify full NNFP convolution layer dimensions, spectrogram parameters, embedding loss margin, optimizer, training-set size, or exact top-K used in approximate search. *(p.2-3)*
- Detector thresholds `c` and `t` are described but not numerically reported. *(p.3)*
- Music detector recall is only 75.5% at the chosen false-positive operating point, implying passive recognition may miss a substantial fraction of music regions. *(p.4)*
- The on-device database is described as tens of thousands of songs, so the method is not presented as a full streaming-service-scale catalog on a single device. *(p.1, p.4)*
- Precision/recall plots are provided visually without exact tabulated curve points. *(p.4)*

## Arguments Against Prior Work
- Server-dependent recognition apps require network connectivity and user-triggered operation, while the target experience should be passive, private, and offline. *(p.1)*
- Prior mobile apps such as Shazam, SoundHound, and Google Sound Search are described as manually triggered and server-connected. *(p.1-2)*
- Existing fingerprint families include spectrogram thresholding, computer-vision/LSH approaches, constant-Q binary hashprints, time-chroma scale-invariant fingerprints, and embedded IIR-filterbank fingerprints; Now Playing positions neural embeddings plus on-device compression as a different tradeoff. *(p.2)*
- Naive L2 distance-sum sequence scoring underperforms adaptive scoring in the reported precision/recall comparison. *(p.4)*

## Design Rationale
- Separate the DSP music detector from the application-processor recognizer to keep continuous listening cheap while allowing the heavier fingerprinter and matcher to run only when music is likely. *(p.1-3)*
- Use neural fingerprints to produce compact but discriminative embeddings from short audio segments, enabling one embedding per second and sequence-based matching. *(p.2)*
- Compress the database aggressively because memory and storage are fixed mobile constraints; use trained tree/quantization parameters to retain approximate retrieval quality. *(p.2-3)*
- Use sequence scoring after approximate nearest-neighbor search because full sequences can recover many compressed-search errors. *(p.3)*
- Use adaptive scoring and local-density-aware thresholds because fixed L2 summation does not separate similar song sequences as well. *(p.3-4)*
- Choose 96-dimensional embeddings because 128 dimensions only slightly improves matching while costing roughly 30% more storage. *(p.4)*

## Testable Properties
- NNFP should emit one embedding per second from a few seconds of audio. *(p.2)*
- Same-song positive training pairs should be aligned within a few hundred milliseconds. *(p.2)*
- The search engine should touch about 2% of the database partitions at query time after vector-quantizer selection. *(p.2)*
- The compressed encoding should be about 32x smaller than the floating-point embedding representation. *(p.3)*
- The DSP detector should have roughly 8k parameters and occupy less than 10 KB. *(p.3)*
- Six stride-2 detector convolution layers should yield a prediction cadence of 64 frames, or 640 ms. *(p.3)*
- At the chosen detector operating point, recall should be about 75.5% with roughly one false positive per 20 minutes on non-silent audio. *(p.4)*
- On Pixel 2-class devices, continuous detector current should stay under 0.4 mA extra standby draw and total daily use should stay below 1% of a 2700 mAh battery under about 100 wakeups/day. *(p.4)*

## Relevance to Project
This is one of the strongest implementation references for a learned, mobile-constrained audio-fingerprinting pipeline. It does not give enough detail to reproduce the production system exactly, but it provides concrete architectural boundaries, detector topology numbers, embedding/storage tradeoffs, and evaluation targets that can shape an `audioprint` neural or hybrid matcher.

## Open Questions
- [ ] What spectrogram/log-Mel parameters, NNFP layer sizes, triplet margin, optimizer, and training corpus size were used? *(p.2)*
- [ ] What are the numeric detector threshold `t`, consecutive count `c`, and smoothing window duration? *(p.3)*
- [ ] What exact quantization/tree method and code sizes yield the 32x compression and under-3-KB/song storage? *(p.2-4)*
- [ ] How does recognition accuracy change as the on-device database grows beyond tens of thousands of songs? *(p.1, p.4)*
- [ ] How much of the 75.5% detector recall loss is due to noisy environments versus quiet or short music regions? *(p.4)*

## Related Work Worth Reading
- Baluja and Covell (2007), "Audio fingerprinting: Combining computer vision & data stream processing" - vision/LSH fingerprinting predecessor. *(p.5)*
- Haitsma, Kalker, and Oostveen (2001), "Robust audio hashing for content identification" - robust audio hashing baseline. *(p.5)*
- Malekesmaeili and Ward (2014), "A local fingerprinting approach for audio copy detection" - time-chroma scale-invariant fingerprinting. *(p.5)*
- Plapous et al. (2017), "A low-complexity audio fingerprinting technique for embedded applications" - embedded fingerprinting with IIR filter banks. *(p.5)*
- Wu et al. (2017), "Multiscale quantization for fast similarity search" - likely closest database-compression/search method. *(p.5)*

## Collection Cross-References

### Already in Collection
- [Waveprint: Efficient wavelet-based audio fingerprinting](../Baluja_2008_WaveprintEfficientWavelet-basedAudio/notes.md) - conceptually overlaps with Baluja and Covell's vision/LSH fingerprinting lineage cited in related work. *(p.2, p.5)*
- [A Highly Robust Audio Fingerprinting System](../Haitsma_2002_RobustAudioFingerprinting/notes.md) - predecessor robust binary/audio hashing approach cited through Haitsma/Kalker/Oostveen. *(p.5)*
- [An Industrial-Strength Audio Search Algorithm](../Wang_2003_IndustrialStrengthAudioSearch/notes.md) - Shazam baseline cited through the Shazam service and ISMIR industrial-strength algorithm references. *(p.5)*
- [Known-Artist Live Song Identification Using Audio Hashprints](../Tsai_2017_Known-ArtistLiveSongIdentification/notes.md) - cited as the constant-Q binary hashprint predecessor in the lineage of compact audio fingerprints. *(p.5)*

### New Leads (Not Yet in Collection)
- Wu, Guo, Suresh, Simcha, Yu, and Kumar (2017), "Multiscale quantization for fast similarity search" - likely implementation-critical for the compressed on-device database. *(p.2, p.5)*
- Qin, Wengert, and Van Gool (2013), "Query adaptive similarity for large scale object retrieval" - source for adaptive sequence similarity scoring. *(p.3, p.5)*
- Schroff, Kalenichenko, and Philbin (2015), "FaceNet" - triplet-loss embedding reference. *(p.2, p.5)*
- Plapous, Berrani, Besset, and Rault (2017), "A low-complexity audio fingerprinting technique for embedded applications" - embedded fingerprinting baseline. *(p.2, p.5)*

### Supersedes or Recontextualizes
- Now Playing recontextualizes classical audio-fingerprint systems by making server-scale recognition a constrained on-device subset problem with learned embeddings, compressed storage, and a low-power trigger path. *(p.1-4)*

### Cited By (in Collection)
- [Neural Audio Fingerprint for High-Specific Audio Retrieval Based on Contrastive Learning](../Chang_2020_NeuralAudioFingerprintHigh-specific/notes.md) - cites Now Playing as the main neural audio-fingerprinting predecessor and baseline.
- [Enhancing Neural Audio Fingerprint Robustness to Audio Degradation for Music Identification](../Araz_2025_EnhancingNeuralAudioFingerprint/notes.md) - cites Now Playing as a neural music-recognition predecessor.
- [Audio Fingerprinting with Holographic Reduced Representations](../Fujita_2024_AudioFingerprintingHolographicReduced/notes.md) - cites Now Playing in the learned-fingerprint and vector-compression lineage.
- [PeakNetFP: Peak-based Neural Audio Fingerprinting Robust to Extreme Time Stretching](../Cortès-Sebastià_2025_PeakNetFPPeak-basedNeuralAudio/notes.md) - cites Now Playing as a low-power neural music-recognition predecessor.

### Conceptual Links (not citation-based)
- [Neural Audio Fingerprint for High-Specific Audio Retrieval Based on Contrastive Learning](../Chang_2020_NeuralAudioFingerprintHigh-specific/notes.md) - extends the learned-fingerprint direction with contrastive retrieval and modern ANN indexing, while Now Playing emphasizes mobile power/storage constraints and passive triggering.
- [Audio Fingerprinting with Holographic Reduced Representations](../Fujita_2024_AudioFingerprintingHolographicReduced/notes.md) - both target neural fingerprint storage efficiency; Now Playing compresses per-song database fingerprints with quantization, while HRR aggregates sequences into composite vectors.
- [PeakNetFP: Peak-based Neural Audio Fingerprinting Robust to Extreme Time Stretching](../Cortès-Sebastià_2025_PeakNetFPPeak-basedNeuralAudio/notes.md) - contrasts dense neural spectrogram embeddings with sparse peak-cloud neural fingerprints for robustness and smaller models.
- [Known-Artist Live Song Identification Using Audio Hashprints](../Tsai_2017_Known-ArtistLiveSongIdentification/notes.md) - Strong connection: both use compact fingerprints and sequence matching for short-query music recognition, but Now Playing targets passive low-power on-device exact recognition while Tsai et al. target known-artist live-performance robustness with CQT delta hashprints.
