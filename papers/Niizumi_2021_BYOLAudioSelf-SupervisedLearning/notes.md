---
title: "BYOL for Audio: Self-Supervised Learning for General-Purpose Audio Representation"
authors: "Daisuke Niizumi, Daiki Takeuchi, Yasunori Ohishi, Noboru Harada, Kunio Kashino"
year: 2021
venue: "IJCNN 2021"
doi_url: "https://doi.org/10.1109/IJCNN52387.2021.9534474"
pages: 8
---

# BYOL for Audio: Self-Supervised Learning for General-Purpose Audio Representation

## One-Sentence Summary
BYOL-A adapts Bootstrap Your Own Latent to audio by creating two augmented views from a single log-mel segment with pre-normalization, mixup, random resize crop, and post-normalization, then learns general-purpose embeddings without negative samples or assumptions about temporal proximity *(p.1-p.7)*.

## Problem Addressed
Many self-supervised audio methods compare multiple time segments, assuming nearby segments should agree and remote segments should disagree. The authors argue this assumption fails for repetitive music, repeated motifs, and short acoustic events where adjacent segments can differ while remote segments can share content. They instead learn from one segment and create contrast through audio-specific augmentations *(p.1-p.2)*.

## Key Contributions
- Proposes learning general-purpose audio representations from a single audio segment without expecting relationships between different time segments *(p.1-p.2)*.
- Introduces BYOL for Audio (BYOL-A, pronounced "viola"), replacing BYOL's image augmentation module with an audio module using pre-normalization, mixup, random resize crop, and post-normalization *(p.1-p.4)*.
- Uses mixup to emphasize foreground acoustic-event invariance and random resize crop to approximate pitch shifting and time stretching for content-detail learning *(p.2-p.4)*.
- Achieves state-of-the-art linear-evaluation results across six downstream tasks; BYOL-A 2048-d averages 77.8%, above COLA' 2048-d at 68.7% *(p.5)*.
- Provides ablations showing Mixup+RRC is strongest, pre-normalization is more important than post-normalization, and the augmentation module also improves a COLA-style two-segment baseline *(p.5-p.7)*.

## Study Design
- **Type:** Self-supervised representation learning, linear downstream evaluation, augmentation ablations, normalization ablations, architecture appendix, and pretraining-dataset comparison *(p.3-p.8)*.
- **Pretraining population/data:** AudioSet balanced_train_segments plus unbalanced_train_segments, 1,963,807 samples total, no labels used; ablations use 1/10 AudioSet with 210,315 samples; one appendix experiment uses FSD50K development subset with 40,966 samples *(p.4-p.8)*.
- **Intervention(s):** BYOL-A pretraining from single audio segments with two augmented views and BYOL online/target networks *(p.1-p.4)*.
- **Comparator(s):** TRILL, COLA, OpenL3, COALA, reproduced COLA' at 512/1024/2048 dimensions, augmentation-block variants, normalization-block variants, and FSD50K pretraining *(p.4-p.8)*.
- **Primary endpoint(s):** Linear evaluation accuracy on NSynth, UrbanSound8K, VoxCeleb1, VoxForge, Speech Commands V2/12, Speech Commands V2, and average across tasks *(p.4-p.6)*.
- **Secondary endpoint(s):** Average degradation when removing mixup, RRC, pre-normalization, or post-normalization; model parameter counts by embedding dimension; FSD50K pretraining average *(p.5-p.8)*.

## Methodology
BYOL-A preprocesses each audio clip into a log-scaled mel spectrogram. A single segment is normalized, duplicated into two views, augmented with mixup and random resize crop, post-normalized, then fed into BYOL online and target networks. The online network includes encoder `f_theta`, projector `g_theta`, and predictor `q_theta`; the target network uses encoder/projector weights `xi` updated as an exponential moving average of the online weights. The objective minimizes normalized mean squared error between online predictions and target projections in both view directions *(p.1-p.3)*.

## Key Equations / Statistical Models

$$
L_{\theta,\xi} = \left\|\overline{q_\theta(z_\theta)} - \overline{z'_\xi}\right\|_2^2 = 2 - 2 \cdot \frac{\langle q_\theta(z_\theta), z'_\xi\rangle}{\|q_\theta(z_\theta)\|_2 \cdot \|z'_\xi\|_2}
$$

Where `v = t(x)` and `v' = t'(x)` are augmented views, `y_theta` and `y'_xi` are representations, `z_theta` and `z'_xi` are projections, `q_theta(z_theta)` is the online prediction, overline denotes L2 normalization, and angle brackets denote inner product *(p.3)*.

$$
L_{\theta,\xi}^{BYOL} = L_{\theta,\xi} + L'_{\theta,\xi}
$$

Where the symmetric loss feeds `v'` to the online network and `v` to the target network for the second direction *(p.3)*.

$$
\xi \leftarrow \tau \xi + (1-\tau)\theta
$$

Where `xi` is the target-network parameter set, `theta` is the online-network parameter set, and `tau` is the target decay rate *(p.3)*.

$$
\tilde{x} = \frac{x-\mu}{\sigma}
$$

Where `mu` and `sigma` are the average and standard deviation of training samples. This pre-normalization stabilizes augmentation sensitivity and normalizes statistical differences across training datasets *(p.4)*.

$$
\tilde{x}_i = \log((1-\lambda)\exp(x_i) + \lambda\exp(x_k))
$$

Where `x_k` is a mixing counterpart from a FIFO memory bank, and `lambda` is sampled from `U(0.0, alpha)`. The authors call this log-mixup-exp because log-mel inputs are expanded to linear scale, mixed, and compressed back to log scale *(p.4)*.

$$
F_C = \lfloor \min(U(h_1,h_2),1.0) \times F \rfloor
$$

$$
T_C = \lfloor U(w_1,w_2) \times T \rfloor
$$

Where `F_C` and `T_C` are random crop frequency-bin and time-frame sizes, `F` is the number of frequency bins, `T` is the number of time frames, `[h1,h2]` and `[w1,w2]` define crop ranges, `U` is a uniform random sampler, and floor is applied. The crop is resized back to input size with bicubic interpolation *(p.4)*.

$$
y = \max(x,1) \oplus \operatorname{mean}(x,1)
$$

Where the encoder reshapes convolutional output to `[B,12,512]`, then computes max and mean over the time axis and combines them by element-wise sum to produce the final embedding *(p.7)*.

## Parameters

| Name | Symbol | Units | Default | Range | Page | Notes |
|------|--------|-------|---------|-------|------|-------|
| Audio sample rate | - | Hz | 16,000 | - | p.4 | All clips converted to log-mel spectrograms |
| Mel frequency bins | F | bins | 64 | 60-7800 Hz | p.4 | Used in pretraining input |
| Window size | - | ms | 64 | - | p.4 | Spectrogram conversion |
| Hop size | - | ms | 10 | - | p.4 | Spectrogram conversion |
| Pretraining segment length | T | frames | 96 | 1,014 ms | p.4 | Randomly cropped from each clip |
| AudioSet pretraining samples | - | samples | 1,963,807 | - | p.5 | balanced + unbalanced train segments |
| AudioSet ablation subset | - | samples | 210,315 | 1/10 AudioSet | p.5 | Used for augmentation/normalization ablations |
| FSD50K development subset | - | samples | 40,966 | - | p.8 | Used for pretraining comparison |
| BYOL-A batch size | - | examples | 256 | - | p.5 | Pretraining |
| BYOL-A epochs | - | epochs | 100 | - | p.5 | AudioSet pretraining |
| FSD50K epochs | - | epochs | 500 | - | p.8 | Chosen to consume sample count closer to AudioSet 1/10 |
| BYOL-A learning rate | - | - | 0.0003 | - | p.5 | Adam |
| Target decay rate | tau | - | 0.99 | - | p.5 | EMA update for target network |
| Mixup hyperparameter | alpha | - | 0.4 | 0.05-0.4 tested in normalization ablation | p.4-p.6 | Smaller alpha preserves original content more |
| Mixup memory bank size | - | samples | 2048 | - | p.4 | FIFO queue, larger than batch size |
| RRC virtual crop time boundary | - | multiple of T | 1.5 | - | p.5 | Time frames can extend beyond input |
| RRC crop range | - | ratio | [0.6, 1.5] | frequency and time | p.5 | Found by Optuna preliminary search |
| Linear evaluation learning rate | - | - | 0.001 | - | p.5 | Adam |
| Linear evaluation max epochs | - | epochs | 200 | - | p.5 | Early stopping after 10 epochs |
| Evaluation repeats | - | runs | 3 | 3-5 | p.4 | Three full AudioSet cycles; five for 1/10 AudioSet/FSD50K |
| Encoder parameters 512-d | - | parameters | 600,192 | - | p.7 | Appendix architecture |
| Encoder parameters 1024-d | - | parameters | 1,649,792 | - | p.7 | Appendix architecture |
| Encoder parameters 2048-d | - | parameters | 5,321,856 | - | p.7 | Appendix architecture |
| Dropout rate | - | - | 0.3 | - | p.7 | Encoder architecture Table IV |

## Effect Sizes / Key Quantitative Results

| Outcome | Measure | Value | CI | p | Population/Context | Page |
|---------|---------|-------|----|---|--------------------|------|
| BYOL-A 2048-d average | accuracy | 77.8% | - | - | Six downstream tasks | p.6 |
| BYOL-A 1024-d average | accuracy | 76.5% | - | - | Six downstream tasks | p.6 |
| BYOL-A 512-d average | accuracy | 73.3% | - | - | Six downstream tasks | p.6 |
| COLA' 2048-d average | accuracy | 68.7% | - | - | Reproduced implementation | p.6 |
| BYOL-A 2048-d NSynth | accuracy | 74.1% | - | - | Musical instrument family classification | p.6 |
| BYOL-A 2048-d UrbanSound8K | accuracy | 79.1% | - | - | Ten acoustic-scene classes | p.6 |
| BYOL-A 2048-d VoxCeleb1 | accuracy | 40.1% | - | - | 1,211 speaker classes | p.6 |
| BYOL-A 2048-d VoxForge | accuracy | 90.2% | - | - | Six language ID classes | p.6 |
| BYOL-A 2048-d SPCV2/12 | accuracy | 91.0% | - | - | 12-class Speech Commands V2 variant | p.6 |
| BYOL-A 2048-d SPCV2 | accuracy | 92.2% | - | - | 35-class Speech Commands V2 | p.6 |
| Mixup+RRC BYOL-A ablation average | accuracy | 72.3% | - | - | 1/10 AudioSet, 512-d | p.6 |
| Mixup-only average | accuracy | 63.9% | - | - | Degradation -8.4 from BYOL-A | p.6 |
| RRC-only average | accuracy | 68.4% | - | - | Degradation -3.9 from BYOL-A | p.6 |
| Gaussian-only average | accuracy | 23.2% | - | - | Degradation -49.1 from BYOL-A | p.6 |
| Without post-normalization | accuracy | 72.1% | - | - | Degradation -0.2 | p.6 |
| Without pre-normalization, alpha=0.4 | accuracy | 68.9% | - | - | Degradation -3.4 | p.6 |
| COLA'+Mixup+RRC average | accuracy | 68.2% | - | - | Improvement +7.3 over COLA' | p.7 |
| FSD50K pretraining average | accuracy | 70.1% | - | - | Difference -2.2 vs AudioSet 1/10 | p.8 |

## Methods & Implementation Details
- BYOL-A starts from one audio segment and creates two views by applying the same type of audio augmentation module to duplicated normalized inputs *(p.2-p.3)*.
- The online and target networks share architecture but not weights; the target weights are the exponential moving average of online weights *(p.3)*.
- The audio augmentation module order is pre-normalization, mixup, random resize crop, post-normalization *(p.3)*.
- Pre-normalization makes inputs approximately follow `N(0,1)` and stabilizes later augmentation blocks, especially mixup *(p.4)*.
- Mixup operates in linear amplitude space despite log-mel inputs: exponentiate log-mel values, mix with a memory-bank sample, then take log again *(p.4)*.
- Mixup samples `lambda` uniformly from `U(0.0, alpha)` rather than beta-distribution mixup; a smaller `alpha` preserves more original content, and `alpha=0.4` is the preliminary-search sweet spot *(p.4-p.6)*.
- Random resize crop is used as an approximation of pitch shifting and time stretching on time-frequency features; the crop can include zero-filled virtual regions outside the original input *(p.4)*.
- Post-normalization adjusts statistical drift caused by earlier augmentations and uses batch-sample statistics in the same manner as pre-normalization *(p.4)*.
- Linear downstream evaluation freezes the pretrained encoder and trains a single linear layer with Adam, learning rate 0.001, max 200 epochs, and early stopping after 10 epochs *(p.5)*.
- COLA' comparison uses the same encoder and normalization module as BYOL-A, bilinear similarity because it performs better, batch size 1024, and otherwise the same pretraining parameters as BYOL-A *(p.5)*.

## Figures of Interest
- **Fig. 1 (p.1):** BYOL-A scenario: one input audio segment branches into two augmented views, processed by online/target networks, and optimized in embedding space.
- **Fig. 2 (p.3):** BYOL and BYOL-A system overview, including online predictor, target EMA update, and audio replacement of image augmentation.
- **Fig. 3 (p.3):** BYOL-A augmentation module: pre-normalization, mixup, random resize crop, post-normalization.
- **Fig. 4 (p.3-p.4):** Random resize crop diagram showing virtual crop boundary and resize back to input dimensions.
- **Table I (p.6):** Main downstream task comparison; BYOL-A 2048-d is best average at 77.8%.
- **Table II (p.6):** Augmentation ablation for Mixup, Gaussian-noise, RRC, and combinations.
- **Table III (p.6):** Normalization ablation; removing pre-normalization hurts more than removing post-normalization.
- **Table IV (p.7):** Encoder architecture and parameter count for the 2048-d model.
- **Table V (p.7):** Applying BYOL-A augmentation blocks to COLA' improves COLA' average but still trails full BYOL-A.
- **Table VI (p.8):** FSD50K pretraining comparison, showing lower average than AudioSet 1/10 but still above conventional methods.

## Results Summary
BYOL-A improves with embedding capacity and reaches 77.8% average at 2048 dimensions, outperforming reproduced COLA' at 68.7% and reference baselines where comparable. Ablations show the full Mixup+RRC combination is best on average. RRC-only is stronger than mixup-only overall, but mixup is particularly useful for speech-command tasks where foreground utterance invariance dominates. Removing pre-normalization hurts more than removing post-normalization, and FSD50K pretraining is viable but weaker than AudioSet 1/10 because of smaller data size *(p.5-p.8)*.

## Limitations
The method is tuned and evaluated for classification transfer rather than exact audio identification, retrieval, or localization. The approach depends on augmentation design and reported Optuna-found crop ranges rather than a fully theory-derived setting. It uses AudioSet-scale pretraining for the best results and a custom CNN rather than testing large modern audio encoders. Some task behavior is mixed: mixup can hurt VoxCeleb1 because speaker identity may depend on fine texture such as consonant or breathing details, and background noise is relatively low in that dataset *(p.5-p.6)*.

## Arguments Against Prior Work
- Contrastive and triplet methods require comparing multiple segments, and their temporal relationship assumptions can be wrong for repetitive music or short acoustic events *(p.1-p.2)*.
- Contrastive learning requires many negative samples or queues, whereas BYOL-A avoids negative samples entirely *(p.1-p.3)*.
- Mixup variants in prior contrastive audio work use audio content differently or still rely on contrastive loss, while BYOL-A uses mixup inside a single-segment BYOL setting *(p.2)*.
- COLA and TRILL are strong but rely on two-segment or speech-oriented assumptions; BYOL-A learns from a single segment and outperforms reproduced COLA' in the authors' comparison *(p.2, p.5-p.6)*.

## Design Rationale
- Single-segment learning avoids brittle assumptions about which different time segments should agree or disagree *(p.1-p.2)*.
- Mixup is chosen to make foreground acoustic events invariant to background changes because natural sounds are mixtures from multiple sources *(p.2, p.4)*.
- RRC is chosen to approximate pitch and time variation while preserving useful time-frequency details *(p.2-p.4)*.
- Pre-normalization keeps augmentation sensitivity stable and makes log-mixup-exp effects comparable across datasets *(p.4, p.6-p.7)*.
- Post-normalization recovers from statistical drift introduced by augmentations *(p.4, p.7)*.
- The custom CNN is intentionally simpler than image-domain networks because smaller networks have been practically useful in audio ML and still score competitively *(p.5)*.

## Testable Properties
- A BYOL-A implementation should have no negative samples and should train online/target networks from two augmented views of the same audio segment *(p.1-p.3)*.
- The target network update should use `xi <- tau xi + (1 - tau) theta` with `tau = 0.99` in the reported setup *(p.3, p.5)*.
- Pretraining features should be 16 kHz log-mel spectrograms with 64 ms windows, 10 ms hop, 64 mel bins over 60-7800 Hz, and 96-frame segments *(p.4)*.
- Mixup should use `lambda ~ U(0.0, alpha)` with `alpha=0.4`, a 2048-sample FIFO memory bank, and log-mixup-exp over log-mel inputs *(p.4-p.5)*.
- RRC should sample crop sizes using ranges `[0.6,1.5]` for both frequency and time, allow virtual zero-filled crop areas, and bicubic-resize to input shape *(p.4-p.5)*.
- Removing pre-normalization should reduce average accuracy more than removing post-normalization under the authors' ablation *(p.6)*.
- BYOL-A 2048-d should outperform reproduced COLA' 2048-d on the six-task average under the paper's evaluation setup *(p.6)*.

## Relevance to Project
BYOL-A is relevant to audioprint as a compact self-supervised embedding recipe for robust semantic or perceptual audio representation. It is not an exact fingerprinting method, but its augmentation module directly targets invariances that matter in audio search: background mixing, pitch/time variation, and statistical drift. It could be used as a candidate-generation or reranking representation alongside classical landmark, chroma, and binary hash systems.

## Open Questions
- [ ] Do BYOL-A embeddings retain enough local identity and timing detail for fingerprint lookup, or are they mainly useful for semantic reranking?
- [ ] Can the 512-d or 1024-d models give better storage/search tradeoffs than the best 2048-d accuracy model?
- [ ] How do BYOL-A embeddings behave under exact-fingerprint distortions such as codec compression, replay, pitch shift, time scaling, and partial queries?
- [ ] Does mixup hurt tasks where fine identity texture is essential, as the authors suspect for VoxCeleb1?
- [ ] Can RRC ranges be retuned for music-identification and cover-song settings rather than general AudioSet transfer?

## Related Work Worth Reading
- BYOL for the online/target architecture and predictor/EMA anti-collapse design *(p.3, p.8)*.
- COLA for the directly compared contrastive audio baseline and two-segment alternative *(p.2, p.5-p.8)*.
- TRILL, OpenL3, and COALA for representation baselines that use speech, audio-video, or audio-tag supervision *(p.5-p.8)*.
- AudioSet and FSD50K for pretraining-data scale effects *(p.5, p.8)*.

## Reading Provenance
Read directly from page images `pngs/page-000.png` through `pngs/page-007.png`. No PDF text extraction was used.

## Collection Cross-References

### Already in Collection
- [Contrastive Learning of General-Purpose Audio Representations](../Saeed_2020_ContrastiveLearningGeneral-PurposeAudio/notes.md) - cited as COLA, the direct two-segment contrastive audio baseline reproduced as COLA' and compared against BYOL-A.
- [Unsupervised Learning of Semantic Audio Representations](../Jansen_2017_UnsupervisedLearningSemanticAudio/notes.md) - cited as a semantic audio representation-learning predecessor using triplet-loss relationships between audio segments.
- [Look, Listen, and Learn More: Design Choices for Deep Audio Embeddings](../Cramer_2019_LookListenLearnMore/notes.md) - cited as the OpenL3 audio-visual embedding reference baseline.

### New Leads (Not Yet in Collection)
- Grill et al. (2020) - "Bootstrap Your Own Latent" - core BYOL online/target non-contrastive learning architecture.
- Chen et al. (2020) - "A Simple Framework for Contrastive Learning of Visual Representations" - SimCLR contrastive visual pretraining baseline.
- Fonseca et al. (2020) - "FSD50K: an open dataset of human-labeled sound events" - smaller pretraining corpus used in the appendix comparison.
- Favory et al. - "Coala: Co-aligned autoencoders for learning semantically enriched audio representations" - audio+tag reference baseline.
- Zhang et al. (2018) - "mixup: Beyond empirical risk minimization" - source of the mixup augmentation family adapted into log-mixup-exp.

### Now in Collection (previously listed as leads)
- [Audio Set: An Ontology and Human-Labeled Dataset for Audio Events](../Gemmeke_2017_AudioSetOntologyHuman-labeled/notes.md) - Defines the broad YouTube audio-event corpus and ontology used as BYOL-A's large-scale pretraining source.

### Supersedes or Recontextualizes
- [Contrastive Learning of General-Purpose Audio Representations](../Saeed_2020_ContrastiveLearningGeneral-PurposeAudio/notes.md) - BYOL-A directly recontextualizes COLA by showing that a single-segment BYOL objective plus audio augmentations can outperform a reproduced COLA' contrastive baseline while avoiding negative samples.

### Cited By (in Collection)
- (none found)

### Conceptual Links (not citation-based)
- [Contrastive Learning of General-Purpose Audio Representations](../Saeed_2020_ContrastiveLearningGeneral-PurposeAudio/notes.md) - Strong connection: BYOL-A is a direct successor/comparator to COLA, preserving the general-purpose AudioSet transfer goal while replacing same-clip contrastive positives with single-segment augmented BYOL views.
- [Contrastive Learning of Musical Representations](../Spijkervet_2021_ContrastiveLearningMusicalRepresentations/notes.md) - Moderate connection: both use augmentation-driven self-supervised audio representation learning, but BYOL-A avoids negatives and targets broad environmental/speech/music transfer while CLMR uses SimCLR-style contrast over raw music waveforms.
- [PANNs: Large-Scale Pretrained Audio Neural Networks for Audio Pattern Recognition](../Kong_2019_PANNsLarge-ScalePretrainedAudio/notes.md) - Moderate connection: both are AudioSet-scale general-purpose audio representation baselines, but PANNs uses supervised AudioSet tagging and BYOL-A uses label-free BYOL pretraining.
- [Neural Audio Fingerprint for High-Specific Audio Retrieval Based on Contrastive Learning](../Chang_2020_NeuralAudioFingerprintHigh-specific/notes.md) - Moderate connection: both learn neural audio embeddings with augmentation-sensitive objectives, but BYOL-A optimizes semantic/classification transfer while Chang optimizes high-specific exact segment retrieval.
