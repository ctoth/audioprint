---
title: "Fréchet Audio Distance: A Reference-Free Metric for Evaluating Music Enhancement Algorithms"
authors: "Kevin Kilgour, Mauricio Zuluaga, Dominik Roblek, Matthew Sharifi"
year: 2019
venue: "Interspeech 2019"
doi_url: "https://doi.org/10.21437/Interspeech.2019-2219"
pages: "2350-2354"
---

# Fréchet Audio Distance: A Reference-Free Metric for Evaluating Music Enhancement Algorithms

## One-Sentence Summary
Defines Fréchet Audio Distance (FAD), a reference-free set-level metric that compares VGGish embedding statistics of enhanced/evaluated music against statistics from a large clean music reference set, and validates it against artificial distortions and human pairwise judgments. *(p.2350-p.2354)*

## Problem Addressed
Music enhancement needs a quantitative metric for outputs that may sound more like studio-recorded music even when they differ from a particular studio reference waveform. Standard full-reference signal metrics such as SDR and SIR can prefer outputs closer to the reference signal while missing perceived quality; the authors explicitly note cases where lower SDR reconstructions are more pleasant to listeners. *(p.2350)*

## Key Contributions
- Adapts Fréchet Inception Distance to audio by replacing image Inception embeddings with VGGish audio embeddings and comparing multivariate Gaussian statistics between an evaluation set and a clean reference corpus. *(p.2351)*
- Makes the metric reference-free at clip level: it scores an evaluation set without needing clean/noisy paired references for each evaluated clip. *(p.2351, p.2353)*
- Tests FAD across artificial distortions including Gaussian noise, pops, mel filters, reverberation, quantization, high-pass/low-pass filters, Griffin-Lim reconstruction, speed change, and pitch change. *(p.2351-p.2352)*
- Compares FAD to SDR, cosine distance, and magnitude L2 against large-scale human pairwise preferences; FAD correlates best overall with human ratings at 0.52 versus SDR 0.39, cosine distance -0.15, and magnitude L2 -0.01. *(p.2350, p.2353)*

## Study Design
- **Type:** Empirical metric validation with artificial distortion sweeps and human pairwise evaluation. *(p.2351-p.2353)*
- **Population:** 20 trained human raters evaluated 69,300 pairwise comparisons over 300 five-second segments, using 25 minutes of audio covering 10 distortions and 21 parameter configurations. *(p.2353)*
- **Intervention(s):** Apply controlled distortions to evaluation audio; each distortion parameter configuration is applied separately and in parallel to every segment in the evaluation set. *(p.2351)*
- **Comparator(s):** FAD is compared to SDR, cosine distance, and magnitude L2 distance; human ratings from Plackett-Luce worth values are the perceptual comparator. *(p.2352-p.2353)*
- **Primary endpoint(s):** Correlation between metric score and human preference ranking / Plackett-Luce worth values. *(p.2353)*
- **Follow-up:** No longitudinal follow-up; this is a benchmark-style metric validation. *(p.2354)*

## Methodology
FAD computes embeddings from a pretrained audio classifier, estimates a multivariate Gaussian for the evaluated/enhanced audio set and another for a clean reference music set, then computes the Fréchet distance between those Gaussians. The metric intentionally ignores individual clean references and compares distributional statistics, making it usable when the target clean signal is unavailable. *(p.2351)*

The embedding model is VGGish, derived from VGG image recognition and trained on YouTube-8M-like large-scale YouTube videos as an audio classifier with 3000 classes. The paper uses activations from the 128-dimensional layer before the final classification layer as embeddings. *(p.2351)*

## Key Equations / Statistical Models

$$
F(\mathcal{N}_b, \mathcal{N}_e) = \lVert \mu_b - \mu_e \rVert^2 + tr(\Sigma_b + \Sigma_e - 2\sqrt{\Sigma_b \Sigma_e})
$$

Where `tr` is the matrix trace; `\mathcal{N}_e(\mu_e, \Sigma_e)` is the Gaussian estimated from evaluation-set embeddings and `\mathcal{N}_b`/`\mathcal{N}_r` is the Gaussian estimated from clean reference/background embeddings. The paper often refers to this value as an algorithm's FAD score when fixed reference and input/noisy evaluation sets are used across algorithms. *(p.2351)*

$$
SDR(s_d, s_c) = \frac{\lVert s_{target} \rVert^2}{\lVert e_{interf} + e_{noise} + e_{artif} \rVert^2}
$$

Where `s_d` is distorted audio, `s_c` is corresponding clean audio, and the denominator decomposes interference, noise, and artifact error terms following Vincent et al. *(p.2352)*

$$
magnitudeL2(s_d, s_c) = \lVert |stft(s_d)| - |stft(s_c)| \rVert_2
$$

Where the metric compares magnitude STFTs of distorted and clean signals. The authors omit L2 from some analysis because, on normalized signals, it is equivalent to cosine distance. *(p.2352)*

$$
cosdist(s_d, s_c) = 1 - \frac{s_d \cdot s_c}{\lVert s_d \rVert \lVert s_c \rVert}
$$

Where output range is 0 to 2: near 0 means positive correlation, near 2 means negative correlation, and near 1 means uncorrelated or insignificantly correlated. *(p.2352)*

## Parameters

| Name | Symbol | Units | Default | Range | Page | Notes |
|------|--------|-------|---------|-------|------|-------|
| VGGish embedding dimensionality | - | dimensions | 128 | - | 2351 | Activations from the layer before final classification. |
| VGGish input window | - | seconds | 1 | - | 2351 | 96 frames of 64-dimensional log-mel features over 1 second. |
| Log-mel frame count per VGGish input | - | frames | 96 | - | 2351 | Consecutive frames from magnitude spectrogram. |
| Log-mel bins per frame | - | bins | 64 | - | 2351 | Input feature dimension for each frame. |
| Evaluation window hop | t | seconds | 0.5 | - | 2351 | Chosen after initial experiments; every other overlapping 1-second window is used. |
| Window overlap | - | percent | 50 | - | 2351 | Induced by 1-second windows with 0.5-second hop. |
| Minimum evaluation audio for stable FAD | - | minutes | 25 | >=25 | 2351 | Evaluation embeddings required from at least 25 minutes of audio. |
| MagnaTagATune total audio | - | hours | 600 | - | 2351 | Dataset used for experiments, sampled at 16 kHz. |
| Reference music split | - | hours | 540 | - | 2351 | Clean reference music set. |
| Evaluation split | - | hours | 60 | - | 2351 | Used to compute metric statistics after distortion. |
| Human evaluation subset | - | minutes | 25 | - | 2351, 2353 | 300 clips of 5 seconds each. |
| Human evaluation clips | - | clips | 300 | - | 2351, 2353 | Each clip is 5 seconds. |
| Human raters | - | raters | 20 | - | 2353 | Trained raters comparing pairs under 40 seconds. |
| Pairwise human comparisons | - | comparisons | 69300 | - | 2353 | Collected and ranked with Plackett-Luce model. |
| Non-distorted clean FAD | - | FAD | 0.2 | - | 2352 | Baseline shown for clean audio. |
| Griffin-Lim low-iteration FAD | - | FAD | 2.4 | iteration parameter 5 | 2352 | Decreases with more iterations and plateaus around 0.31 after 500 iterations. |
| Wide mel filter FAD | - | FAD | 2.4 | 64 bins | 2352 | 32 bins raises FAD to 4.3; 256 bins remains detectable for narrow and wide variants. |

## Effect Sizes / Key Quantitative Results

| Outcome | Measure | Value | CI | p | Population/Context | Page |
|---------|---------|-------|----|---|--------------------|------|
| FAD vs human ratings | correlation coefficient | 0.52 | - | - | 20 raters, 69,300 pairwise comparisons | 2350, 2353 |
| SDR vs human ratings | correlation coefficient | 0.39 | - | - | Same human evaluation | 2350, 2353 |
| Cosine distance vs human ratings | correlation coefficient | -0.15 | - | - | Same human evaluation | 2350, 2353 |
| Magnitude L2 vs human ratings | correlation coefficient | -0.01 | - | - | Same human evaluation | 2350, 2353 |
| Gaussian noise subjective equivalence | qualitative/FAD alignment | RMS 0.18 and std 0.031 similar quality to 16 pops/s and 4-bit quantization | - | - | Authors' subjective observations before large-scale human validation | 2352 |
| SDR insensitivity | qualitative metric failure | high-pass and low-pass distortions have almost invariant SDR | - | - | Fig. 3 comparison of FAD and SDR | 2353 |

## Methods & Implementation Details
- Use a large clean reference music corpus to compute reference embedding mean and covariance once, then compare each evaluated/enhanced set to those fixed statistics. *(p.2351)*
- Extract VGGish embeddings from 1-second windows, using a 0.5-second hop after initial experiments found it worked well. *(p.2351)*
- Require at least 25 minutes of evaluation audio for a stable FAD score. *(p.2351)*
- Use loudness normalization before applying distortions; distortions are designed to be unaffected by loudness normalization. *(p.2351)*
- For algorithm comparison, keep the reference embeddings and the evaluation set of noisy inputs fixed, and compare each algorithm's denoised evaluation embeddings to the reference embeddings. *(p.2351)*
- Compute SDR, cosine distance, and magnitude L2 per distortion parameter configuration as signal-based baselines. *(p.2352)*
- Convert human pairwise choices into per-parameter worth values with a Plackett-Luce model. *(p.2353)*
- Source code is reported available at `https://github.com/google-research/google-research/tree/master/frechet_audio_distance`. *(p.2353)*

## Figures of Interest
- **Fig. 1 (p.2351):** FAD computation overview: enhanced/noisy evaluation audio goes through a model under evaluation, VGGish produces evaluation embeddings, clean reference music produces reference embeddings, and FAD compares mean/covariance statistics.
- **Fig. 2 (p.2352):** Distortion sweep FAD scores across reverberation, Gaussian noise, pops, low/high pass, quantization, Griffin-Lim, and mel filter width/narrowness; clean non-distorted FAD is 0.2.
- **Fig. 3 (p.2352):** FAD vs SDR against human evaluation; pitch-preserving variants are abbreviated PP.
- **Fig. 4 (p.2353):** Human evaluation worth values plotted against FAD and SDR; FAD has stronger overall correlation but outliers for high-pass/low-pass.

## Results Summary
FAD generally increases as artificial distortion magnitude increases, including reverberation, Gaussian noise, pops, low/high-pass filtering, quantization, Griffin-Lim artifacts, and mel-filter variants. Very small Gaussian noise standard deviations have low FAD values around 0.2-0.3, close to the clean baseline. *(p.2352)*

FAD detects distortions that SDR treats poorly: high-pass and low-pass filtering have nearly invariant SDR, while FAD increases with distortion intensity. SDR tends to give consistently low scores for speed up, slow down, and pitch up/down, while FAD rates many of these relative to perceptual intensity. *(p.2353)*

The large-scale human evaluation gives FAD a correlation coefficient of 0.52 against human ratings, better than SDR at 0.39 and much better than cosine distance and magnitude L2. FAD still has outliers, notably high-pass and low-pass distortions. *(p.2353)*

## Limitations
- FAD is set-level and needs enough evaluation audio; the authors require at least 25 minutes for stable scoring, so it is not a single-clip metric. *(p.2351)*
- VGGish input ignores phase and uses mel-scaled bins; the authors note this may miss certain distortions, although Griffin-Lim and mel-filter experiments show it can still detect important artifacts. *(p.2351-p.2352)*
- FAD has human-correlation outliers, especially high-pass and low-pass distortions. *(p.2353)*
- The authors tested artificial distortions rather than a broad suite of real enhancement models, and they identify broader enhancement/generation evaluation as future work. *(p.2354)*

## Arguments Against Prior Work
- SDR/SIR and related full-reference metrics are agnostic to audio type and can penalize enhanced music that sounds more like studio-recorded music to listeners. *(p.2350)*
- Full-reference metrics require a copy of the studio-recorded or clean reference music that the enhancement algorithm should produce, which is often unavailable in real enhancement settings. *(p.2350)*
- Speech perceptual metrics such as PESQ and STOI target speech quality and are not trivially applicable to music enhancement. *(p.2350)*
- SDR is scale-invariant in the `museval` implementation, and the authors cite recent criticism that this property can make SDR problematic as an alternative. *(p.2350)*

## Design Rationale
- Use Fréchet distance because FID already gives a distribution-level quality metric for generated images by comparing Gaussian embedding statistics; FAD transfers this idea to generated/enhanced audio. *(p.2350-p.2351)*
- Use VGGish because it is a pretrained audio classification model with a compact 128-dimensional embedding layer and public availability. *(p.2351)*
- Use a large clean music reference set so evaluation does not require paired clean targets for each degraded or enhanced clip. *(p.2351, p.2354)*
- Use artificial distortion sweeps first because monotonicity under controlled quality degradation is a direct sanity check for an enhancement metric. *(p.2351-p.2352)*

## Testable Properties
- FAD implementation must estimate mean and covariance over embeddings from both reference and evaluation sets and apply the Fréchet Gaussian distance formula. *(p.2351)*
- VGGish feature extraction should produce 128-dimensional embeddings from 96 x 64 log-mel inputs over 1-second windows. *(p.2351)*
- A practical evaluation should use 0.5-second hop windows and at least 25 minutes of evaluated audio for stable FAD. *(p.2351)*
- Clean non-distorted MagnaTagATune audio should have FAD around 0.2 under the authors' setup. *(p.2352)*
- Distortion severity should generally increase FAD for reverberation, Gaussian noise, pops, low/high-pass filtering, quantization, Griffin-Lim, and mel-filter distortions. *(p.2352)*
- Against this paper's human evaluation setup, FAD should correlate better with human worth values than SDR, cosine distance, or magnitude L2. *(p.2353)*

## Relevance to Project
FAD is useful for audioprint as an evaluation-side complement to exact fingerprint retrieval. It gives a distributional perceptual-quality check for generated, enhanced, compressed, or otherwise processed audio that may still be recognizable but no longer waveform-close to a clean reference. It can also serve as a robustness metric when testing whether preprocessing, denoising, or learned embeddings preserve the clean-music manifold rather than only maximizing fingerprint hit rate.

## Open Questions
- [ ] How sensitive is FAD to the particular reference corpus used for an audioprint catalog, especially across genres or recording domains? *(p.2351-p.2354)*
- [ ] Would modern PANNs, CLAP, BEATs, or project-specific embedding backbones improve correlation over VGGish for music fingerprint robustness? *(p.2351)*
- [ ] Can FAD detect distortions that preserve exact fingerprint matches but degrade user-perceived quality? *(p.2352-p.2353)*
- [ ] How should set-level FAD be combined with query-level retrieval metrics such as recall@k, false positive rate, and latency? *(p.2351-p.2354)*

## Related Work Worth Reading
- Heusel et al. on Fréchet Inception Distance for GAN evaluation. *(p.2350, p.2354)*
- Hershey et al. on CNN/VGGish-style large-scale audio classification. *(p.2351, p.2354)*
- Vincent et al. and Le Roux et al. on SDR and its pitfalls. *(p.2350, p.2352, p.2354)*
- Raffel et al. `museval`, because the paper uses that SDR implementation and discusses its scale-invariant behavior. *(p.2350, p.2354)*

## Collection Cross-References

### Already in Collection
- [CNN Architectures for Large-Scale Audio Classification](../Hershey_2016_CNNArchitecturesLarge-ScaleAudio/notes.md) — cited as the VGGish/CNN audio-classification embedding source; FAD depends on VGGish-style 128-dimensional audio embeddings as the perceptual statistics space.

### New Leads (Not Yet in Collection)
- Dowson and Landau (1982) — "The Fréchet distance between multivariate normal distributions" — mathematical source for the Gaussian Fréchet distance used by FAD.
- Heusel et al. (2017) — "GANs trained by a two time-scale update rule converge to a local Nash equilibrium" — FID precedent that FAD adapts from image generation to audio.
- Le Roux et al. (2018) — "SDR-half-baked or well done?" — critique of SDR behavior that motivates FAD's comparison against signal-based metrics.
- Law et al. (2009) — "Evaluation of algorithms using games: The case of music tagging" — MagnaTagATune dataset source for FAD's music reference/evaluation splits.

### Supersedes or Recontextualizes
- None identified.

### Cited By (in Collection)
- (none found)

### Conceptual Links (not citation-based)
- [CDPAM: Contrastive Learning for Perceptual Audio Similarity](../Manocha_2021_CDPAMContrastiveLearningPerceptual/notes.md) — complementary perceptual metric family: CDPAM is learned pairwise perceptual similarity for speech/audio clips, while FAD is a reference-free distributional music-enhancement metric over embedding statistics.
- [PANNs: Large-Scale Pretrained Audio Neural Networks for Audio Pattern Recognition](../Kong_2019_PANNsLarge-ScalePretrainedAudio/notes.md) — later broad-domain AudioSet embeddings are natural candidates to replace VGGish in FAD-like evaluation, testing whether the embedding backbone improves correlation with human judgments.
- [Audio Embeddings as Teachers for Music Classification](../Wang_2023_AudioEmbeddingsTeachers/notes.md) — connects to using fixed pretrained audio embeddings as reusable geometry; FAD uses fixed VGGish geometry for evaluation while this paper uses teacher geometry for training compact students.
