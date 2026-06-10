---
title: "Deep Content-Based Music Recommendation"
authors: "Aaron van den Oord, Sander Dieleman, Benjamin Schrauwen"
year: 2013
venue: "Advances in Neural Information Processing Systems 26"
doi_url: "https://papers.nips.cc/paper/5004-deep-content-based-music-recommendation"
pages: 9
---

# Deep Content-Based Music Recommendation

## One-Sentence Summary
This paper learns collaborative-filtering latent song factors from implicit listening data, then trains audio models, especially CNNs over log-mel spectrograms, to predict those latent factors for cold-start music recommendation. *(p.1-p.6)*

## Problem Addressed
Collaborative filtering works well when usage data exists, but fails for new or unpopular songs with no listens. Pure content-based recommendation can use metadata or acoustic similarity, but hand-designed similarity metrics do not necessarily match listener preference. The paper reframes content recommendation as predicting collaborative-filtering latent factors from audio. *(p.1-p.3)*

## Key Contributions
- Uses weighted matrix factorization (WMF) on implicit play counts to derive target latent vectors for songs and users. *(p.3-p.4)*
- Compares MFCC bag-of-words, linear regression, MLP, metric learning to rank, and CNNs for predicting song latent factors from audio. *(p.4-p.6)*
- Shows CNNs trained on log-compressed mel spectrograms significantly outperform bag-of-words baselines on subset and full-dataset recommendation metrics. *(p.5-p.6)*
- Demonstrates that predicted latent factors preserve useful audience/genre neighborhoods in qualitative nearest-neighbor and t-SNE views. *(p.6-p.7)*

## Methodology
The authors first run WMF on implicit feedback from the Echo Nest Taste Profile subset to learn user vectors `x_u` and song vectors `y_i`. The song vectors become supervised targets for audio models. At recommendation time for a cold-start song, the audio model predicts `y_i`; recommendations are scored for a user `u` by the dot product `x_u^T y_i`, with highest scores ranked first. *(p.3-p.6)*

The baseline converts audio to MFCC bag-of-words features and learns regressors to the latent factors. The stronger model computes log-compressed mel spectrogram windows and trains convolutional neural networks directly on the audio time-frequency representation. Clip-level predictions are obtained by averaging predictions over consecutive windows. *(p.4-p.5)*

## Key Equations / Statistical Models

$$
p_{ui} = I(r_{ui} > 0)
$$

Where: `r_ui` is the play count for user `u` and song `i`; `p_ui` is binary preference indicating whether the user ever listened to the song. *(p.3)*

$$
c_{ui} = 1 + \alpha \log(1 + \epsilon^{-1} r_{ui})
$$

Where: `c_ui` is confidence in preference `p_ui`; higher play counts give higher confidence; `alpha` and `epsilon` are hyperparameters. *(p.3)*

$$
\min_{x_*, y_*} \sum_{u,i} c_{ui}(p_{ui} - x_u^T y_i)^2 + \lambda\left(\sum_u ||x_u||^2 + \sum_i ||y_i||^2\right)
$$

Where: `x_u` is a user latent factor vector, `y_i` is a song latent factor vector, and `lambda` regularizes both. The sum ranges over all users and songs, so ALS is used instead of SGD. *(p.4)*

$$
\min_\theta \sum_i ||y_i - y_i' ||^2
$$

Where: `y_i` is the WMF target song factor and `y_i'` is the model prediction from audio; this is the MSE objective. *(p.5)*

$$
\min_\theta \sum_{u,i} c_{ui}(p_{ui} - x_u^T y_i')^2
$$

Where: the audio model prediction `y_i'` is optimized through the WMF weighted prediction error (WPE) objective; empirically this underperforms MSE. *(p.5-p.6)*

## Parameters

| Name | Symbol | Units | Default | Range | Page | Notes |
|------|--------|-------|---------|-------|------|-------|
| Echo Nest songs | - | songs | over 380,000 | - | 3 | Taste Profile subset linked to MSD. |
| Echo Nest users | - | users | 1,000,000 | - | 3 | Implicit play counts. |
| Last.fm tagged songs | - | songs | over 500,000 | - | 3 | Used for tag/semantic evaluation. |
| 7digital audio clip coverage | - | percent | 99 | - | 3 | 29-second clips downloaded for nearly all MSD songs. |
| Audio clip duration | - | seconds | 29 | - | 3 | Commercial preview clips. |
| MFCC frame size | - | samples/ms | 1024 / 23 ms | - | 4 | Sampling rate 22050 Hz. |
| MFCC hop size | - | samples | 512 | - | 4 | First and second order differences included. |
| MFCC coefficients | - | dimensions | 39 | - | 4 | 13 MFCCs plus deltas and delta-deltas. |
| K-means dictionary size | - | clusters | 4000 | - | 4 | Vector quantization for bag-of-words. |
| PCA variance retained | - | percent | 95 | - | 4 | Dimensionality reduction before linear/MLP/MLR baselines. |
| Mel spectrogram bins | - | components | 128 | - | 5 | Log-compressed mel spectrogram input to CNN. |
| CNN training window | - | seconds | 3 | - | 5 | Random windows sampled from clips. |
| Subset songs | - | songs | 9,330 | - | 5 | Most popular songs in initial experiments. |
| Subset users | - | users | 20,000 | - | 6 | Listening data for initial experiments. |
| Subset test songs | - | songs | 1,881 | - | 6 | Initial evaluation split. |
| Full dataset songs | - | songs | 382,410 | - | 6 | Songs with usage data and downloadable clip. |
| Full dataset users | - | users | 1,000,000 | - | 6 | Full-scale evaluation. |
| Full dataset test songs | - | songs | 46,728 | - | 6 | Full-scale evaluation split. |
| Latent factor dimensions | - | dims | 50 subset / 400 full | 50-400 | 5-6 | 50 for subset experiments and tag AUC; 400 for full data. |
| Recommendation cutoff | - | items/user | 500 | - | 6 | mAP computed at 500 recommendations per user. |

## Effect Sizes / Key Quantitative Results

| Outcome | Measure | Value | CI | p | Population/Context | Page |
|---------|---------|-------|----|---|--------------------|------|
| Tag prediction from BoW audio | AUC | 0.69365 | - | - | 9,330-song subset, 50 tags | 5 |
| Tag prediction from WMF latent factors | AUC | 0.86703 | - | - | Same tag task | 5 |
| Metric learning to rank | mAP / AUC | 0.01801 / 0.60608 | - | - | 9,330-song subset | 6 |
| Linear regression BoW | mAP / AUC | 0.02389 / 0.63518 | - | - | 9,330-song subset | 6 |
| MLP BoW | mAP / AUC | 0.02536 / 0.64611 | - | - | 9,330-song subset | 6 |
| CNN with MSE | mAP / AUC | 0.05016 / 0.70987 | - | - | 9,330-song subset | 6 |
| CNN with WPE | mAP / AUC | 0.04323 / 0.70101 | - | - | 9,330-song subset | 6 |
| Random factors | mAP / AUC | 0.00015 / 0.49935 | - | - | Full 382,410-song dataset | 6 |
| Linear regression BoW | mAP / AUC | 0.00101 / 0.64522 | - | - | Full dataset | 6 |
| CNN with MSE | mAP / AUC | 0.00672 / 0.77192 | - | - | Full dataset | 6 |
| WMF usage-data upper bound | mAP / AUC | 0.23278 / 0.96070 | - | - | Full dataset, target factors from usage data | 6 |

## Methods & Implementation Details
- Treat play count as implicit feedback: any positive play count becomes preference 1, and confidence grows logarithmically with play count. *(p.3)*
- Optimize WMF with alternating least squares because the objective sums over all user-song pairs, including absent interactions. *(p.4)*
- Use WMF song latent vectors as ground truth for audio regression; any large implicit-feedback latent factor model could be substituted. *(p.4)*
- MFCC baseline: 13 MFCCs from 1024-sample/23 ms windows at 22050 Hz, hop 512 samples, plus first/second derivatives for 39 coefficients. *(p.4)*
- Bag-of-words baseline: learn a 4000-word K-means dictionary, count assigned audio frames per song, reduce with PCA retaining 95% variance, then train linear regression/MLP or metric-learning baseline. *(p.4)*
- CNN input: log-compressed mel spectrograms with 128 components, same window and hop sizes as MFCC extraction. *(p.5)*
- CNN training samples: random 3-second windows from audio clips; whole-clip prediction averages consecutive-window predictions. *(p.5)*
- CNN rationale: convolution/pooling can capture local intermediate audio features, share them between latent factors, and model multiple timescales. *(p.5)*
- Dropout was tested but did not significantly improve results. *(p.5)*
- WPE objective did not improve over MSE, likely because confidence weighting emphasizes popular songs at the expense of others. *(p.6)*
- Qualitative evaluation compares cosine-nearest songs under WMF target factors and CNN-predicted factors; predictions are often different but plausible and more varied. *(p.6-p.7)*

## Figures of Interest
- **Table 1 (p.2):** Examples of positive/negative artists for three latent factors; factors separate styles such as pop/R&B, electronic/indie, and classic rock.
- **Table 2 (p.6):** Subset mAP/AUC results showing CNN with MSE strongest among considered models.
- **Table 3 (p.6):** Full dataset results showing CNN with MSE strongly beats linear BoW but remains far below WMF upper bound.
- **Table 4 (p.7):** Qualitative nearest-neighbor examples for Jonas Brothers, Beyonce, Coldplay, and Daft Punk.
- **Figure 1 (p.7):** t-SNE of predicted usage patterns from audio, with clusters corresponding to genre/audience neighborhoods.

## Results Summary
The latent factors are semantically meaningful: using them for Last.fm tag prediction reaches AUC 0.86703 versus 0.69365 from audio BoW features alone. In recommendation experiments, CNNs over log-mel spectrograms beat MFCC bag-of-words baselines, with full-dataset AUC 0.77192 versus 0.64522 for linear regression. However, the full WMF upper bound is much higher at AUC 0.96070 and mAP 0.23278, confirming that many preference drivers, including popularity, reputation, lyrics, and location, are not recoverable from audio alone. *(p.5-p.6)*

Qualitative nearest-neighbor results are not identical to usage-data neighbors, but they remain plausible and often more varied. The t-SNE plot suggests that predicted latent factors preserve broad audience clusters such as hip-hop, rock, pop, and electronic music. *(p.6-p.7)*

## Limitations
- Audio cannot recover all factors that shape preference, especially popularity, artist reputation, lyrical content, and location. *(p.2, p.6)*
- WPE/popularity-weighted optimization can overemphasize popular training songs and hurt generalization to less popular songs. *(p.6, p.8)*
- CNN performance remains far below the usage-data upper bound. *(p.6)*
- The model uses commercial 29-second previews, so full-song structure and long-range context are not modeled. *(p.3, p.5)*
- Dropout did not significantly improve the reported models. *(p.5)*

## Arguments Against Prior Work
- Metadata-only recommendation gives predictable results and does not help much if it recommends artists already known to the user. *(p.2)*
- Ad hoc audio similarity metrics may not be optimal for listener preference. *(p.2)*
- Ranking-loss approaches are harder to scale; the authors choose quadratic losses and suspect ranking losses may inherit the same popularity bias as WPE. *(p.8)*
- Combining collaborative filtering and content features did not improve recommendation accuracy over collaborative filtering alone in Weston et al.; this paper instead uses content only to predict factors when usage data is absent. *(p.8)*

## Design Rationale
- WMF is selected because it is designed for large implicit-feedback datasets and has an efficient ALS optimizer. *(p.3-p.4)*
- Predicting latent factors from audio avoids requiring usage data for new songs while preserving the recommendation semantics learned from users. *(p.4)*
- CNNs are preferred over fixed MFCC BoW features because they can learn intermediate features, share them across factors, and exploit multiple timescales. *(p.5)*
- MSE is preferred over WPE in the final result because WPE weighting biases the model toward popular songs. *(p.6)*

## Testable Properties
- WMF preference must be binary: `p_ui = 1` exactly when play count is positive. *(p.3)*
- Confidence must increase logarithmically with play count as `1 + alpha log(1 + epsilon^-1 r_ui)`. *(p.3)*
- A faithful BoW baseline should use 39-dimensional MFCC+deltas, 4000 K-means words, PCA at 95% variance, then a regressor. *(p.4)*
- A faithful CNN baseline should use log-compressed 128-bin mel spectrogram windows and average 3-second-window predictions over the clip. *(p.5)*
- On the subset, CNN MSE should outperform MLP and linear BoW baselines in both mAP and AUC. *(p.6)*
- On the full dataset, CNN MSE should have far higher AUC than random and linear BoW, but much lower than WMF upper bound. *(p.6)*

## Relevance to Project
For audioprint, this paper is less about exact fingerprint lookup and more about learned audio embeddings for semantic retrieval or recommendation. It provides an older but concrete cold-start architecture: train a collaborative/behavioral target, then learn an audio model that maps spectrograms into that target space.

## Open Questions
- [ ] Would modern contrastive audio encoders close more of the gap to the WMF upper bound?
- [ ] Can predicted latent factors complement exact fingerprints as a fallback when no exact audio match exists?
- [ ] How stable are the learned factors under smaller, domain-specific catalogs?
- [ ] Does optimizing a ranking objective with modern debiasing avoid the popularity issue observed for WPE?

## Related Work Worth Reading
- Hu, Koren, and Volinsky 2008: WMF for implicit collaborative filtering. *(p.3, p.9)*
- McFee, Barrington, and Lanckriet 2012: collaborative-filter-trained content similarity for music recommendation. *(p.8-p.9)*
- Weston et al. 2012: latent collaborative retrieval with ranking loss and content features. *(p.8-p.9)*
- Humphrey, Bello, and LeCun 2012: deep architectures for automatic feature learning in MIR. *(p.2, p.9)*
- Bertin-Mahieux et al. 2011/2012: Million Song Dataset and challenge data sources. *(p.3, p.9)*

## Extraction Provenance
Notes were extracted by reading every generated page image `pngs/page-000.png` through `pngs/page-008.png` directly; no PDF text extraction was used.

## Collection Cross-References

### Already in Collection
- (none found for direct citations)

### New Leads (Not Yet in Collection)
- Hu, Koren, and Volinsky (2008), "Collaborative filtering for implicit feedback datasets" - WMF algorithm used to learn the latent user/song factors.
- McFee, Barrington, and Lanckriet (2012), "Learning content similarity for music recommendation" - closest content-similarity predecessor and metric-learning baseline.
- Weston et al. (2012), "Latent collaborative retrieval" - ranking-loss collaborative retrieval method discussed as less scalable and potentially popularity-biased.
- Bertin-Mahieux et al. (2011), "The million song dataset" - source dataset for metadata/audio features.
- McFee et al. (2012), "The million song dataset challenge" - source of the Taste Profile challenge context.

### Supersedes or Recontextualizes
- Recontextualizes content-based audio similarity as supervised prediction into a collaborative-filtering latent space: audio features are not the recommendation target themselves, but a fallback estimator when usage data is absent. *(p.3-p.6)*

### Cited By (in Collection)
- [Contrastive Learning of Musical Representations](../Spijkervet_2021_ContrastiveLearningMusicalRepresentations/notes.md) - cites Oord et al. as prior deep content-based music recommendation work and a music-representation baseline before CLMR's self-supervised raw-waveform contrastive approach.

### Conceptual Links (not citation-based)
- [Disentangled Multidimensional Metric Learning for Music Similarity](../Lee_2020_DisentangledMultidimensionalMetricLearning/notes.md) - Strong connection: both learn music-audio embedding spaces for recommendation/similarity beyond exact ID; Oord predicts collaborative-filtering factors from audio, while Lee et al. learns explicitly disentangled tag/tempo/track dimensions for controllable retrieval.
- [Look, Listen, and Learn More: Design Choices for Deep Audio Embeddings](../Cramer_2019_LookListenLearnMore/notes.md) - Moderate connection: both evaluate design choices for deep audio embeddings; Oord trains recommendation targets from usage data, while Cramer evaluates self-supervised audio-visual embeddings for downstream audio tasks.
- [PANNs: Large-Scale Pretrained Audio Neural Networks for Audio Pattern Recognition](../Kong_2019_PANNsLarge-ScalePretrainedAudio/notes.md) - Moderate connection: PANNs provides modern pretrained audio backbones that could replace Oord's early CNN for predicting latent recommendation factors.
- [CLAP: Learning Audio Concepts From Natural Language Supervision](../Elizalde_2022_CLAPLearningAudioConcepts/notes.md) - Moderate connection: CLAP learns semantic audio embeddings from text supervision, offering a different cold-start semantic signal than Oord's collaborative-filtering latent targets.
- [Large-Scale Cover Song Recognition Using Hashed Chroma Landmarks](../Bertin-Mahieux_2011_HashedChromaLandmarks/notes.md) - Moderate connection: both use Million Song Dataset scale to study music retrieval, but Oord targets user-preference recommendation while Bertin-Mahieux targets cover/version retrieval.
