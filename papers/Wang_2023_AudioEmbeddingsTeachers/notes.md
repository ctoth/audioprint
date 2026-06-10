---
title: "Audio Embeddings as Teachers for Music Classification"
authors: "Yiwei Ding; Alexander Lerch"
year: 2023
venue: "Proceedings of the 24th International Society for Music Information Retrieval Conference"
doi_url: "https://archives.ismir.net/ismir2023/paper/000068.pdf"
pages: 9
---

# Audio Embeddings as Teachers for Music Classification

## One-Sentence Summary
This paper trains small music-classification student networks by adding a feature-space regularization loss that forces student features to preserve the pairwise geometry of pre-trained audio embeddings, improving OpenMIC and MagnaTagATune performance without using the teacher at inference time *(p.579-p.584)*.

## Problem Addressed
Modern music classification models and transfer-learning teachers can be expensive to train and slow at inference. The paper asks whether fixed pre-trained audio embeddings can be used only during training as teacher signals so that compact student models inherit useful representation geometry while retaining cheap inference *(p.579-p.580)*.

## Key Contributions
- Integrates transfer learning and feature-based knowledge distillation by using pre-trained audio embeddings as teacher targets for feature-space regularization rather than as frozen inference features *(p.579-p.581)*.
- Compares four teacher embedding families: VGGish, OpenL3, PaSST, and PANNs *(p.582)*.
- Compares multiple transfer modes: logistic regression on embeddings, classical KD, cosine-distance-difference regularization, distance-correlation regularization at final or all student feature stages, and KD plus embedding regularization *(p.583)*.
- Tests two multi-label music tasks: musical instrument classification on OpenMIC and music auto-tagging on MagnaTagATune *(p.582-p.584)*.

## Study Design
- **Type:** empirical machine-learning benchmark with ablations over teacher embeddings, student models, loss variants, and reduced training-data settings *(p.582-p.584)*.
- **Population:** OpenMIC weakly labeled 10 s audio snippets and MagnaTagATune roughly 29.1 s clips with top 50 labels *(p.582)*.
- **Intervention(s):** add teacher-embedding feature regularization to a low-complexity student model during training; teachers are not used at inference *(p.581-p.583)*.
- **Comparator(s):** student baseline without extra regularization, teacher logistic-regression transfer, and classical knowledge distillation *(p.583)*.
- **Primary endpoint(s):** mAP plus F1 for OpenMIC; mAP plus ROC-AUC for MagnaTagATune *(p.582-p.583)*.
- **Follow-up:** reduced training data at 25%, 50%, and 75% to test data-scarcity behavior *(p.584)*.

## Methodology
The student receives the original spectrogram input and is trained with a prediction loss plus a feature-space regularization loss. A pre-trained teacher embedding is extracted from the same audio and aligned in time with the student feature map. During training only, a distance measure compares the student's feature geometry to the teacher embedding geometry; during inference only the compact student bottom branch is used *(p.581)*.

## Key Equations / Statistical Models

$$
L = (1 - \lambda)L_{pred} + \lambda L_{reg}
$$

Where `L_pred` is the conventional neural-network classification loss, `L_reg` measures distance between the student feature map and the pre-trained embedding, and `lambda in [0,1]` is the weighting hyperparameter *(p.580)*.

$$
D_{ij} = |d_{cos}(l_i,l_j) - d_{cos}(v_i,v_j)|
$$

Where `l_i,l_j` are student single-time-frame features and `v_i,v_j` are pre-trained embeddings; the per-frame cosine-distance-difference loss averages `D_ij` over all pairs *(p.581)*.

$$
a_{ij}=||l_i-l_j||,\quad \bar{a}_{i.}=\frac{1}{n}\sum_{j=1}^{n}a_{ij},\quad \bar{a}_{.j}=\frac{1}{n}\sum_{i=1}^{n}a_{ij},\quad \bar{a}_{..}=\frac{1}{n^2}\sum_{i,j=1}^{n}a_{ij}
$$

Where these are pairwise student-feature distances and row/column/global means used to center the distance matrix *(p.581)*.

$$
A_{ij}=a_{ij}-\bar{a}_{i.}-\bar{a}_{.j}+\bar{a}_{..}
$$

Where `A_ij` is the centered student distance matrix; the teacher side defines `b_ij`, centered to `B_ij`, analogously from pre-trained embeddings *(p.581)*.

$$
L_{reg}=1-R_n^2(l,v)=1-\frac{V_n^2(l,v)}{\sqrt{V_n^2(l,l)V_n^2(v,v)}}
$$

Where `R_n^2` is distance correlation between student features and teacher embeddings *(p.581)*.

$$
V_n^2(l,l)=\frac{1}{n^2}\sum_{i,j=1}^{n}A_{ij}^{2},\quad V_n^2(v,v)=\frac{1}{n^2}\sum_{i,j=1}^{n}B_{ij}^{2},\quad V_n^2(l,v)=\frac{1}{n^2}\sum_{i,j=1}^{n}A_{ij}B_{ij}
$$

Where all sums are over the mini-batch. Block stochastic gradient iteration reduces distance-measure complexity from `O(n^2)` over the whole dataset to `O(mn)` with mini-batch size `m` *(p.581)*.

## Parameters

| Name | Symbol | Units | Default | Range | Page | Notes |
|------|--------|-------|---------|-------|------|-------|
| Loss weighting factor | lambda | - | selected on validation | 0-1 | 580,583 | Balances prediction loss and feature regularization. |
| OpenMIC audio snippet length | - | s | 10 | - | 582 | Weakly labeled snippets. |
| OpenMIC train observations | - | count | 12692 | - | 582 | Random 15% split from training as validation. |
| OpenMIC validation observations | - | count | 2223 | - | 582 | Used for validation. |
| OpenMIC test observations | - | count | 5085 | - | 582 | Suggested test set. |
| OpenMIC sample rate | - | Hz | 32000 | - | 582 | Resampled for consistency. |
| CP-ResNet receptive-field hyperparameter | rho | - | 7 | - | 582 | Matches best original setting. |
| OpenMIC prediction threshold | - | - | 0.4 | - | 582 | F1 threshold. |
| MagnaTagATune clip duration | - | s | 29.1 | - | 582 | Multi-label tagging dataset. |
| MagnaTagATune labels used | - | count | 50 | - | 582 | Top 50 labels. |
| MagnaTagATune training clips | - | count | 15247 | - | 582 | Split `0` and `b`. |
| MagnaTagATune validation clips | - | count | 1529 | - | 582 | Split `c`. |
| MagnaTagATune test clips | - | count | 4332 | - | 582 | Splits `e` and `f`. |
| VGGish embedding dimensionality | - | dimensions | 128 | - | 582 | PCA components quantized to 8 bit by default. |
| VGGish time resolution | - | ms | 960 | - | 582 | Also used for OpenL3 and PaSST in this paper. |
| OpenL3 embedding dimensionality | - | dimensions | 512 | - | 582 | Music subset of AudioSet, self-supervised. |
| OpenL3 time resolution | - | ms | 960 | - | 582 | Set for consistency with VGGish. |
| PaSST embedding dimensionality | - | dimensions | 768 | - | 582 | 7-layer transformer trained on AudioSet. |
| PANNs embedding dimensionality | - | dimensions | 2048 | - | 582 | CNN14 global embedding for whole clip. |
| Limited-data settings | - | percent of training data | - | 25,50,75 | 584 | Tests data scarcity. |
| Complexity input size | - | spectrogram bins | 128 x 1000 | - | 584 | Used for iterations/second measurement. |
| Complexity reference GPU | - | - | NVIDIA 2070 Super | - | 584 | Footnote for timing. |

## Effect Sizes / Key Quantitative Results

| Outcome | Measure | Value | CI | p | Population/Context | Page |
|---------|---------|-------|----|---|--------------------|------|
| OpenMIC CP-ResNet baseline | mAP/F1 | 0.819 / 0.809 | - | - | Baseline CP-ResNet from prior work | 583 |
| OpenMIC SS CP-ResNet | mAP/F1 | 0.831 / 0.822 | - | - | Shake-shake regularization prior result | 583 |
| OpenMIC best VGGish student | mAP/F1 | 0.842 / 0.828 | - | - | EAsTFinal | 583 |
| OpenMIC best OpenL3 student | mAP/F1 | 0.838 / 0.822 | - | - | EAsTCos-Diff mAP; EAsTFinal/EAsTAll F1 | 583 |
| OpenMIC best PaSST teacher LR | mAP/F1 | 0.858 / 0.837 | - | - | TeacherLR on PaSST, stronger than students | 583 |
| OpenMIC best PANNs student | mAP/F1 | 0.857 / 0.831 | - | - | EAsTKD | 583 |
| MagnaTagATune Mobile FCN baseline | mAP/AUC | 0.437 / 0.905 | - | - | Student baseline | 583 |
| MagnaTagATune best VGGish student | mAP/AUC | 0.455 / 0.912 | - | - | EAsTAll mAP; EAsTFinal AUC | 583 |
| MagnaTagATune best OpenL3 student | mAP/AUC | 0.452 / 0.911 | - | - | EAsTAll | 583 |
| MagnaTagATune best PaSST teacher LR | mAP/AUC | 0.473 / 0.917 | - | - | TeacherLR | 583 |
| MagnaTagATune best PANNs student | mAP/AUC | 0.459 / 0.912 | - | - | EAsTKD mAP; EAsTKD/TeacherLR AUC tie-ish | 583 |
| VGGish complexity | params / iterations per second | 72.1M / 172.2 | - | - | Teacher model | 584 |
| OpenL3 complexity | params / iterations per second | 4.69M / 117.9 | - | - | Teacher model | 584 |
| PaSST complexity | params / iterations per second | 86.1M / 18.7 | - | - | Teacher model | 584 |
| PANNs complexity | params / iterations per second | 79.7M / 70.6 | - | - | Teacher model | 584 |
| Mobile FCN complexity | params / iterations per second | 0.34M / 319.3 | - | - | Student model | 584 |
| CP-ResNet complexity | params / iterations per second | 5.52M / 205.3 | - | - | Student model | 584 |

## Methods & Implementation Details
- Align teacher and student temporal maps by repeating the map with fewer time frames, then compute per-frame distance and average along time *(p.581)*.
- Use dimensionality-independent distance measures so teacher and student representations need not share dimensions *(p.581)*.
- Cosine-distance-difference regularization preserves pairwise cosine distances between samples in student and teacher spaces *(p.581)*.
- Distance-correlation regularization is preferred for arbitrary dimensionality and is zero only when centered distance geometry matches; the paper assumes non-identical within-batch samples so denominators are nonzero *(p.581)*.
- OpenMIC missing labels are masked out when computing loss so unlabeled entries are not treated as negatives *(p.582-p.583)*.
- MagnaTagATune excludes tracks without positive labels and uses the top 50 labels for comparability *(p.582)*.
- PANNs provides one global clip embedding; pilot experiments found that extracting embeddings from short segments and concatenating did not improve performance *(p.582)*.
- `TeacherLR` is logistic regression on time-averaged pre-trained embeddings, representing transfer by freezing everything except a classification head *(p.583)*.
- `KD` uses soft targets generated by the logistic-regression teacher; for OpenMIC, missing labels are masked in KD *(p.583)*.
- `EAsTCos-Diff` is the Hung/Lerch cosine-distance-difference feature-space regularizer applied to only the final feature map *(p.583)*.
- `EAsTFinal` and `EAsTAll` use distance correlation either only at the final stage or at all student stages *(p.583)*.
- `EAsTKD` combines classical KD with embedding feature-space regularization at the final stage *(p.583)*.

## Figures of Interest
- **Fig. 1 (p.581):** Teacher/student training pipeline. The teacher branch emits embeddings only during training, a distance module computes `L_reg`, the student classification head computes `L_pred`, and inference uses only the student branch.
- **Fig. 2 (p.584):** Limited-training-data curves for VGGish and PaSST on OpenMIC and MagnaTagATune. Baselines degrade most when data is scarce; embedding regularization generally reduces the drop, but the best method varies by dataset and teacher.

## Results Summary
Embedding-regularized students consistently outperform non-regularized baselines across OpenMIC and MagnaTagATune. For weak teachers such as VGGish and OpenL3, feature-space regularization often beats classical KD, suggesting that soft labels from weak teachers can transfer incorrect class information while geometry regularization still provides useful structure. For strong teachers such as PaSST and PANNs, KD and EAsTKD become competitive because the teacher predictions themselves are high quality. Compact students are much faster at inference than teacher models: Mobile FCN is 0.34M parameters and 319.3 iterations/s, whereas PaSST is 86.1M parameters and 18.7 iterations/s *(p.583-p.584)*.

## Limitations
- Teacher choice matters: strong teachers may be hard for compact students to outperform, and weak teachers may produce harmful soft targets under KD *(p.583-p.584)*.
- Benefit from all-stage versus final-stage regularization is small and task dependent; the paper does not give one universally best placement *(p.583)*.
- Limited-data behavior is inconsistent across datasets: OpenMIC and MagnaTagATune differ in which method is least affected by reduced training data *(p.584)*.
- Future work is needed across more downstream tasks, more embedding families, ensembles of embeddings, different distance measures, and regularization against intermediate teacher features rather than output embeddings only *(p.584)*.

## Arguments Against Prior Work
- Fine-tuning large pre-trained models can be computationally expensive in both training and inference; freezing embeddings with a classifier head separates embedding extraction from classification but still depends on expensive embedding extraction at inference *(p.580)*.
- Classical knowledge distillation transfers logits/soft targets and can mislead students when the teacher is weak; feature-space geometry can remain useful even when teacher class predictions are not *(p.583-p.584)*.
- Prior feature-space regularization showed promise, but this paper argues for a systematic study across embedding types, transfer mechanisms, and data availability *(p.579-p.581)*.

## Design Rationale
- Use teacher embeddings only at training time so the deployed classifier keeps the compact student inference path *(p.581)*.
- Prefer distance measures independent of dimensionality because teacher embeddings and student feature maps commonly have different feature dimensions *(p.581)*.
- Validate `lambda` per EAsT system rather than fixing it globally because teacher, task, and student behavior differ *(p.583)*.
- Use final-stage regularization as the main practical target because early-stage all-feature regularization shows little consistent gain and can force low-level features to match high-level teacher embeddings *(p.583)*.

## Testable Properties
- If `lambda = 0`, training reduces to the baseline student prediction loss only *(p.580)*.
- If the distance-correlation regularization loss is zero and the paper's non-identical-samples assumption holds, the student feature map preserves the teacher embedding distance geometry up to the distance-correlation criterion *(p.581)*.
- The implementation must mask missing OpenMIC labels in both supervised loss and KD to avoid treating unknown labels as negatives *(p.582-p.583)*.
- Inference code must not call the teacher embedding extractor; only the student branch is used *(p.581)*.
- For comparable model-complexity testing, timing should use 128 x 1000 input spectrograms and report iterations/s on the same GPU class or separately normalize hardware *(p.584)*.

## Relevance to Project
For audioprint, the paper is most useful as a training recipe for learning compact semantic or robustness-aware audio embeddings that can rerank or complement exact fingerprints. It is not itself an audio fingerprinting system, but it gives a way to distill expensive AudioSet/music embeddings into a cheap local model while preserving teacher geometry and avoiding teacher inference cost.

## Open Questions
- [ ] Would distance-correlation teacher regularization improve fingerprint robustness under degradations, pitch shifts, or cover versions, not just classification labels?
- [ ] Which teacher embedding family best preserves identity-level or near-duplicate audio matching rather than semantic class similarity?
- [ ] Can final-stage regularization be combined with contrastive fingerprint losses without one loss dominating the representation?
- [ ] Is teacher-embedding geometry harmful when exact-match identity should override semantic similarity?

## Related Work Worth Reading
- Hershey et al. 2017 VGGish / CNN architectures for large-scale audio classification *(p.585)*.
- Kong et al. 2020 PANNs large-scale audio neural networks *(p.585)*.
- Koutini et al. 2022 PaSST efficient audio transformers *(p.585)*.
- Hung and Lerch 2022 feature-informed embedding space regularization *(p.586)*.
- Szekely et al. 2007 distance correlation *(p.586)*.

## Collection Cross-References

### Already in Collection
- [CNN Architectures for Large-Scale Audio Classification](../Hershey_2016_CNNArchitecturesLarge-ScaleAudio/notes.md) - cited as the VGGish/CNN AudioSet predecessor whose embeddings serve as one teacher family.
- [PANNs: Large-Scale Pretrained Audio Neural Networks for Audio Pattern Recognition](../Kong_2019_PANNsLarge-ScalePretrainedAudio/notes.md) - cited as a strong AudioSet-pretrained teacher embedding family.
- [Look, Listen, and Learn More: Design Choices for Deep Audio Embeddings](../Cramer_2019_LookListenLearnMore/notes.md) - cited through OpenL3 as a pre-trained embedding source and design reference.
- [Audio Set: An Ontology and Human-Labeled Dataset for Audio Events](../Gemmeke_2017_AudioSetOntologyHuman-labeled/notes.md) - cited as the dataset substrate behind several teacher embedding families.
- [Contrastive Learning of Musical Representations](../Spijkervet_2021_ContrastiveLearningMusicalRepresentations/notes.md) - cited as contrastive music representation learning related to feature-space regularization.

### New Leads (Not Yet in Collection)
- Koutini et al. (2022) - "Efficient training of audio transformers with patchout" - PaSST teacher details and transformer/audio patchout recipe.
- Hung and Lerch (2022) - "Feature-informed embedding space regularization for audio classification" - direct predecessor for the cosine-distance-difference regularizer.
- Hung and Lerch (2022) - "Feature-informed latent space regularization for music source separation" - related feature-space regularization in source separation.
- Szekely et al. (2007) - "Measuring and testing dependence by correlation of distances" - formal source for distance correlation.

### Cited By (in Collection)
- (none found)

### Supersedes or Recontextualizes
- This paper extends feature-informed embedding regularization from prior audio-classification/source-separation work into a broader teacher-student study over multiple embeddings, transfer mechanisms, and data-scarcity settings.

### Conceptual Links (not citation-based)
- [Transfer Learning and Bias Correction with Pre-trained Audio Embeddings](../Wang_2023_TransferLearningBiasCorrection/notes.md) - Moderate connection: both study fixed pre-trained audio embeddings for downstream music tasks, but this paper distills teacher geometry into compact students while the other removes dataset/genre bias directions from embeddings.
- [BYOL for Audio: Self-Supervised Learning for General-Purpose Audio Representation](../Niizumi_2021_BYOLAudioSelf-SupervisedLearning/notes.md) - Moderate connection: both target reusable audio representations for classification transfer; BYOL-A learns the representation self-supervised, while this paper uses pre-trained embeddings as teachers for smaller supervised students.
- [Contrastive Learning of General-Purpose Audio Representations](../Saeed_2020_ContrastiveLearningGeneral-PurposeAudio/notes.md) - Moderate connection: both are AudioSet-era representation-transfer recipes that can complement exact fingerprinting with semantic or robustness-aware embeddings.
