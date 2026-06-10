---
title: "Transfer Learning and Bias Correction with Pre-trained Audio Embeddings"
authors: "Changhong Wang, Gael Richard, Brian McFee"
year: 2023
venue: "ISMIR 2023"
doi_url: null
pages: 7
arxiv_id: "2307.10834"
---

# Transfer Learning and Bias Correction with Pre-trained Audio Embeddings

## Extraction Provenance
Read from local page images `pngs/page-000.png` through `pngs/page-006.png` on 2026-06-10. No PDF text extraction was used as the basis for these notes.

## One-Sentence Summary
The paper measures domain and genre bias in fixed pre-trained audio embeddings and implements post-processing projections, including LDA-derived and kernelized variants, to remove dataset- or genre-separating directions before downstream instrument recognition. *(p.1-p.6)*

## Problem Addressed
Pre-trained audio embeddings are useful when downstream MIR tasks have limited labeled data, but their learned representations can encode biases from source data or training objectives. *(p.1-p.2)* For instrument recognition, the same instrument classes in IRMAS and OpenMIC-2018 can differ by dataset identity, genre distribution, label vocabulary, and annotation policy, causing cross-domain performance drops even when within-domain performance is high. *(p.2-p.6)*

## Key Contributions
- Evaluates VGGish, OpenL3, and YAMNet embeddings for within-domain and cross-domain transfer on IRMAS and OpenMIC-2018 instrument recognition. *(p.1-p.2)*
- Shows all three embeddings perform comparably within-domain but degrade under cross-dataset transfer; YAMNet is generally strongest, OpenL3 is sensitive to distribution shift, and VGGish/OpenL3 respond differently to debiasing. *(p.2, p.5-p.6)*
- Defines a domain-sensitivity diagnostic by fitting LDA to separate dataset identity in embedding space and measuring cosine similarity between that direction and each instrument classifier direction. *(p.2-p.3)*
- Proposes post-processing bias correction that projects embeddings away from domain-separating directions without retraining the pre-trained embedding model. *(p.3)*
- Extends bias correction to multiple genre-derived directions by SVD-orthogonalizing a matrix of genre-specific separation vectors, then projecting out the resulting subspace. *(p.3-p.4)*
- Extends the projection scheme to nonlinear correction by first mapping embeddings through explicit kernel approximations, using Gaussian/RBF random Fourier features in the experiments. *(p.4)*

## Study Design
- **Type:** Empirical representation-analysis and post-processing-method paper. *(p.1-p.6)*
- **Population:** IRMAS instrument clips and OpenMIC-2018 audio clips restricted to 10 shared instrument classes: cello, clarinet, flute, guitar, organ, piano, saxophone, trumpet, violin, and voice. *(p.4)*
- **Intervention(s):** Post-processing removal of dataset and/or genre bias directions from fixed embeddings. The four strategies are LDA, mLDA, KLDA, and mKLDA. *(p.3-p.4)*
- **Comparator(s):** Original uncorrected VGGish, OpenL3, and YAMNet embeddings, plus within-domain and cross-domain train/test pairings. *(p.2, p.5)*
- **Primary endpoint(s):** Mean ROC-AUC over 10 instrument classes for within-domain and cross-domain binary instrument classifiers. *(p.2, p.5)*
- **Secondary endpoint(s):** Cosine similarity between domain-separation directions and class classifier directions; genre-count distributions by instrument and dataset. *(p.3-p.5)*
- **Follow-up:** Not longitudinal; train/test splits and cross-domain transfer experiments. *(p.4-p.5)*

## Methodology
The authors treat bias as domain sensitivity in the embedding representation rather than in the final classifier alone. For each pre-trained embedding, they compare within-domain training/testing to cross-domain training/testing between IRMAS and OpenMIC-2018. Within-domain means train and test on one dataset; cross-domain means train on one dataset and test on the other. *(p.2)*

To quantify dataset bias, they fit LDA to discriminate IRMAS from OpenMIC in each embedding space, producing a unit domain-separation direction `w`. They also train a downstream linear classifier for each instrument and extract the classifier coefficient vector `v_k`. The absolute or signed alignment between `w` and `v_k` indicates whether the instrument classifier is using a direction that also separates dataset identity. *(p.2-p.3)*

Bias correction is applied as a post-processing projection on embeddings. The basic version removes the one-dimensional dataset-separating direction. The multiple-bias version fits one LDA separation direction per aligned genre label, collects those vectors into a matrix, orthogonalizes the domain subspace with reduced SVD, then removes that subspace from every embedding. *(p.3-p.4)*

The nonlinear version maps embeddings into a higher-dimensional explicit feature space `f(x)` such that inner products approximate a kernel `k(w, v)`. The paper uses the Gaussian/RBF kernel and random Fourier features, while noting that Nystrom features in scikit-learn are a plausible alternative. Bias correction is then applied in this transformed space before fitting the downstream classifier. *(p.4)*

For experiments, the input to each classifier is the mean frame embedding of each audio example. OpenMIC follows its original train-test split with a 3:1 ratio. IRMAS receives a new partition with the same train-test ratio, class balance, and no track overlap between train and test. For distribution-shift isolation, both datasets use the same number of training samples per class, following the smaller dataset. *(p.5)*

Nonlinear experiments z-score normalize embedding features using training-set statistics, approximate kernels to a fixed dimension `D' = 4D`, and cross-validate the logistic-regression inverse regularization strength `C` on a grid from `10^-8` to `10^4`. *(p.5)*

## Key Equations / Statistical Models

$$
c_k(w, v) = \frac{\langle w, v_k \rangle}{\lVert w \rVert \times \lVert v_k \rVert}
$$

Where `w in R^D` is the dataset/domain separation direction from LDA, `v_k in R^D` is the coefficient vector of the downstream classifier for instrument class `k`, `D` is the embedding dimension, and `k = 1, 2, ..., K`. Large-magnitude `c_k` means the classifier for class `k` is sensitive to dataset identity. *(p.3)*

$$
x_P := (I - w w^T)x
$$

Where `x in R^D` is an input embedding, `w` is a unit domain-separating vector, `I` is the `D x D` identity matrix, and `x_P` is the debiased embedding passed to the downstream classifier. *(p.3)*

$$
W = U \Sigma V^T
$$

Where `W in R^{D x G}` contains `G` genre-specific domain-separating vectors, `Sigma` is a `G x G` diagonal singular-value matrix, and `U` and `V` are the left- and right-singular vectors from reduced SVD. The right singular vectors define an orthogonal basis for the domain-separating subspace. *(p.4)*

$$
x_P := (I - V V^T)x
$$

Where `V` is the orthogonal bias-subspace basis obtained from SVD and `x_P` is the embedding after removing all represented bias directions. The authors warn that `W` must be full rank enough to avoid removing too much task-relevant information. *(p.4)*

$$
\langle f(w), f(v) \rangle \approx k(w, v)
$$

Where `f: R^D -> R^{D'}` is an explicit nonlinear feature map approximating kernel `k`, implemented here with Gaussian/RBF random Fourier features. *(p.4)*

## Parameters

| Name | Symbol | Units | Default | Range | Page | Notes |
|------|--------|-------|---------|-------|------|-------|
| OpenL3 embedding dimensionality | D | dimensions | 512 | - | 1 | Self-supervised look-listen-learn embedding. |
| VGGish embedding dimensionality | D | dimensions | 128 | - | 1 | Supervised AudioSet-derived embedding. |
| YAMNet embedding dimensionality | D | dimensions | 1024 | - | 1 | Supervised AudioSet-derived embedding. |
| Number of shared instrument classes | K | classes | 10 | - | 4 | cello, clarinet, flute, guitar, organ, piano, saxophone, trumpet, violin, voice. |
| IRMAS excerpt count | - | examples | 20000 | - | 4 | 10-second excerpts, partially labeled for 20 classes. |
| IRMAS excerpt duration | - | seconds | 10 | - | 4 | Each IRMAS example is a 10-second excerpt. |
| OpenMIC clip count | - | examples | 6705 | - | 4 | 3-second clips with predominantly annotated instruments. |
| OpenMIC clip duration | - | seconds | 3 | - | 4 | OpenMIC audio clip length. |
| IRMAS genre labels used | G | genres | 4 | - | 4 | pop/rock, jazz/blue, classical, country/folk; latin/soul excluded because too few examples exist in both datasets. |
| OpenMIC original genre pool | - | genres | about 130 | - | 4 | Merged into IRMAS-compatible genre labels by name intersections. |
| OpenMIC train-test ratio | - | ratio | 3:1 | - | 5 | Original OpenMIC split followed. |
| Kernel feature expansion | D' | dimensions | 4D | - | 5 | Fixed approximate-kernel dimensionality. |
| Logistic-regression inverse regularization grid | C | dimensionless | cross-validated | 10^-8 to 10^4 | 5 | Tuned for downstream classifier. |
| Binary classifier sample counts after equalization | - | examples | variable | 177-578 | 6 | Counts for the 10 instrument classes after equalizing both datasets: 288, 221, 177, 578, 290, 551, 476, 427, 385, 358. |
| ERC grant | - | grant id | 101052978 | - | 7 | HI-Audio funding acknowledgement. |

## Effect Sizes / Key Quantitative Results

| Outcome | Measure | Value | CI | p | Population/Context | Page |
|---------|---------|-------|----|---|--------------------|------|
| VGGish original mean ROC-AUC, IR->IR | ROC-AUC % | 91.6 | - | - | Within-domain IRMAS train/test | 6 |
| VGGish original mean ROC-AUC, OP->OP | ROC-AUC % | 87.95 | - | - | Within-domain OpenMIC train/test | 6 |
| VGGish original mean ROC-AUC, OP->IR | ROC-AUC % | 82.82 | - | - | Cross-domain OpenMIC to IRMAS | 6 |
| VGGish original mean ROC-AUC, IR->OP | ROC-AUC % | 83.81 | - | - | Cross-domain IRMAS to OpenMIC | 6 |
| VGGish-LDA class-wise OP->IR boost | ROC-AUC point change | +0.12 | - | - | Class-wise linear bias correction | 6 |
| VGGish-mLDA class-wise OP->IR boost | ROC-AUC point change | +0.31 | - | - | Class-wise multiple bias correction | 6 |
| OpenL3 original mean ROC-AUC, IR->IR | ROC-AUC % | 93.26 | - | - | Within-domain IRMAS train/test | 6 |
| OpenL3 original mean ROC-AUC, OP->OP | ROC-AUC % | 87.16 | - | - | Within-domain OpenMIC train/test | 6 |
| OpenL3 original mean ROC-AUC, OP->IR | ROC-AUC % | 80.56 | - | - | Cross-domain OpenMIC to IRMAS | 6 |
| OpenL3 original mean ROC-AUC, IR->OP | ROC-AUC % | 80.13 | - | - | Cross-domain IRMAS to OpenMIC | 6 |
| OpenL3-K global IR->OP boost | ROC-AUC point change | +1.11 | - | - | Kernelized embeddings only, no projection improvement relative to K baseline separated in table | 6 |
| OpenL3-mKLDA class-wise IR->OP boost | ROC-AUC point change | +1.19 | - | - | Best listed OpenL3 class-wise cross-domain boost | 6 |
| YAMNet original mean ROC-AUC, IR->IR | ROC-AUC % | 94.65 | - | - | Within-domain IRMAS train/test | 6 |
| YAMNet original mean ROC-AUC, OP->OP | ROC-AUC % | 89.74 | - | - | Within-domain OpenMIC train/test | 6 |
| YAMNet original mean ROC-AUC, OP->IR | ROC-AUC % | 85.01 | - | - | Cross-domain OpenMIC to IRMAS | 6 |
| YAMNet original mean ROC-AUC, IR->OP | ROC-AUC % | 85.47 | - | - | Cross-domain IRMAS to OpenMIC | 6 |
| YAMNet-K / YAMNet-KLDA OP->IR boost | ROC-AUC point change | +0.86 to +0.99 | - | - | Kernelized and kernelized LDA variants | 6 |
| YAMNet-mKLDA global OP->IR boost | ROC-AUC point change | +0.71 | - | - | Nonlinear multiple bias correction | 6 |
| VGGish original domain sensitivity | mean cosine similarity | 0.024 | - | - | Dataset identity direction, top row of Fig. 3 | 5 |
| OpenL3 original domain sensitivity | mean cosine similarity | 0.018 or 0.014 | - | - | Dataset identity direction, train IRMAS/OpenMIC respectively | 5 |
| YAMNet original domain sensitivity | mean cosine similarity | 0.001 | - | - | Dataset identity direction, top row of Fig. 3 | 5 |

## Methods & Implementation Details
- Use fixed pre-trained embeddings as input; do not backpropagate through VGGish, OpenL3, or YAMNet. *(p.1-p.4)*
- Train one logistic-regression classifier per instrument class using mean frame embeddings as the clip-level representation. *(p.5)*
- Treat domain sensitivity as a representation property: an instrument classifier is suspect if its decision vector aligns with a dataset-separation vector. *(p.2-p.3)*
- For single-domain correction, fit LDA on dataset identity, normalize its direction to unit length, then project every embedding with `(I - w w^T)x`. *(p.3)*
- For multiple bias correction, fit one LDA vector per matched genre category, place vectors into `W`, reduce-SVD `W`, and project away the resulting subspace with `(I - V V^T)x`. *(p.3-p.4)*
- Verify `W` is full rank enough before applying the multi-bias projection; otherwise the projection can remove more representation capacity than intended. *(p.4)*
- For nonlinear correction, standardize training features with z-score normalization, map to random Fourier features for an RBF kernel approximation, and perform the same projection procedure in the transformed space. *(p.4-p.5)*
- Merge OpenMIC genres into the four IRMAS-aligned categories by name intersections. Example: Rock, Loud-Rock, Noise-Rock, Psych-Rock and related OpenMIC labels are mapped into pop/rock. *(p.4)*
- Reduce multiple OpenMIC genre labels to a single genre by choosing the first activation among the four considered genres, or the first original label otherwise. *(p.4)*
- Use AUC because it is invariant to class proportions and decision thresholds, allowing the analysis to focus on class-separation directions. *(p.2)*

## Figures of Interest
- **Fig. 1 (p.3):** Four ROC-AUC scatter panels compare VGGish, OpenL3, and YAMNet on within-domain and cross-domain IRMAS/OpenMIC instrument recognition. Cross-domain panels show large degradation and changed ranking across embeddings.
- **Fig. 2 (p.4):** Genre-count histograms by instrument for IRMAS and OpenMIC training data. Organ is especially distribution-shifted: IRMAS organ is concentrated in pop/rock and jazz/blue, while OpenMIC organ is more balanced but dominated by classical.
- **Fig. 3 (p.5):** Domain/classifier cosine similarities. Top row uses dataset identity; middle row uses class-wise domain directions; bottom row uses kernelized embeddings. The figure shows YAMNet is least dataset-sensitive in original space while kernelization can increase measured sensitivity.
- **Table 1 (p.6):** Mean ROC-AUC for all original and debiased variants across four train/test regimes. Improvements are generally modest and method-dependent.

## Results Summary
Within-domain results are strong for all embeddings, with loose ranking YAMNet > OpenL3 > VGGish for most instrument classes. Cross-domain transfer degrades substantially for both train/test directions, and the ranking does not persist. When testing on OpenMIC, only voice, piano, and guitar retain close within-domain performance; most other instruments drop. Organ degrades notably because the datasets contain different genre distributions and likely different instrument timbres. *(p.2-p.4)*

The domain sensitivity analysis shows YAMNet is least sensitive to simple dataset identity in original embedding space, while VGGish is most sensitive in several comparisons. However, OpenL3 can still show larger cross-domain performance drops, implying other distribution shifts beyond the measured dataset direction. *(p.5)*

Bias correction rarely harms within-domain performance when using kernelized variants and sometimes improves cross-domain performance. OpenL3 benefits most consistently from linear and nonlinear debiasing. VGGish shows little global improvement except LDA on OpenMIC-to-IRMAS; YAMNet improves mainly for OpenMIC-to-IRMAS. Class-wise correction can improve targeted classes because it estimates bias directions closer to the instrument decision boundary. *(p.5-p.6)*

## Limitations
- The correction assumes that identified subsets should be equivalent for the downstream task; if that assumption is wrong, projection can remove useful signal. *(p.6)*
- Dataset alignment is nontrivial because IRMAS annotates only predominant instruments while OpenMIC annotates all active instruments. *(p.6)*
- Genre-subspace debiasing does not solve conditional probability shift from unbalanced relationships between instrumentation and genre, such as strong organ/pop-jazz dependence in IRMAS. *(p.6)*
- Functional data is limited. After per-class equalization, some binary classifiers have fewer samples than the embedding dimensionality, especially for OpenL3 and YAMNet. *(p.6)*
- The reported improvements are modest and method-dependent rather than a universal fix. *(p.5-p.6)*

## Arguments Against Prior Work
- General transfer-learning practice assumes pre-trained embeddings can be reused across downstream tasks, but the paper argues these embeddings may encode hidden biases from source data and training objectives. *(p.1-p.2)*
- Unlike Bolukbasi-style debiasing that requires many paired examples to identify a bias subspace, this paper uses collection statistics such as dataset identity or genre labels and can be applied without paired correspondence. *(p.2)*
- Unlike adversarial domain adaptation, the method does not require retraining the initial pre-trained representation, which is usually fixed in audio transfer use cases. *(p.2-p.3)*

## Design Rationale
- Use post-processing instead of retraining so the correction can be applied to any fixed pre-trained audio embedding. *(p.2-p.3)*
- Use LDA because it gives a simple linear direction separating domains or genre-conditioned domains. *(p.2-p.4)*
- Use projection because the desired property is orthogonality between downstream classification directions and nuisance-domain directions. *(p.3)*
- Use ROC-AUC because dataset class priors and thresholds vary, while AUC isolates class ranking/separation. *(p.2)*
- Use explicit kernel approximations rather than implicit kernels so the learned projection remains an adaptable embedding transform. *(p.4)*

## Testable Properties
- A debiased embedding `x_P` produced by single-direction correction must have the removed component along unit `w`, i.e. `w^T x_P` is zero up to numerical precision. *(p.3)*
- Multiple-bias correction must verify sufficient rank in `W`; otherwise `(I - V V^T)` may remove a larger-than-necessary subspace. *(p.4)*
- For reproduced experiments, OpenMIC should use a 3:1 train/test split and IRMAS should match that ratio with class balance and no track overlap. *(p.5)*
- RBF random Fourier feature experiments should use z-score normalization from training-set statistics, `D' = 4D`, and `C` cross-validation over `10^-8` to `10^4`. *(p.5)*
- YAMNet baseline should outperform the other original embeddings in most within-domain and cross-domain mean ROC-AUC settings in Table 1. *(p.6)*

## Relevance to Project
For audioprint, this paper is most useful as a warning and a mitigation recipe for learned audio-embedding layers. If the project uses pre-trained semantic or neural embeddings for retrieval, duplicate detection, or reranking, dataset/source sensitivity can leak into similarity scores. The LDA/SVD projection method is a lightweight post-processing step to test whether embeddings become more stable across catalog sources, genres, or recording domains without retraining the embedding model.

## Open Questions
- [ ] Would a source-catalog or codec-condition bias direction in audioprint behave like the IRMAS/OpenMIC dataset direction? *(p.2-p.3)*
- [ ] Does projection away from nuisance domains hurt exact-match audio fingerprint specificity? *(p.3-p.6)*
- [ ] Can class-wise correction be adapted when audioprint has no class labels, only track identities, source collections, or distortion labels? *(p.3-p.4)*
- [ ] Are OpenL3/YAMNet/PANN-style embeddings useful enough for audioprint retrieval to justify this correction layer? *(p.5-p.6)*

## Related Work Worth Reading
- Choi et al. 2017, transfer learning for music classification and regression tasks. *(p.1, p.7)*
- Cramer et al. 2019, Look, Listen, and Learn More, audio embedding design choices. *(p.1, p.7)*
- Jansen et al. 2017, large-scale audio event discovery in YouTube videos. *(p.1, p.7)*
- Humphrey, Durand, and McFee 2018, OpenMIC-2018 instrument recognition dataset. *(p.2, p.7)*
- Bolukbasi et al. 2016, word-embedding debiasing by projecting out bias directions. *(p.2, p.7)*
- Ganin et al. 2016, domain-adversarial neural network training. *(p.2, p.7)*
- Azizadenesheli et al. 2019, domain adaptation under label shifts. *(p.6-p.7)*

## Collection Cross-References

### Already in Collection
- [Look, Listen, and Learn More: Design Choices for Deep Audio Embeddings](../Cramer_2019_LookListenLearnMore/notes.md) - cited for OpenL3 and for design choices in self-supervised deep audio embeddings.

### New Leads (Not Yet in Collection)
- Choi et al. (2017) - "Transfer learning for music classification and regression tasks" - transfer-learning baseline for music embeddings.
- Jansen et al. (2017) - "Large-scale audio event discovery in one million YouTube videos" - AudioSet-era source related to VGGish/YAMNet large-scale pretraining, distinct from the collected Jansen semantic-embedding paper.
- Humphrey, Durand, and McFee (2018) - "OpenMIC-2018: An open dataset for multiple instrument recognition" - one of the two instrument-recognition domains used in the bias experiments.
- Bolukbasi et al. (2016) - "Man is to computer programmer as woman is to homemaker? debiasing word embeddings" - projection-based embedding debiasing precedent.
- Ganin et al. (2016) - "Domain-adversarial training of neural networks" - domain-invariance precedent that Wang et al. avoid because embeddings are fixed.
- Azizzadenesheli et al. (2019) - "Regularized learning for domain adaptation under label shifts" - label-shift context for the dataset-label-vocabulary discussion.

### Supersedes or Recontextualizes
- (none)

### Cited By (in Collection)
- (none found)

### Conceptual Links (not citation-based)
- [Audio Set: An Ontology and Human-Labeled Dataset for Audio Events](../Gemmeke_2017_AudioSetOntologyHuman-labeled/notes.md) - Strong connection: VGGish and YAMNet are AudioSet-derived embeddings in Wang et al.; Audio Set explains the ontology, positive-only labeling, and long-tailed YouTube segment source that can later appear as representation bias.
- [PANNs: Large-Scale Pretrained Audio Neural Networks for Audio Pattern Recognition](../Kong_2019_PANNsLarge-ScalePretrainedAudio/notes.md) - Strong connection: PANNs shows how AudioSet-pretrained backbones transfer across audio tasks, while Wang et al. tests how such fixed pre-trained embeddings can fail under dataset and genre shift.
- [CLAP: Learning Audio Concepts From Natural Language Supervision](../Elizalde_2022_CLAPLearningAudioConcepts/notes.md) - Moderate connection: CLAP inherits an AudioSet-pretrained PANN backbone and adds text supervision; Wang et al. provides a diagnostic for whether such reused embeddings carry source-domain or label-vocabulary bias into downstream tasks.
- [Disentangled Multidimensional Metric Learning for Music Similarity](../Lee_2020_DisentangledMultidimensionalMetricLearning/notes.md) - Moderate connection: both try to separate useful musical similarity dimensions from nuisance or mixed factors, though Wang et al. removes dataset/genre directions while Lee et al. learns named similarity subspaces.
