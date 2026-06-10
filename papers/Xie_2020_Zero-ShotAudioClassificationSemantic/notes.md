---
title: "Zero-Shot Audio Classification via Semantic Embeddings"
authors: "Huang Xie; Tuomas Virtanen"
year: 2021
venue: "IEEE/ACM Transactions on Audio, Speech, and Language Processing"
doi_url: "https://doi.org/10.1109/TASLP.2021.3065234"
pages: 10
---

# Zero-Shot Audio Classification via Semantic Embeddings

## One-Sentence Summary
This paper learns a bilinear acoustic-semantic compatibility model that classifies audio into unseen sound classes by matching VGGish acoustic embeddings to semantic embeddings derived from class labels or class sentence descriptions *(p.1-p.4)*.

## Problem Addressed
Supervised audio classifiers require labeled examples for every target class, but many sound classes have no training samples and only textual side information. The paper adapts zero-shot compatibility learning to audio so a model can classify unseen sound classes using semantic embeddings from labels and descriptions *(p.1-p.2)*.

## Key Contributions
- Evaluates zero-shot audio classification on ESC-50 and a large extracted AudioSet subset rather than only small prior audio zero-shot settings *(p.2-p.5)*.
- Uses both short textual labels and longer sentence descriptions as semantic side information *(p.2-p.6)*.
- Compares Word2Vec, GloVe, and BERT embeddings, including label embeddings, sentence embeddings, and hybrid concatenations *(p.2-p.6)*.
- Trains VGGish acoustic embeddings from scratch with zero-shot class folds excluded to avoid biased evaluation from pre-training on held-out classes *(p.4-p.6)*.

## Study Design
- **Type:** empirical zero-shot audio-classification benchmark with bilinear compatibility learning *(p.1-p.4)*.
- **Population:** ESC-50, 2,000 single-label 5 s clips in 50 classes; extracted AudioSet subset with 112,774 single-label 10 s clips across 521 classes *(p.4-p.5)*.
- **Intervention(s):** acoustic-semantic projection from VGGish acoustic embeddings to label, sentence, or hybrid semantic embeddings *(p.3-p.6)*.
- **Comparator(s):** random-guess expected mAP/Top-1, semantic-embedding variants, category/random split strategies, two AudioSet data settings, and McNemar comparisons between top hybrid models *(p.7-p.9)*.
- **Primary endpoint(s):** Top-1 accuracy and mean average precision over samples *(p.7)*.
- **Follow-up:** discussion of future nonlinear projections, attention/acoustic models, fine-tuned language models, and joint acoustic/language training *(p.9-p.10)*.

## Methodology
Each sound class `y in Y` or zero-shot class `z in Z` has semantic side information `t_y` or `t_z`. An acoustic embedding module maps an audio instance `x` to `theta(x)`. A language embedding module maps class text to semantic embeddings `phi(y)` or `phi(z)`. A projection `T` maps acoustic embeddings into the semantic space. A compatibility function `F` scores projected acoustic embeddings against semantic embeddings. At test time, the predicted zero-shot class maximizes compatibility *(p.2-p.3)*.

## Key Equations / Statistical Models

$$
f(x)=\arg\max_{z\in Z}F(T(\theta(x)),\phi(z))
$$

Where `theta(x)` is an acoustic embedding, `phi(z)` is the semantic embedding for zero-shot class `z`, `T` is the acoustic-semantic projection, and `F` is the compatibility function *(p.3)*.

$$
T(\theta(x)) = W^T\theta(x)
$$

Where `W` is the projection matrix learned by the bilinear compatibility framework *(p.4)*.

$$
F(T(\theta(x)),\phi(z)) = T(\theta(x))^T\phi(z)
$$

Where dot product compatibility is used between projected acoustic embedding and semantic embedding *(p.4)*.

$$
F(T(\theta(x)),\phi(z)) = \theta(x)^T W \phi(z)
$$

Where substituting the linear projection into the dot product gives a bilinear score over acoustic and semantic embeddings *(p.4)*.

$$
f(x)=\arg\max_{z\in Z}\theta(x)^T W\phi(z)
$$

Where the test classifier chooses the zero-shot class with the maximum bilinear compatibility *(p.4)*.

$$
\beta(r_{y_n})=\sum_{i=1}^{r_{y_n}}\alpha_i
$$

Where `r_y_n` is the number of incorrect classes ranked above the true class `y_n`; `alpha_1 >= alpha_2 >= ... >= 0`, `beta(0)=0`, and the paper chooses `alpha_i=1/i` *(p.4)*.

$$
\frac{1}{N}\sum_{n=1}^{N}\frac{\beta(r_{y_n})}{r_{y_n}}\sum_{y\in Y}\max\{0,l(x_n,y_n,y)\}
$$

Where this is the weighted approximate-rank pairwise loss, with `0/0=0` when the correct class is top-ranked *(p.4)*.

$$
l(x_n,y_n,y)=\Delta(y_n,y)+F(T(\theta(x_n)),\phi(y))-F(T(\theta(x_n)),\phi(y_n))
$$

Where `Delta(y_n,y)=0` if `y_n=y` and `1` otherwise *(p.4)*.

$$
\frac{1}{N}\sum_{n=1}^{N}\frac{\beta(r_{y_n})}{r_{y_n}}\sum_{y\in Y}\max\{0,l(x_n,y_n,y)\}+\lambda ||W||^2
$$

Where `lambda` regularizes the squared Frobenius norm of `W`; `lambda` is selected from `{0,0.01,1,10}` using validation data *(p.4)*.

## Parameters

| Name | Symbol | Units | Default | Range | Page | Notes |
|------|--------|-------|---------|-------|------|-------|
| Acoustic embedding dimensionality | d_a | dimensions | 128 | - | 2-4 | VGGish final fully connected embedding. |
| Semantic embedding dimensionality | d_s | dimensions | varies | 300-1624 | 2-6 | Depends on Word2Vec/GloVe/BERT concatenation. |
| Word2Vec label embedding | WLE | dimensions | 300 | - | 3,6 | Average word embeddings for class labels. |
| GloVe label embedding | GLE | dimensions | 300 | - | 3,6 | Average word embeddings for class labels. |
| Word2Vec+GloVe label embedding | WLE+GLE | dimensions | 600 | - | 6 | Concatenation. |
| Word2Vec sentence embedding | WSE | dimensions | 300 | - | 6 | Average non-stopword embeddings in descriptions. |
| GloVe sentence embedding | GSE | dimensions | 300 | - | 6 | Average non-stopword embeddings in descriptions. |
| BERT sentence embedding | BSE | dimensions | 1024 | - | 3,6 | Pre-trained BERT with 24 layers, 1024 hidden states, 16 heads. |
| Hybrid WLE+GSE | - | dimensions | 600 | - | 6 | Label plus sentence embedding. |
| Hybrid GLE+BSE | - | dimensions | 1324 | - | 6 | Strong AudioSet hybrid. |
| Hybrid WLE+GLE+BSE | - | dimensions | 1624 | - | 6 | Full label plus BERT hybrid. |
| ESC-50 clips | - | count | 2000 | - | 4 | 50 classes, single-label, 5 s clips. |
| ESC-50 categories | - | count | 5 | - | 5 | Animal, natural, human, interior/domestic, exterior/urban. |
| ESC-50 class folds | - | count | 5 | - | 5 | Category-based or random. |
| ESC-50 classes per test fold | - | classes | 10 | - | 5 | 400 clips in test fold. |
| ESC-50 ZSL training classes | - | classes | 40 | - | 5 | 1600 clips used for compatibility training. |
| ESC-50 acoustic segments | - | count | 8000 | - | 5 | 5 segments per clip. |
| ESC-50 segment train/validation split | - | percent | 80/20 | - | 5 | 6400 train, 1600 validation. |
| AudioSet extracted subset | - | clips | 112774 | - | 5 | Single-label 10 s clips. |
| AudioSet extracted classes | - | classes | 521 | - | 5 | Built from classes with 50-1500 samples after under-sampling. |
| AudioSet fold classes | - | classes | 104 or 105 | - | 6 | Fold0-Fold3 have 104 classes; Fold4 has 105. |
| AudioSet Fold0 samples | - | clips | 23007 | - | 6 | Table III. |
| AudioSet Fold1 samples | - | clips | 22889 | - | 6 | Table III. |
| AudioSet Fold2 samples | - | clips | 22762 | - | 6 | Table III. |
| AudioSet Fold3 samples | - | clips | 22739 | - | 6 | Table III. |
| AudioSet Fold4 samples | - | clips | 21377 | - | 6 | Table III. |
| Audio sample rate | - | Hz | 16000 | - | 4 | Mono clips for VGGish. |
| Segment duration | - | ms | 960 | - | 4,6 | Non-overlapping segments. |
| STFT window | - | ms | 25 | - | 4 | Hanning window. |
| STFT hop | - | ms | 10 | - | 4 | Step size. |
| Log-mel bands | - | bands | 64 | - | 4 | Final 96 x 64 log-mel spectrogram per segment. |
| VGGish input size | - | frames x bands | 96 x 64 | - | 3-4 | Modified from original VGGish. |
| Validation regularization choices | lambda | - | - | {0,0.01,1,10} | 4 | Selected at training stage. |
| Adam learning rate | - | - | 1e-4 | - | 5-6 | Used for VGGish training. |
| AudioSet VGGish train/validation split | - | percent | 75/25 | - | 6 | Class-specific split. |

## Effect Sizes / Key Quantitative Results

| Outcome | Measure | Value | CI | p | Population/Context | Page |
|---------|---------|-------|----|---|--------------------|------|
| Random guess baseline | mAP/Top-1 | 0.29 / 0.10 | - | - | ESC-50 zero-shot experiments | 7 |
| ESC-50 category, WLE natural sounds | mAP/Top-1 | 0.52 / 0.33 | - | - | Best category-fold label result | 7 |
| ESC-50 random Fold1, GLE | mAP/Top-1 | 0.61 / 0.46 | - | - | Best random-fold result | 7 |
| ESC-50 average category strategy, WLE | mAP/Top-1 | 0.41 / 0.23 | - | - | Best category average | 7 |
| ESC-50 average random strategy, WLE+GLE | mAP/Top-1 | 0.52 / 0.33 | - | - | Best random average | 7 |
| AudioSet random guess baseline | mAP/Top-1 | 0.05 / 0.01 | - | - | 521-class extracted subset | 8 |
| AudioSet label WLE+GLE setting 2 | mAP/Top-1 | 0.19 / 0.08 | - | - | Best label result | 8 |
| AudioSet sentence GSE+BSE setting 1 | mAP/Top-1 | 0.18 / 0.08 | - | - | Best sentence mAP setting 1 | 8 |
| AudioSet hybrid GLE+GSE setting 2 | mAP/Top-1 | 0.21 / 0.11 | - | - | Best mAP hybrid in setting 2 | 8 |
| AudioSet hybrid WLE+GLE+BSE setting 1 | mAP/Top-1 | 0.20 / 0.12 | - | - | Best Top-1 in setting 1 | 8 |
| AudioSet average label embeddings | mAP/Top-1 | 0.15/0.07 and 0.16/0.07 | - | - | Settings 1 and 2 | 9 |
| AudioSet average sentence embeddings | mAP/Top-1 | 0.16/0.08 and 0.16/0.08 | - | - | Settings 1 and 2 | 9 |
| AudioSet average hybrid embeddings | mAP/Top-1 | 0.19/0.09 and 0.20/0.10 | - | - | Settings 1 and 2 | 9 |
| McNemar comparison | statistic / p | 52.05 / 5.41e-13 | - | 5.41e-13 | WLE+GLE+BSE vs GLE+BSE in AudioSet setting 1 | 9 |

## Methods & Implementation Details
- Word2Vec and GloVe label embeddings average word/phrase embeddings from textual class labels; Word2Vec is trained on Google News with 3 million case-sensitive words and phrases, and GloVe is trained on Common Crawl with 2.2 million case-sensitive English words *(p.3)*.
- BERT sentence embeddings use a pre-trained model with 24 layers, 1024 hidden states, and 16 heads, trained on Wikipedia plus BookCorpus, producing 1024-dimensional sentence embeddings *(p.3)*.
- VGGish is modified from VGGNet: input is 96 x 64 audio log-mel spectrograms, the last convolution/max-pool group is dropped, and the final fully connected layer becomes 128-wide *(p.3)*.
- To avoid zero-shot leakage, VGGish is trained from scratch and test classes are excluded from training data *(p.4)*.
- Audio clips are resampled to 16 kHz mono, split into non-overlapping 960 ms segments, converted by 25 ms Hanning-window STFT with 10 ms hop, aggregated into 64 mel bands, and represented as 96 x 64 log-mel spectrograms *(p.4)*.
- Clip-level acoustic embeddings average the 128-dimensional segment embeddings across all 960 ms segments *(p.4)*.
- ESC-50 has both category-based and random class folds; the category strategy tests transfer across high-level sound categories, while random folds tend to include semantically closer training classes *(p.5-p.7)*.
- AudioSet classes are binned by sample count and split so five folds have similar class and audio-sample counts; setting 1 trains VGGish on Fold0/Fold1, while setting 2 trains VGGish on Fold2/Fold3. ZSL training uses Fold2, validation uses Fold3, and test uses Fold4 *(p.5-p.6)*.
- Stop words are excluded when generating Word2Vec/GloVe sentence embeddings from AudioSet descriptions *(p.6)*.

## Figures of Interest
- **Fig. 1 (p.3):** Training/testing pipeline. Training uses audio samples with labels, semantic embeddings for training classes, acoustic-semantic projection, compatibility function, and objective function; testing uses dashed path to classify an unseen audio instance into the zero-shot class with maximum compatibility.
- **Fig. 2 (p.6):** AudioSet subset distribution by class sample-count bins, showing both number of sound classes and total samples per bin before class-fold construction.

## Results Summary
ESC-50 results beat random guess in both category and random folds, but random folds are much better because training classes are more semantically related to test classes. WLE reaches the best category average at 0.41 mAP / 0.23 Top-1, while WLE+GLE reaches the best random average at 0.52 / 0.33. AudioSet results are above the 0.05 / 0.01 random baseline but remain low in absolute terms. Concatenating label embeddings improves WLE/GLE, concatenating sentence embeddings improves individual sentence embeddings, and hybrid label+sentence embeddings perform best on average. McNemar's test finds a statistically significant difference between WLE+GLE+BSE and GLE+BSE in setting 1 *(p.7-p.9)*.

## Limitations
- Zero-shot audio lags computer vision partly because image zero-shot work uses larger class sets, visual class hierarchies/attributes, and mostly static visual objects, while audio classes can be mixtures and time-varying activities *(p.9)*.
- Performance depends strongly on whether training classes are semantically close to test classes; random splits outperform category-separated splits *(p.7-p.9)*.
- Absolute AudioSet performance remains modest even though above random guess *(p.8-p.9)*.
- The projection is linear; the authors suggest nonlinear projections, advanced acoustic models, attention, fine-tuned language models, and joint acoustic/language model training as future work *(p.9-p.10)*.

## Arguments Against Prior Work
- Earlier audio zero-shot studies used small datasets with only 2-10 zero-shot classes, limiting evaluation quality *(p.2)*.
- Prior studies often used only short labels of 1-3 words; longer sentence descriptions can convey richer semantic information *(p.2)*.
- Prior use of pre-trained acoustic embedding models can leak information about zero-shot classes if those classes are included in acoustic pre-training data; this paper trains VGGish from scratch and excludes test classes *(p.2,p.4)*.

## Design Rationale
- Use a bilinear compatibility model because it directly connects intermediate acoustic and semantic representations and has a clear WARP-style ranking objective *(p.2-p.4)*.
- Train VGGish from scratch to avoid biased zero-shot evaluation from pre-trained models that may already encode target classes *(p.4)*.
- Use both labels and descriptions because labels are concise and descriptions provide richer semantics; hybrid embeddings combine both *(p.5-p.9)*.
- Use mAP as a primary metric because it is inversely proportional to the ranks of correct classes and reaches 1.0 when all correct classes are top-ranked *(p.7)*.

## Testable Properties
- The classifier must choose the zero-shot class with maximum `theta(x)^T W phi(z)` at inference *(p.4)*.
- `lambda` selection must be restricted to `{0,0.01,1,10}` if reproducing the paper's validation protocol *(p.4)*.
- No zero-shot test classes may be included in VGGish training data *(p.4-p.6)*.
- ESC-50 reproduction must use five class folds, 40 training classes and 10 zero-shot test classes per fold, with 400 test clips in the held-out fold *(p.5)*.
- AudioSet reproduction must use 521 classes, Fold4 as ZSL test, Fold2 as ZSL training, and Fold3 as ZSL validation under the paper's Table IV protocol *(p.6)*.
- Hybrid embeddings should average better than label-only or sentence-only embeddings on AudioSet if the implementation matches the paper *(p.8-p.9)*.

## Relevance to Project
For audioprint, this paper is not an exact fingerprinting method, but it is directly relevant to semantic reranking and zero-shot labeling around an audio fingerprint index. It provides a concrete way to map audio embeddings into text-derived class spaces, useful for browsing unknown audio, assigning semantic tags, or deciding when exact fingerprint search should fall back to semantic retrieval.

## Open Questions
- [ ] Can the bilinear compatibility layer operate on fingerprints or fingerprint-derived embeddings rather than VGGish features?
- [ ] Would contrastive or metric-learning acoustic embeddings outperform VGGish in this zero-shot setup for music/audio catalogs?
- [ ] How much does zero-shot semantic similarity conflict with exact recording identity in a fingerprinting system?
- [ ] Can sentence descriptions from AudioSet ontology labels improve retrieval explanations for unmatched audio queries?

## Related Work Worth Reading
- Hershey et al. 2017 VGGish / CNN architectures for large-scale audio classification *(p.10)*.
- Gemmeke et al. 2017 AudioSet ontology and dataset *(p.10)*.
- Xie and Virtanen 2019 workshop predecessor on label embeddings *(p.10)*.
- Weston et al. 2011 WSABIE and weighted approximate-rank pairwise loss *(p.10)*.
- Palatucci et al. 2009 semantic output codes for zero-shot learning *(p.10)*.

## Collection Cross-References

### Already in Collection
- [CNN Architectures for Large-Scale Audio Classification](../Hershey_2016_CNNArchitecturesLarge-ScaleAudio/notes.md) - cited as the VGGish/CNN architecture source used for acoustic embeddings.
- [Audio Set: An Ontology and Human-Labeled Dataset for Audio Events](../Gemmeke_2017_AudioSetOntologyHuman-labeled/notes.md) - cited as the large-scale dataset and class ontology from which the paper extracts 521 single-label classes.

### New Leads (Not Yet in Collection)
- Xie and Virtanen (2019) - "Zero-Shot Audio Classification Based on Class Label Embeddings" - direct workshop predecessor using class label embeddings.
- Weston et al. (2011) - "WSABIE: Scaling Up to Large Vocabulary Image Annotation" - source of the WARP-style ranking objective.
- Palatucci et al. (2009) - "Zero-Shot Learning with Semantic Output Codes" - early semantic-output-code zero-shot learning reference.

### Cited By (in Collection)
- [AudioCLIP: Extending CLIP to Image, Text and Audio](../Guzhov_2021_AudioCLIPExtendingCLIPImage/notes.md) - cites this paper as a semantic-embedding zero-shot audio-classification baseline.

### Supersedes or Recontextualizes
- This paper extends the authors' 2019 label-embedding workshop method by adding sentence descriptions, BERT/GloVe/Word2Vec combinations, a larger AudioSet evaluation, and a leakage-aware VGGish training protocol.

### Conceptual Links (not citation-based)
- [CLAP: Learning Audio Concepts From Natural Language Supervision](../Elizalde_2022_CLAPLearningAudioConcepts/notes.md) - Strong connection: both connect audio to natural language for zero-shot audio classification, but this paper learns a bilinear projection from fixed VGGish to text embeddings while CLAP learns a contrastive audio-text embedding space directly.
- [AudioCLIP: Extending CLIP to Image, Text and Audio](../Guzhov_2021_AudioCLIPExtendingCLIPImage/notes.md) - Strong connection: AudioCLIP is a later multimodal contrastive alternative to this paper's bilinear acoustic-semantic compatibility framework.
- [Large-Scale Contrastive Language-Audio Pretraining with Feature Fusion and Keyword-to-Caption Augmentation](../Wu_2022_Large-scaleContrastiveLanguage-AudioPretraining/notes.md) - Moderate connection: both use language supervision for zero-shot audio tasks, but LAION-Audio scales the audio-text corpus and uses contrastive pretraining rather than class-description compatibility.
- [Audio Set: An Ontology and Human-Labeled Dataset for Audio Events](../Gemmeke_2017_AudioSetOntologyHuman-labeled/notes.md) - Strong connection: the paper's large-scale zero-shot split depends on AudioSet class definitions and sentence descriptions as semantic side information.
