---
title: "Look, Listen, and Learn More: Design Choices for Deep Audio Embeddings"
authors: "Jason Cramer, Ho-Hsiang Wu, Justin Salamon, Juan Pablo Bello"
year: 2019
venue: "ICASSP 2019 - IEEE International Conference on Acoustics, Speech and Signal Processing"
doi_url: "https://doi.org/10.1109/ICASSP.2019.8682475"
pages: 5
note: "Page images read from the author-hosted PDF; Cramer page images were regenerated with white background alpha removal after the first render produced unreadable transparency."
---

# Look, Listen, and Learn More: Design Choices for Deep Audio Embeddings

## One-Sentence Summary
This paper studies which L3-Net audio-embedding design choices matter for downstream environmental sound classification, finding that Mel input representation and sufficient pretraining data matter more than matching the pretraining audio domain to the downstream task. *(p.1-p.4)*

## Problem Addressed
Deep audio classifiers often lack enough labeled task-specific data, so embeddings learned from large unlabeled or weakly labeled collections are attractive. L3-Net uses self-supervised audio-visual correspondence rather than labels, but prior work left important design choices unexplained, including input representation, pretraining domain, and amount of pretraining data. *(p.1)*

## Key Contributions
- Systematically evaluates L3-Net input representation: original linear-frequency log-magnitude spectrograms versus 128- and 256-bin Mel spectrograms. *(p.2-p.3)*
- Compares AudioSet music versus environmental subsets for embedding pretraining and tests whether domain match improves downstream classification. *(p.2-p.3)*
- Measures effect of pretraining data amount using checkpoints every 2.6M samples. *(p.3-p.4)*
- Compares the best L3-Net variants against VGGish and SoundNet on UrbanSound8K, ESC-50, and DCASE 2013 SCD. *(p.3-p.4)*
- Releases code and pretrained models for the studied L3-Net variants. *(p.4)*

## Study Design
- **Type:** Two-stage computational experiment: self-supervised embedding pretraining followed by downstream supervised environmental sound classification. *(p.2)*
- **Population:** AudioSet videos for embedding training; UrbanSound8K, ESC-50, and DCASE 2013 scene classification for downstream evaluation. *(p.2-p.3)*
- **Intervention(s):** Change L3-Net input representation, AudioSet pretraining subset, pretraining data amount, and embedding type. *(p.2-p.4)*
- **Comparator(s):** Original L3-Net linear spectrograms, VGGish, SoundNet, and alternate L3-Net training subsets/checkpoints. *(p.2-p.4)*
- **Primary endpoint(s):** Downstream classification accuracy on UrbanSound8K, ESC-50, and DCASE 2013 SCD. *(p.3-p.4)*
- **Secondary endpoint(s):** Audio-visual correspondence accuracy, parameter count, amount of unlabeled data required, and statistical significance via Wilcoxon signed-rank test. *(p.2-p.4)*

## Methodology
The L3-Net model trains an audio subnetwork and video subnetwork to decide whether a 1-second audio segment and a video frame correspond. Matched and mismatched pairs are generated automatically from the same video or from different videos, so no manual labels are required. After pretraining, the audio embedding comes from the final output layer of the audio subnetwork after replacing the nonlinearity with max-pooling and flattening to 6144 dimensions. Downstream classifiers use these embeddings as features. *(p.1-p.2)*

## Key Equations / Statistical Models

$$
embedding = flatten(maxpool(audio\_subnetwork(audio\_frame)))
$$
Where the paper describes replacing the final output layer nonlinearity with max-pooling and flattening to obtain a 6144-dimensional audio embedding. *(p.2)*

$$
clip\_class = \arg\max_c \sum_{w \in windows(clip)} P(c \mid embedding(w))
$$
Where test clips are segmented into overlapping 1-second windows, an MLP predicts class likelihoods for each window, likelihoods are summed over windows, and the highest total likelihood is selected. *(p.3)*

## Parameters

| Name | Symbol | Units | Default | Range | Page | Notes |
|------|--------|-------|---------|-------|------|-------|
| AudioSet video length | - | seconds | 10 | - | p.2 | Each source video is 10 seconds. |
| Video frame rate | - | fps | 30 | - | p.2 | Downloaded h.264 encoded video. |
| Audio sample rate | - | kHz | 48 | - | p.2 | FLAC audio file. |
| AudioSet acquired videos | - | videos | ~2,000,000 | - | p.2 | Obtained from AudioSet. |
| Music subset size | - | videos | 296,000 | - | p.2 | AudioSet music subset. |
| Environmental subset size | - | videos | 195,000 | - | p.2 | AudioSet environmental subset. |
| Train split | - | percent | 80 | - | p.2 | For embedding pretraining. |
| Validation split | - | percent | 10 | - | p.2 | For embedding pretraining. |
| Test split | - | percent | 10 | - | p.2 | For embedding pretraining. |
| Image patch size | - | pixels | 224x224 | - | p.2 | Sampled following Arandjelovic and Zisserman. |
| Audio clip duration | - | seconds | 1 | - | p.2 | L3-Net audio sample and downstream window. |
| Training samples | - | samples | 60,000,000 | - | p.2 | Generated for embedding training. |
| Validation samples | - | samples | 10,000,000 | - | p.2 | Generated for embedding validation. |
| Test samples | - | samples | 10,000,000 | - | p.2 | Generated for embedding AVC testing. |
| Epoch count | - | epochs | 300 | - | p.2 | Embedding model training. |
| Batches per epoch | - | batches | 4096 | - | p.2 | Batch size 64. |
| Batch size | - | samples | 64 | - | p.2 | Embedding model training. |
| Effective samples seen | - | samples | 78,600,000 | - | p.2 | 300 epochs x 4096 x 64. |
| Learning rate | - | - | 1e-5 | - | p.2 | Adam optimizer. |
| Weight decay | - | - | 1e-5 | - | p.2 | L2 regularization. |
| Adam beta1 | beta1 | - | 0.9 | - | p.2 | Adam parameter. |
| Adam beta2 | beta2 | - | 0.999 | - | p.2 | Adam parameter. |
| Mel bands | - | bands | 128 or 256 | 128-256 | p.2-p.3 | Mel spectrogram variants M128 and M256. |
| Linear spectrogram bins | - | bins | 257 | - | p.3 | Original L3-Net representation. |
| Embedding dimension | - | dimensions | 6144 | - | p.2 | Max-pooling/flattened audio subnetwork output. |
| Downstream MLP hidden layers | - | layers | 2 | - | p.3 | Fully connected hidden layers. |
| Downstream MLP hidden width | - | units | 512 and 128 | - | p.3 | First and second hidden layer sizes. |
| Test window duration | - | seconds | 1 | - | p.3 | Audio segmented at test time. |
| Test window hop | - | seconds | 0.1 | - | p.3 | Overlapping windows. |
| Validation holdout | - | percent | 10 | - | p.3 | Downstream training data used for validation. |
| Early stopping patience | - | epochs | 20 | - | p.3 | MLP training. |
| Max MLP epochs | - | epochs | 500 | - | p.3 | Downstream classifier training. |
| Hyperparameter learning rates | - | - | tuned | 1e-5-1e-3 | p.3 | Initial LR candidates for downstream MLP. |
| Hyperparameter weight decay | - | - | tuned | 1e-5-1e-3 | p.3 | Weight decay candidates for downstream MLP. |
| Checkpoint spacing | - | samples | 2,600,000 | - | p.3 | Used for training-data amount analysis. |
| Suggested minimum pretraining data | - | samples | 40,000,000 | >=40,000,000 | p.3-p.4 | Less than 40M gives suboptimal embeddings. |

## Effect Sizes / Key Quantitative Results

| Outcome | Measure | Value | CI | p | Population/Context | Page |
|---------|---------|-------|----|---|--------------------|------|
| Music-trained M256 on music AVC | accuracy | 77.04% | - | - | AudioSet AVC test | p.4 |
| Music-trained M256 on environmental AVC | accuracy | 64.82% | - | - | AudioSet AVC test | p.4 |
| Environmental-trained M256 on music AVC | accuracy | 62.93% | - | - | AudioSet AVC test | p.4 |
| Environmental-trained M256 on environmental AVC | accuracy | 78.08% | - | - | AudioSet AVC test | p.4 |
| L3-Net M256/Env on UrbanSound8K | accuracy | 79.34% | - | - | Best L3-Net variant for UrbanSound8K | p.4 |
| VGGish on UrbanSound8K | accuracy | 73.43% | - | - | Comparator | p.4 |
| SoundNet on UrbanSound8K | accuracy | 68.80% | - | - | Comparator | p.4 |
| L3-Net M256/Mus on ESC-50 | accuracy | 79.82% | - | - | Best L3-Net variant for ESC-50 | p.4 |
| VGGish on ESC-50 | accuracy | 73.54% | - | - | Comparator | p.4 |
| SoundNet on ESC-50 | accuracy | 47.66% | - | - | Comparator | p.4 |
| L3-Net M256/Mus on DCASE 2013 SCD | accuracy | 97% | - | - | Best L3-Net variant for DCASE | p.4 |
| VGGish on DCASE 2013 SCD | accuracy | 93% | - | - | Comparator | p.4 |
| SoundNet on DCASE 2013 SCD | accuracy | 76% | - | - | Comparator | p.4 |
| UrbanSound8K improvement over VGGish | points | 4.85 | - | significant | L3-Net vs VGGish | p.4 |
| ESC-50 improvement over VGGish | points | 6.28 | - | significant | L3-Net vs VGGish | p.4 |
| UrbanSound8K improvement over SoundNet | points | 9.48 | - | significant | L3-Net vs SoundNet | p.4 |
| ESC-50 improvement over SoundNet | points | 32.16 | - | significant | L3-Net vs SoundNet | p.4 |

## Methods & Implementation Details
- L3-Net has three parts: vision subnetwork, audio subnetwork, and fusion layers that classify whether the image and audio correspond. *(p.2)*
- Matched pairs come from the same video and overlap in time; mismatched pairs come from different videos. *(p.2)*
- The audio and vision subnetworks use four blocks of convolutional and max-pooling layers; outputs are flattened, concatenated, and passed to fully connected fusion layers. *(p.2)*
- The embedding is obtained from the audio subnetwork only; it does not require video at downstream inference time. *(p.2)*
- The authors compare linear log-magnitude spectrograms to Mel log-magnitude spectrograms because Mel bands should capture perceptually relevant information efficiently and make pitch shifts appear more like vertical translations for convolutional filters. *(p.2)*
- AudioSet labels are used only to construct music and environmental subsets, not as direct supervision for AVC pair labels. *(p.2)*
- Spectrogram computation uses TensorFlow on GPU through Kapre; HTK Mel spectrograms are computed with either 128 or 256 Mel bands. *(p.2)*
- Downstream classification uses predefined cross-validation splits, 10% training holdout for validation, class-stratified validation, standardized embeddings, and independently averaged results across unrelated design variations. *(p.3)*
- The downstream MLP predicts one 1-second embedding frame; at test time clip-level likelihoods are accumulated across overlapping windows. *(p.3)*
- Statistical significance is tested with the Wilcoxon signed-rank test with `p < 0.05`. *(p.3)*
- Datasets: UrbanSound8K has 8732 clips up to 4 seconds across 10 urban sound categories and 10 folds; ESC-50 has 2000 five-second clips across 50 categories and 5 folds; DCASE 2013 SCD has 200 thirty-second clips across 10 scenes with train/test split. *(p.3)*

## Figures of Interest
- **Fig. 1 (p.2):** High-level L3-Net AVC architecture: video subnetwork, audio subnetwork, fusion layers, binary correspondence classifier, and loss.
- **Fig. 2 (p.3):** Classification accuracy by input representation across UrbanSound8K, ESC-50, and DCASE; Mel spectrograms outperform linear spectrograms, with 256 bands strongest overall.
- **Fig. 3 (p.3):** Classification accuracy by embedding training subset; domain match does not help downstream classification.
- **Fig. 4 (p.4):** Classification accuracy versus amount of pretraining data; improvements show diminishing returns and suggest at least 40M samples for L3-Net.
- **Fig. 5 (p.4):** L3-Net compared against SoundNet and VGGish; L3-Net outperforms both on all three downstream datasets.

## Results Summary
Mel spectrograms beat linear spectrograms across all downstream datasets, with the 256-band variant best and significantly better than linear on UrbanSound8K and ESC-50. Pretraining on a matching AudioSet subset improves AVC accuracy, but matching the pretraining audio content to the downstream task does not improve downstream classification and can slightly hurt ESC-50. Pretraining data volume has the largest effect: UrbanSound8K improvements diminish after about 13M samples around 77%, ESC-50 after about 40M samples around 79%, and the authors recommend at least 40M samples. Best L3-Net variants outperform VGGish and SoundNet while using far fewer parameters and substantially less data than VGGish. *(p.3-p.4)*

## Limitations
The paper does not give confidence intervals, and many plotted accuracies are visible only as boxplots rather than explicit tables. The DCASE dataset is small enough that embeddings perform comparably and near-perfectly, limiting sensitivity. The authors also note a minor Kapre normalization bug in their experiment version, though they report it had no significant effect and fixed it in released embeddings. *(p.2-p.4)*

## Arguments Against Prior Work
- Prior L3-Net work left design choices under-characterized, including representation, pretraining data domain, and training data amount. *(p.1)*
- VGGish relies on YouTube-8M labels and has far more parameters than L3-Net; L3-Net is label-free and smaller. *(p.1, p.4)*
- SoundNet is substantially weaker than the studied L3-Net variants on all three downstream environmental-sound tasks. *(p.4)*

## Design Rationale
- Use Mel spectrograms because they match audio-convnet practice, are more efficient than linear frequency bins, and make harmonic pitch shifts more convolution-friendly. *(p.2)*
- Use AVC as self-supervision because matched/mismatched audio-video pairs are generated automatically and avoid costly manual labels. *(p.1-p.2)*
- Test music versus environmental pretraining because original L3-Net used Flickr videos and an AudioSet subset; labels make the content distribution explicit. *(p.2)*
- Evaluate data amount because the original 60M-sample training regime is expensive, so a compute/performance tradeoff matters for deployable embeddings. *(p.2-p.4)*

## Testable Properties
- The 256-band Mel L3-Net variant should outperform the original 257-bin linear spectrogram variant on UrbanSound8K and ESC-50. *(p.3)*
- Matching the pretraining subset to the downstream task should not reliably improve downstream classification accuracy. *(p.3)*
- Training with less than 40M samples should produce suboptimal embeddings for general downstream use. *(p.3-p.4)*
- Best L3-Net variants should beat VGGish and SoundNet on UrbanSound8K, ESC-50, and DCASE 2013 SCD. *(p.4)*
- Downstream inference should aggregate MLP likelihoods across overlapping 1-second windows with 0.1-second hop. *(p.3)*

## Relevance to Project
This paper is relevant to audioprint as a learned audio-embedding baseline rather than a direct hash fingerprint. It gives concrete preprocessing, embedding, and evaluation choices for feature extractors that could complement exact fingerprint matching with semantic or perceptual similarity.

## Open Questions
- [ ] How stable are L3-Net embeddings for exact audio identification rather than environmental class transfer? *(p.1-p.4)*
- [ ] Would modern contrastive or masked-audio self-supervision dominate AVC for audioprint-style retrieval? *(p.1-p.4)*
- [ ] Can the 6144-dimensional embedding be compressed enough for large-scale lookup while preserving downstream or retrieval performance? *(p.2)*
- [ ] How much do the results depend on the specific AudioSet subset construction and the fixed 1-second segment length? *(p.2-p.3)*

## Related Work Worth Reading
- Arandjelovic and Zisserman 2017 for original L3-Net audio-visual correspondence. *(p.1-p.2, p.5)*
- Hershey et al. 2017 for CNN architectures and large-scale AudioSet classification used by VGGish. *(p.1, p.5)* -> NOW IN COLLECTION: [CNN Architectures for Large-Scale Audio Classification](../Hershey_2016_CNNArchitecturesLarge-ScaleAudio/notes.md)
- Aytar, Vondrick, and Torralba 2016 for SoundNet unlabeled-video audio representations. *(p.1, p.5)*
- Salamon and Bello 2017 for deep CNN data augmentation on environmental sound classification. *(p.5)*
- Piczak 2015 for ESC-50 and environmental sound classification baselines. *(p.3, p.5)* -> NOW IN COLLECTION: [ESC: Dataset for Environmental Sound Classification](../Piczak_2015_ESCDatasetEnvironmentalSound/notes.md)

## Collection Cross-References

### Already in Collection
- [CNN Architectures for Large-Scale Audio Classification](../Hershey_2016_CNNArchitecturesLarge-ScaleAudio/notes.md) - cited as the large-scale AudioSet CNN/VGGish predecessor that Cramer compares against.
- [Unsupervised Learning of Semantic Audio Representations](../Jansen_2017_UnsupervisedLearningSemanticAudio/notes.md) - cited as an unsupervised semantic audio representation baseline alongside other AudioSet-era embedding work.

### New Leads (Not Yet in Collection)
- Arandjelovic and Zisserman (2017) - "Look, listen and learn" - original L3-Net audio-visual correspondence embedding method.
- Arandjelovic and Zisserman (2018) - "Objects that sound" - follow-up AVC/object-sound representation work.
- Aytar, Vondrick, and Torralba (2016) - "SoundNet: Learning sound representations from unlabeled video" - unlabeled-video audio representation baseline.
- Salamon and Bello (2017) - "Deep convolutional neural networks and data augmentation for environmental sound classification" - environmental sound CNN and augmentation baseline.

### Now in Collection (previously listed as leads)
- [CNN Architectures for Large-Scale Audio Classification](../Hershey_2016_CNNArchitecturesLarge-ScaleAudio/notes.md) - VGGish/CNN architecture predecessor showing image CNN families can be adapted to weakly labeled log-mel audio classification at YouTube-100M scale.
- [Audio Set: An Ontology and Human-Labeled Dataset for Audio Events](../Gemmeke_2017_AudioSetOntologyHuman-labeled/notes.md) - Defines the 632-class ontology and 1.79M-segment YouTube corpus that Cramer uses for AudioSet music/environment subset construction and embedding pretraining context.
- [ESC: Dataset for Environmental Sound Classification](../Piczak_2015_ESCDatasetEnvironmentalSound/notes.md) - Defines the ESC-50 benchmark that Cramer uses for downstream environmental-sound transfer evaluation, including the 2,000 five-second clips, 50 classes, and 5-fold setup.

### Supersedes or Recontextualizes
- (none)

### Cited By (in Collection)
- [BYOL for Audio: Self-Supervised Learning for General-Purpose Audio Representation](../Niizumi_2021_BYOLAudioSelf-SupervisedLearning/notes.md) - cites this paper as the OpenL3 audio-visual embedding reference baseline in its downstream comparison.

### Conceptual Links (not citation-based)
- [PANNs: Large-Scale Pretrained Audio Neural Networks for Audio Pattern Recognition](../Kong_2019_PANNsLarge-ScalePretrainedAudio/notes.md) - strong connection: both study large-scale AudioSet-derived pretrained audio representations for transfer, but Cramer focuses on self-supervised AVC L3-Net design choices while PANNs trains supervised AudioSet tagging backbones and reports broad audio-pattern transfer.
- [ESC: Dataset for Environmental Sound Classification](../Piczak_2015_ESCDatasetEnvironmentalSound/notes.md) - moderate benchmark connection: Cramer uses ESC-50 to evaluate whether learned L3-Net embeddings outperform classical and VGGish/SoundNet baselines on Piczak's environmental-sound classes.
- [Neural Audio Fingerprint for High-Specific Audio Retrieval Based on Contrastive Learning](../Chang_2020_NeuralAudioFingerprintHigh-specific/notes.md) - moderate connection: both use learned audio features as an alternative to handcrafted fingerprints, but Cramer optimizes transferable semantic/environmental embeddings and Chang optimizes exact high-specific segment retrieval.
- [CDPAM: Contrastive Learning for Perceptual Audio Similarity](../Manocha_2021_CDPAMContrastiveLearningPerceptual/notes.md) - moderate connection: both rely on learned audio embeddings beyond exact hashes, but Cramer evaluates self-supervised AVC transfer for classification while CDPAM learns perceptual similarity with contrastive and triplet objectives.
