---
title: "PANNs: Large-Scale Pretrained Audio Neural Networks for Audio Pattern Recognition"
authors: "Qiuqiang Kong, Yin Cao, Turab Iqbal, Yuxuan Wang, Wenwu Wang, Mark D. Plumbley"
year: 2020
venue: "IEEE/ACM Transactions on Audio, Speech, and Language Processing"
doi_url: "https://doi.org/10.1109/TASLP.2020.3030497"
pages: 15
arxiv_id: "1912.10211"
---

# PANNs: Large-Scale Pretrained Audio Neural Networks for Audio Pattern Recognition

## Extraction Provenance
Read from local page images `pngs/page-000.png` through `pngs/page-014.png` on 2026-06-10. No PDF text extraction was used as the basis for these notes.

## One-Sentence Summary
PANNs trains large-scale AudioSet convolutional audio taggers, releases their pretrained weights, and shows that CNN14, ResNet38, MobileNet, one-dimensional CNN, Wavegram-CNN, and Wavegram-Logmel-CNN variants can act as transferable audio representation backbones for tagging, scene classification, music classification, and speech-emotion tasks. *(p.1-p.12)*

## Problem Addressed
Audio pattern recognition covers audio tagging, acoustic scene classification, music classification, speech emotion classification, and sound event detection, but many earlier neural systems were trained on smaller task-specific datasets and did not test whether a large AudioSet-pretrained model generalizes across tasks. *(p.1)* AudioSet provides broad supervision with 527 sound classes and over 5,000 hours of YouTube audio, but the released embeddings were not necessarily optimal for downstream recordings, so this paper trains PANNs directly on raw AudioSet waveforms and studies both accuracy and computational cost. *(p.1, p.6)*

## Key Contributions
- Trains PANNs on AudioSet using about 1.9 million downloaded audio clips and an ontology of 527 classes. *(p.2, p.6)*
- Compares a wide model family for AudioSet tagging: VGGish-like CNNs, CNN6, CNN10, CNN14, ResNet22/38/54, MobileNetV1/V2, DaiNet, LeeNet, LeeNet24, Res1dNet31/51, Wavegram-CNN, and Wavegram-Logmel-CNN. *(p.2-p.4, p.9)*
- Proposes Wavegram-CNN, a learnable waveform-to-time-frequency representation, and Wavegram-Logmel-CNN, which concatenates learned Wavegram features with log-mel features before 2D CNN processing. *(p.4)*
- Achieves AudioSet mAP 0.439 with Wavegram-Logmel-CNN, above prior DeepRes mAP 0.392 and Google's released embedding baseline mAP 0.314. *(p.1, p.6, p.9, p.12)*
- Shows transfer learning to six downstream tasks and reports state-of-the-art or near state-of-the-art results on ESC-50, MSOS, RAVDESS, DCASE 2018 Task 2, DCASE 2019 Task 1, and GTZAN. *(p.10-p.12)*
- Releases source code and pretrained models at `https://github.com/qiuqiangkong/audioset_tagging_cnn`. *(p.1)*

## Study Design
- **Type:** Algorithm/system paper with large-scale supervised pretraining, ablation studies, computational complexity analysis, and downstream transfer evaluation. *(p.1-p.12)*
- **Population:** AudioSet clips sourced from YouTube; final training set has 1,934,187 downloaded clips, including 20,550 balanced-subset clips, and evaluation has 18,887 clips. *(p.6)*
- **Intervention(s):** AudioSet-pretrained PANN backbones trained with data balancing, mixup, and SpecAugment; downstream transfer by scratch training, frozen embedding extraction, and fine-tuning. *(p.5-p.6, p.10)*
- **Comparator(s):** Google CNN embedding system, attention systems, TALNet, DeepRes, shallower/deeper CNNs, ResNets, MobileNets, one-dimensional CNNs, and downstream state-of-the-art systems for each transfer dataset. *(p.6-p.12)*
- **Primary endpoint(s):** AudioSet tagging mAP, macro AUC, and d-prime. *(p.6)*
- **Secondary endpoint(s):** Downstream classification accuracy or mAP@3, model multi-adds, parameter count, effect of data balancing, mixup, hop size, embedding dimension, sample rate, mel-bin count, amount of training data, and network architecture. *(p.7-p.12)*
- **Follow-up:** Not longitudinal; downstream tasks use cross-validation or challenge splits as appropriate. *(p.10-p.12)*

## Methodology
For log-mel systems, the pipeline converts AudioSet clips to mono, resamples to 32 kHz, pads or truncates clips to 10 seconds, computes STFT with a Hamming window of size 1024 and hop size 320 samples, applies 64 mel filter banks from 50 Hz to 14 kHz, and feeds a 1001 x 64 log-mel spectrogram into a CNN-style PANN. *(p.6)* CNN14 uses repeated 3 x 3 convolutional blocks with batch normalization and ReLU, average pooling after blocks, global pooling, a 2048-unit embedding layer, and 527 sigmoid outputs for multilabel AudioSet tagging. *(p.2, p.9)*

The AudioSet objective treats the output `f(x_n)` as K class-presence probabilities and optimizes binary cross entropy over all clips/classes. *(p.3)* Training uses approximately class-balanced mini-batches because AudioSet has a long-tailed distribution where high-frequency classes such as "Speech" have over 900,000 clips and rare classes such as "Toothbrush" have only tens of clips. *(p.5)* Data augmentation uses mixup by interpolating both inputs and targets, usually on log-mel spectrograms, and SpecAugment by masking consecutive mel-frequency bins and time regions. *(p.5)*

Wavegram-CNN processes raw waveform with 1D convolution blocks. It starts with a Conv1D layer with filter length 11 and stride 5, follows with three convolutional blocks where each block has two Conv1D layers with dilations 1 and 2, applies stride-4 downsampling after each block, and downsamples 32 kHz audio to 100 feature frames per second. The output `T x C` tensor is reshaped to `T x F x C/F`, producing a learnable time-frequency Wavegram. *(p.4)* Wavegram-Logmel-CNN concatenates the learned Wavegram and log-mel representation along the channel dimension and feeds the combined representation into CNN14-style 2D CNN layers. *(p.4)*

For downstream transfer, the paper compares three strategies: training from scratch, freezing the PANN as an embedding extractor with one or three task-specific fully connected layers, and fine-tuning all PANN parameters after replacing the final AudioSet classifier. *(p.5, p.10)* All downstream recordings are resampled to 32 kHz and converted to mono to match AudioSet pretraining. *(p.10)*

## Key Equations / Statistical Models

$$
f(x_n) \in [0,1]^K
$$

Where `x_n` is the waveform of clip `n`, `K` is the number of AudioSet sound classes, and each output component is a predicted presence probability. *(p.3)*

$$
y_n \in \{0,1\}^K
$$

Where `y_n` is the multi-hot AudioSet target vector for clip `n`. *(p.3)*

$$
l = -\sum_{n=1}^{N} \left(y_n \cdot \ln f(x_n) + (1-y_n) \cdot \ln(1-f(x_n))\right)
$$

Where `N` is the number of AudioSet training clips in the batch/dataset context, `f(x_n)` is the predicted class-probability vector, and `y_n` is the multi-hot label vector; parameters are optimized by gradient descent methods to minimize this binary cross-entropy loss. *(p.3)*

$$
x = \lambda x_1 + (1-\lambda)x_2
$$

Where `x_1` and `x_2` are two audio inputs or log-mel spectrogram inputs and `lambda` is sampled from a beta distribution for mixup. *(p.5)*

$$
y = \lambda y_1 + (1-\lambda)y_2
$$

Where `y_1` and `y_2` are the corresponding target vectors mixed with the same `lambda`. *(p.5)*

## Parameters

| Name | Symbol | Units | Default | Range | Page | Notes |
|------|--------|-------|---------|-------|------|-------|
| AudioSet classes | K | classes | 527 | - | p.1, p.6 | Multilabel output dimension. |
| Full downloaded AudioSet training clips | N | clips | 1,934,187 | - | p.6 | 94% of full training set after unavailable YouTube clips were ignored. |
| Balanced-subset downloaded clips | - | clips | 20,550 | - | p.6 | 93% of balanced training set. |
| Evaluation clips | - | clips | 18,887 | - | p.6 | Downloaded evaluation set. |
| Clip duration | - | s | 10 | - | p.6 | Clips padded with silence if shorter than 10 s. |
| Audio sample rate | - | Hz | 32,000 | 8,000-32,000 | p.6, p.8 | 32 kHz best in sample-rate sweep; 16 kHz close; 8 kHz worse. |
| STFT window size | - | samples | 1024 | - | p.6 | Hamming window. |
| STFT hop size | - | samples | 320 | 320-1000 | p.6-p.7 | 320 samples gives 10.00 ms resolution and best mAP. |
| Hop time resolution | - | ms | 10.00 | 10.00-31.25 | p.7 | Table VI. |
| Mel filter banks | - | bins | 64 | 32-128 | p.6, p.8 | 64 adopted as compute/performance tradeoff despite 128 giving slightly higher mAP. |
| Mel lower cutoff | - | Hz | 50 | - | p.6 | Removes low-frequency noise. |
| Mel upper cutoff | - | Hz | 14,000 | - | p.6 | Reduces aliasing effects. |
| Log-mel frame count | - | frames | 1001 | - | p.6 | For 10 s clip with center STFT behavior. |
| Batch size | - | clips | 32 | - | p.6 | Adam optimizer. |
| Learning rate | - | - | 0.001 | - | p.6 | Adam optimizer. |
| Training iterations | - | iterations | 600,000 | - | p.6 | About 3 days from scratch on one Tesla V100-PCIE-32GB. |
| CNN14 embedding dimension | - | dimensions | 2048 | 32-2048 | p.8 | Larger embeddings improve mAP; 2048 best in Table VII. |
| Wavegram first Conv1D filter length | - | samples | 11 | - | p.4 | Raw-waveform branch. |
| Wavegram first Conv1D stride | - | samples | 5 | - | p.4 | Reduces input length by factor 5. |
| Wavegram block downsampling stride | - | - | 4 | - | p.4 | Applied after each of three blocks. |
| Wavegram feature rate | - | frames/s | 100 | - | p.4 | From 32,000 / 5 / 4 / 4 / 4. |

## Effect Sizes / Key Quantitative Results

| Outcome | Measure | Value | CI | p | Population/Context | Page |
|---------|---------|-------|----|---|--------------------|------|
| Google CNN baseline | mAP/AUC/d-prime | 0.314 / 0.959 / 2.452 | - | - | AudioSet tagging | p.6 |
| DeepRes prior | mAP/AUC/d-prime | 0.392 / 0.971 / 2.682 | - | - | AudioSet tagging | p.6 |
| CNN14 | mAP/AUC/d-prime | 0.431 / 0.973 / 2.732 | - | - | AudioSet tagging | p.6 |
| Data balancing + mixup | mAP/AUC/d-prime | 0.431 / 0.973 / 2.732 | - | - | 1.9M clips | p.7 |
| No data balance, no mixup | mAP/AUC/d-prime | 0.375 / 0.971 / 2.690 | - | - | 1.9M clips | p.7 |
| Mixup on waveform | mAP/AUC/d-prime | 0.425 / 0.973 / 2.720 | - | - | 1.9M clips | p.7 |
| Best hop size | mAP/AUC/d-prime | 0.431 / 0.973 / 2.732 | - | - | hop 320 samples, 10 ms | p.7 |
| Best embedding dimension | mAP/AUC/d-prime | 0.431 / 0.973 / 2.732 | - | - | 2048 dims | p.8 |
| 80% training data | mAP/AUC/d-prime | 0.426 / 0.971 / 2.677 | - | - | 80% of full downloaded data | p.8 |
| 50% training data | mAP/AUC/d-prime | 0.406 / 0.964 / 2.543 | - | - | 50% of full downloaded data | p.8 |
| 128 mel bins | mAP/AUC/d-prime | 0.442 / 0.973 / 2.735 | - | - | Best mel-bin sweep | p.8 |
| CNN6 / CNN10 / CNN14 | mAP | 0.343 / 0.380 / 0.431 | - | - | AudioSet tagging | p.9 |
| ResNet38 | mAP/AUC/d-prime | 0.434 / 0.974 / 2.737 | - | - | Best ResNet family | p.9 |
| MobileNetV1 | mAP/AUC/d-prime | 0.389 / 0.970 / 2.653 | - | - | Lightweight model | p.9 |
| Res1dNet31 | mAP/AUC/d-prime | 0.365 / 0.958 / 2.444 | - | - | Best 1D CNN | p.9 |
| Wavegram-Logmel-CNN | mAP/AUC/d-prime | 0.439 / 0.973 / 2.720 | - | - | Best overall PANN | p.9 |
| CNN14 complexity | multi-adds / parameters | 42.220e9 / 80,753,615 | - | - | 10 s clip inference | p.9 |
| MobileNetV2 complexity | multi-adds / parameters | 2.810e9 / 4,075,343 | - | - | 6.7% multi-adds and 5.0% params of CNN14 | p.9-p.10 |
| Wavegram-Logmel-CNN complexity | multi-adds / parameters | 53.510e9 / 81,065,487 | - | - | Best mAP, slightly more compute than CNN14 | p.9 |
| ESC-50 fine-tune | accuracy | 0.947 | - | - | 5-fold CV; 2,000 clips | p.10 |
| DCASE 2019 Task 1 fine-tune | accuracy | 0.764 | - | - | Under state-of-the-art 0.851 | p.10 |
| DCASE 2018 Task 2 fine-tune | mAP@3 | 0.941 | - | - | Near state-of-the-art 0.954 | p.10-p.11 |
| MSOS fine-tune | accuracy | 0.960 | - | - | Above prior 0.930 | p.11 |
| GTZAN fine-tune | accuracy | 0.915 | - | - | Below prior 0.939, above scratch 0.758 | p.11 |
| RAVDESS fine-tune | accuracy | 0.721 | - | - | Above prior 0.645 | p.12 |

## Methods & Implementation Details
- Use sigmoid multilabel outputs, not softmax, for AudioSet because clips can contain multiple simultaneous sound classes. *(p.3)*
- CNN14 is a strong default backbone: repeated 3 x 3 conv blocks, batch normalization, ReLU, average pooling, global pooling, 2048-unit fully connected embedding, and a 527-way sigmoid classifier. *(p.2)*
- Global pooling combines average and max pooling outputs by summing their vectors, then adds an extra fully connected layer before task classification. *(p.2)*
- Do not split each audio clip into 1-second segments with inherited labels as in one prior system; this paper trains from entire clips to avoid potentially incorrect segment labels. *(p.2)*
- Use class-balanced sampling so mini-batches contain approximately equally sampled sound classes, mitigating AudioSet's long-tailed class counts. *(p.5)*
- Use mixup on log-mel spectrograms by default; Table V shows it outperforms no mixup and slightly outperforms waveform-domain mixup in the full-data setting. *(p.5, p.7-p.8)*
- SpecAugment frequency masking chooses `f` consecutive mel bins and a start `f0` uniformly in `[0, F-f]`; multiple masks may be applied per log-mel spectrogram, and time masking is analogous over time. *(p.5)*
- Use 64 mel bins as the practical default even though 128 bins yields mAP 0.442, because 64 bins is the selected tradeoff between performance and computation. *(p.8)*
- MobileNetV1/V2 are attractive deployment backbones when compute dominates: MobileNetV1 has only 3.614e9 multi-adds and 4,796,303 parameters; MobileNetV2 has 2.810e9 multi-adds and 4,075,343 parameters. *(p.9-p.10)*
- For new tasks, replace the AudioSet final fully connected layer with a task-specific classifier; fine-tuning usually beats scratch training, while frozen-feature transfer can win in very low-shot regimes or when the target distribution aligns well. *(p.5, p.10-p.12)*

## Figures of Interest
- **Fig. 1 (p.4):** Wavegram-Logmel-CNN architecture: raw waveform goes through Conv1D and max-pooling blocks into a Wavegram, log-mel branch goes through Conv2D, then both branches concatenate before 2D CNN layers and prediction.
- **Fig. 2 (p.5):** Transfer workflows: AudioSet pretraining, frozen embedding extraction with a new classifier, and full fine-tuning on a new task.
- **Fig. 3 (p.6):** Class-wise AP curves for common, mid-frequency, and rare AudioSet classes; AP is not simply determined by training clip count.
- **Fig. 4 (p.7):** AudioSet mAP training/evaluation curves for architecture, data balancing/augmentation, embedding size, partial data, sample rate, and mel-bin sweeps.
- **Fig. 5 (p.9-p.10):** Multi-adds versus mAP; Wavegram-Logmel-CNN is highest mAP, MobileNets are most compute-efficient.
- **Fig. 6-11 (p.10-p.12):** Few-shot transfer curves for ESC-50, DCASE 2019 Task 1, DCASE 2018 Task 2, MSOS, GTZAN, and RAVDESS.
- **Fig. 12 (p.13):** Class-wise AudioSet performance across CNN14, MobileNetV1, Wavegram-Logmel-CNN, and a prior baseline, with clip counts and label-quality markers.

## Results Summary
Wavegram-Logmel-CNN is the highest-performing AudioSet PANN at mAP 0.439, while CNN14 is the practical baseline at mAP 0.431 and ResNet38 reaches mAP 0.434. *(p.6, p.9, p.12)* The main training recipe matters: class-balanced sampling raises CNN14 full-data mAP from 0.375 to 0.416, mixup raises it further to 0.431, and log-mel mixup outperforms waveform mixup. *(p.7-p.8)* Sample rate and mel resolution matter, but tradeoffs are modest: 16 kHz gets mAP 0.427 versus 32 kHz mAP 0.431, while 128 mel bins get mAP 0.442 but the authors adopt 64 bins for compute/performance balance. *(p.8)* Transfer results are strongest when fine-tuning, with state-of-the-art results reported for ESC-50, MSOS, and RAVDESS, and competitive results for DCASE 2018 Task 2 and GTZAN. *(p.10-p.12)*

## Limitations
Some downstream tasks have distribution mismatch with AudioSet: for DCASE 2019 Task 1, fine-tuning reaches only 0.764 against state-of-the-art 0.851, and frozen feature extractors underperform scratch training, which the authors attribute to acoustic-scene recordings having a different distribution from AudioSet. *(p.10-p.11)* Wavegram-Logmel-CNN improves mAP but has higher inference multi-adds than CNN14 and far higher compute than MobileNet variants. *(p.9)* AudioSet class-wise AP varies strongly and is not always correlated with clip count or label quality, so broad pretraining does not uniformly solve all classes. *(p.7, p.13)* The paper relies on YouTube availability, and partial-data experiments show performance drops as downloaded data decreases, which affects reproducibility over time. *(p.8)*

## Arguments Against Prior Work
- Prior audio taggers often focused on one task or limited private datasets, so they did not test whether large-scale audio pretraining transfers broadly. *(p.1-p.2)*
- Released AudioSet embedding features may not be optimal representations for recordings; PANNs are trained from raw waveforms instead. *(p.1)*
- Prior one-dimensional CNNs were not designed to capture frequency information because they have no explicit frequency axis, making them weak for pitch-shifted frequency patterns. *(p.4)*
- Earlier systems that split audio clips into 1-second labeled segments may create incorrect labels, while this paper trains on whole clips. *(p.2)*
- Lightweight MobileNets reduce compute and parameters but lose mAP relative to CNN14 and Wavegram-Logmel-CNN. *(p.9-p.10)*

## Design Rationale
- Binary cross entropy with 527 sigmoid outputs matches AudioSet's multilabel nature. *(p.3)*
- Average pooling is used after convolutional blocks because prior work showed 2 x 2 average pooling outperformed 2 x 2 max pooling. *(p.2)*
- Balanced sampling directly addresses class imbalance in AudioSet and accelerates convergence. *(p.5, p.8)*
- Wavegram introduces a learnable time-frequency representation to capture frequency patterns that plain 1D CNNs miss, while Wavegram-Logmel-CNN combines learned waveform features with hand-designed log-mel information. *(p.4)*
- CNN14 is used as a transfer-learning backbone for fair comparison because it is a standard CNN with a simple architecture. *(p.6, p.10)*
- The 64-mel-bin default is chosen even though 128 bins performs slightly better because computation grows approximately linearly with mel-bin count. *(p.8)*

## Testable Properties
- A correct AudioSet reproduction of CNN14 with class balancing and log-mel mixup should reach about mAP 0.431, AUC 0.973, and d-prime 2.732. *(p.6-p.7)*
- Removing both data balancing and mixup on full AudioSet should reduce CNN14 mAP to about 0.375. *(p.7)*
- Training with 16 kHz input should remain within about 1.0% mAP of 32 kHz, but 8 kHz should drop to about 0.406 mAP. *(p.8)*
- Increasing CNN depth from 6 to 10 to 14 layers should improve mAP from 0.343 to 0.380 to 0.431 in this setup. *(p.8-p.9)*
- MobileNetV2 should require roughly 2.810e9 multi-adds and 4.075M parameters for a 10 s clip, far below CNN14's 42.220e9 multi-adds and 80.754M parameters. *(p.9)*
- Fine-tuning a PANN on ESC-50 should outperform training CNN14 from scratch, with reported accuracy 0.947 versus 0.833. *(p.10)*

## Relevance to Project
For `audioprint`, PANNs is primarily a representation-backbone paper rather than a classic fingerprinting paper. It gives concrete preprocessing defaults, pretrained model choices, and compute/performance tradeoffs for turning arbitrary audio into robust embeddings. CNN14 or MobileNet PANN embeddings can be evaluated as semantic or robustness-oriented features alongside exact landmark/fingerprint methods; Wavegram-Logmel-CNN is relevant if the project wants a learned front end that retains both waveform and log-mel structure.

## Open Questions
- [ ] Whether PANN embeddings retain enough temporal specificity for exact audio identification, or mainly support semantic tagging and coarse similarity. *(p.1-p.12)*
- [ ] Whether MobileNet PANNs are sufficient for on-device audio fingerprint prefiltering despite lower mAP. *(p.9-p.10)*
- [ ] Whether 16 kHz preprocessing is adequate for this project's target distortions, since PANNs reports only small AudioSet mAP loss relative to 32 kHz. *(p.8)*
- [ ] How PANN embeddings compare against landmark hashes under time-scale, pitch-shift, lossy codec, and short-query retrieval tests. *(p.4-p.12)*

## Related Work Worth Reading
- AudioSet ontology/dataset for broad audio pretraining. *(p.12, ref. 1)*
- Hershey et al. CNN architectures for large-scale audio classification, used as a key predecessor and baseline. *(p.12, ref. 13)* -> NOW IN COLLECTION: [CNN Architectures for Large-Scale Audio Classification](../Hershey_2016_CNNArchitecturesLarge-ScaleAudio/notes.md)
- Kong et al. weakly labelled AudioSet tagging with attention neural networks. *(p.14, ref. 20)*
- Ford et al. DeepRes for large-scale acoustic scene analysis, the prior mAP 0.392 comparator. *(p.14, ref. 48)*
- MobileNetV1/V2 if deployment compute is the dominant constraint. *(p.14, refs. 40-41)*

## Collection Cross-References

### Already in Collection
- [CNN Architectures for Large-Scale Audio Classification](../Hershey_2016_CNNArchitecturesLarge-ScaleAudio/notes.md) - cited as the key large-scale AudioSet CNN predecessor and VGGish-style baseline.

### New Leads (Not Yet in Collection)
- Kong et al. (2019) - "Weakly labelled AudioSet tagging with attention neural networks" - closely related AudioSet tagging model from the same research line.
- Ford et al. (2019) - "A deep residual network for large-scale acoustic scene analysis" - prior DeepRes mAP 0.392 AudioSet comparator.

### Now in Collection (previously listed as leads)
- [CNN Architectures for Large-Scale Audio Classification](../Hershey_2016_CNNArchitecturesLarge-ScaleAudio/notes.md) - establishes the earlier large-scale weak-label AudioSet/YouTube CNN line that PANNs extends with newer architectures, balancing, mixup, and transfer evaluation.
- [Audio Set: An Ontology and Human-Labeled Dataset for Audio Events](../Gemmeke_2017_AudioSetOntologyHuman-labeled/notes.md) - Defines the AudioSet ontology, positive-label release, label imbalance, and 0.314 / 0.959 / 2.452 baseline that PANNs uses as its core pretraining and evaluation substrate.

### Supersedes or Recontextualizes
- (none)

### Cited By (in Collection)
- [CLAP: Learning Audio Concepts From Natural Language Supervision](../Elizalde_2022_CLAPLearningAudioConcepts/notes.md) - cites PANNs as the source of the CNN14 audio encoder; CLAP reuses the AudioSet-pretrained PANN backbone and adds natural-language contrastive supervision for zero-shot audio classification.

### Conceptual Links (not citation-based)
- [Look, Listen, and Learn More: Design Choices for Deep Audio Embeddings](../Cramer_2019_LookListenLearnMore/notes.md) - Strong connection: both study AudioSet-derived pretrained audio representations for transfer; Cramer evaluates self-supervised audio-visual correspondence design choices, while PANNs trains supervised AudioSet tagging backbones and reports broader downstream transfer.
- [Neural Audio Fingerprint for High-Specific Audio Retrieval Based on Contrastive Learning](../Chang_2020_NeuralAudioFingerprintHigh-specific/notes.md) - Moderate connection: both use learned audio embeddings as alternatives or complements to handcrafted audio fingerprints, but Chang optimizes exact segment retrieval with MIPS while PANNs optimizes broad semantic audio tagging and transfer.
- [CDPAM: Contrastive Learning for Perceptual Audio Similarity](../Manocha_2021_CDPAMContrastiveLearningPerceptual/notes.md) - Moderate connection: both treat learned audio embeddings as reusable representations, but CDPAM optimizes human perceptual similarity whereas PANNs optimizes supervised AudioSet recognition and downstream classification.
