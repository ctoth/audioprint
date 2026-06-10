---
title: "CNN Architectures for Large-Scale Audio Classification"
authors: "Shawn Hershey, Sourish Chaudhuri, Daniel P. W. Ellis, Jort F. Gemmeke, Aren Jansen, R. Channing Moore, Manoj Plakal, Devin Platt, Rif A. Saurous, Bryan Seybold, Malcolm Slaney, Ron J. Weiss, Kevin Wilson"
year: 2017
venue: "IEEE ICASSP 2017"
doi_url: "https://doi.org/10.1109/ICASSP.2017.7952132"
pages: 5
---

# CNN Architectures for Large-Scale Audio Classification

## One-Sentence Summary
This paper adapts large image CNN families to log-mel audio patches, trains them at YouTube-100M scale, and shows that ResNet/Inception-style audio classifiers and their embeddings outperform simple fully connected baselines for large-vocabulary soundtrack classification and AudioSet transfer. *(p.1-p.4)*

## Problem Addressed
The paper asks whether large-capacity CNN image architectures can scale to weakly labeled audio classification, how performance changes with label-set size and training-set size, and whether the learned representations transfer to acoustic event detection. The labels are video-level and weak for frame-level audio because the presence, timing, and acoustic relevance of labels vary widely across videos. *(p.1-p.2)*

## Key Contributions
- Compares fully connected DNN, AlexNet, VGG, Inception V3, and ResNet-50 variants on the same large weakly labeled YouTube-100M audio task. *(p.1-p.3)*
- Defines a concrete log-mel patch pipeline: 960 ms non-overlapping frames, 25 ms windows, 10 ms hop, 64 mel bins, and 96 x 64 input patches. *(p.2)*
- Shows CNN architectures beat the fully connected baseline, with Inception V3 best at equal 5M-step comparison and longer ResNet-50 training best overall. *(p.3)*
- Shows label vocabulary breadth helps modestly and training-set size helps until roughly 700K-70M videos, with 70K and 23K substantially worse. *(p.3-p.4)*
- Demonstrates transfer to AudioSet AED: ResNet embeddings greatly outperform raw log-mel inputs on balanced mAP/AUC/d-prime. *(p.4)*

## Study Design
- **Type:** Large-scale empirical architecture comparison for weakly labeled audio classification. *(p.1-p.4)*
- **Population:** YouTube-100M: 100M YouTube videos, split into 70M training, 10M evaluation, and 20M validation videos; videos average 4.6 minutes for 5.4M training hours. *(p.1-p.2)*
- **Interventions:** Train different neural architectures on log-mel audio patches with video-level labels propagated to all frames. *(p.2-p.3)*
- **Comparator(s):** Fully connected DNN baseline, AlexNet, VGG, Inception V3, ResNet-50, and raw log-mel features for AudioSet transfer. *(p.2-p.4)*
- **Primary endpoint(s):** Balanced class-average AUC, equivalent d-prime, and mean Average Precision. *(p.2-p.4)*
- **Secondary endpoint(s):** Label-set-size sensitivity, training-set-size sensitivity, and transfer to AudioSet AED. *(p.3-p.4)*
- **Follow-up:** Not applicable; this is a benchmark study. *(p.1-p.4)*

## Methodology
Audio is segmented into non-overlapping 960 ms frames. Each frame uses STFT with 25 ms windows every 10 ms, then maps magnitudes to 64 mel-spaced bins and log-transforms after a small offset. This creates 96 x 64 log-mel spectrogram patches that are treated as image-like CNN inputs. During training, each frame inherits all labels of its source video, and mini-batches of 128 examples are randomly sampled from all patches. *(p.2)*

All experiments use TensorFlow, asynchronous multi-GPU training, Adam optimization, batch normalization after all convolutional layers, sigmoid output activations, and cross-entropy loss rather than softmax because examples can have multiple labels. The authors do not use dropout, weight decay, or other common regularization techniques because they saw no overfitting evidence on 7M or larger training sets. Progress is monitored with 1-best accuracy and mAP on a validation subset. *(p.2)*

For evaluation, the authors build three balanced evaluation sets from the 10M-video evaluation pool: 1M videos for the full 30K labels, 100K videos for the 3,087 most frequent labels, and 12K videos for the 400 most frequent labels. Each 960 ms frame is classified, output scores are averaged across all frames in a video, and class metrics are balanced across classes. *(p.2)*

## Key Equations / Statistical Models

$$
d' = \sqrt{2} F^{-1}(AUC)
$$

Where: d-prime is the equivalent class-separation score derived from AUC; F^{-1} is the inverse cumulative distribution function for a unit Gaussian. Perfect classification has AUC 1.0 and infinite d-prime; random guessing has AUC 0.5 and d-prime 0. *(p.2)*

## Parameters

| Name | Symbol | Units | Default | Range | Page | Notes |
|------|--------|-------|---------|-------|------|-------|
| YouTube-100M total videos | - | videos | 100M | - | p.1-p.2 | Dataset source for weak labels. |
| Training videos | - | videos | 70M | 23K-70M in training-size experiments | p.1-p.4 | 70M corresponds to 5.24M training hours. |
| Evaluation videos | - | videos | 10M | - | p.1-p.2 | Source for balanced eval subsets. |
| Validation videos | - | videos | 20M | - | p.1-p.2 | Used for validation. |
| Average video duration | - | minutes | 4.6 | - | p.1 | Implies 5.4M total training hours for 70M videos. |
| Label vocabulary size | - | labels | 30,871 | 400, 3K, 30K | p.1-p.3 | Knowledge Graph topic identifiers. |
| Average labels per video | - | labels/video | 5 | - | p.2 | Labels assigned automatically from metadata, content, and image content. |
| Frame duration | - | ms | 960 | - | p.2 | Non-overlapping frame length. |
| Approximate frames from 70M videos | - | examples | 20B | - | p.2 | 960 ms frame extraction from 70M videos. |
| STFT window | - | ms | 25 | - | p.2 | Applied every 10 ms. |
| STFT hop | - | ms | 10 | - | p.2 | Produces 96 time steps in each 960 ms frame. |
| Mel bands | - | bins | 64 | - | p.2 | 64 mel-spaced frequency bins. |
| Input patch shape | - | bins | 96 x 64 | - | p.2 | Time by mel frequency. |
| Mini-batch size | - | examples | 128 | - | p.2-p.3 | Used across experiments. |
| Fully connected depth | N | layers | 3 | 2-6 | p.2 | Best fully connected model used N=3. |
| Fully connected width | M | units/layer | 1000 | 500-4000 | p.2 | Best fully connected model used M=1000. |
| Fully connected learning rate | - | - | 3e-5 | - | p.2 | With 10 GPUs and 5 parameter servers. |
| Fully connected model size | - | weights | 11.2M | - | p.2 | Also 11.2M multiplies. |
| AlexNet first stride | - | - | 2 x 1 | - | p.2 | Changed from image AlexNet stride 4 for 96 x 64 input. |
| AlexNet output units | - | units | 3087 | - | p.2 | Replaces original 1000-unit layer. |
| AlexNet audio model size | - | weights | 37.3M | - | p.2 | 767M multiplies; trained with 20 GPUs and 10 parameter servers. |
| VGG audio model size | - | weights | 62M | - | p.2 | 2.4B multiplies; trained with 10 GPUs and 5 parameter servers. |
| Inception V3 audio average pool | - | activations | 10 x 6 | - | p.3 | Stem and auxiliary network removed. |
| Inception V3 audio model size | - | weights | 28M | - | p.3 | 4.7B multiplies; 40 GPUs and 20 parameter servers. |
| ResNet-50 audio average pool | - | activations | 6 x 4 | - | p.3 | First 7 x 7 stride removed to fit audio activation geometry. |
| ResNet-50 audio model size | - | weights | 30M | - | p.3 | 1.9B multiplies; 20 GPUs and 10 parameter servers. |
| Comparison training steps | - | mini-batches | 5M | 5M-17M | p.3 | Architecture comparison at 5M; longer ResNet row at 17M. |
| ResNet long training time | - | hours | 356 | - | p.3 | 17M steps; learning rate reduced by 10 after 13M steps. |
| Bottleneck layer size | - | dimensions | 128 | - | p.3 | Used in label-set-size experiments to speed 30K training. |
| ResNet training speed | - | mini-batches/s | 11 | - | p.4 | With 20 GPUs. |
| AudioSet clip duration | - | seconds | 10 | - | p.4 | Over 1M 10-second excerpts. |
| AudioSet vocabulary | - | categories | 527 | - | p.4 | Acoustic events; not all overlap with YouTube-100M labels. |

## Effect Sizes / Key Quantitative Results

| Outcome | Measure | Value | CI | p | Population/Context | Page |
|---------|---------|-------|----|---|--------------------|------|
| Fully connected baseline | AUC / d-prime / mAP | 0.851 / 1.471 / 0.058 | - | - | 3K labels, 70M videos, 5M steps | p.3 |
| AlexNet | AUC / d-prime / mAP | 0.894 / 1.764 / 0.115 | - | - | 3K labels, 70M videos, 5M steps | p.3 |
| VGG | AUC / d-prime / mAP | 0.911 / 1.909 / 0.161 | - | - | 3K labels, 70M videos, 5M steps | p.3 |
| Inception V3 | AUC / d-prime / mAP | 0.918 / 1.969 / 0.181 | - | - | 3K labels, 70M videos, 5M steps | p.3 |
| ResNet-50 | AUC / d-prime / mAP | 0.916 / 1.952 / 0.182 | - | - | 3K labels, 70M videos, 5M steps | p.3 |
| ResNet-50 long run | AUC / d-prime / mAP | 0.926 / 2.041 / 0.212 | - | - | 3K labels, 70M videos, 17M steps | p.3 |
| Label-size, no bottleneck, 3K labels | AUC / d-prime / mAP | 0.930 / 2.087 / 0.381 | - | - | ResNet-50 variant, 70M videos, 400-label evaluation | p.4 |
| Label-size, no bottleneck, 400 labels | AUC / d-prime / mAP | 0.928 / 2.067 / 0.376 | - | - | ResNet-50 variant, 70M videos, 400-label evaluation | p.4 |
| Label-size, bottleneck, 30K labels | AUC / d-prime / mAP | 0.925 / 2.035 / 0.369 | - | - | 128-d bottleneck; 400-label evaluation | p.4 |
| Label-size, bottleneck, 3K labels | AUC / d-prime / mAP | 0.919 / 1.982 / 0.347 | - | - | 128-d bottleneck; 400-label evaluation | p.4 |
| Label-size, bottleneck, 400 labels | AUC / d-prime / mAP | 0.924 / 2.026 / 0.365 | - | - | 128-d bottleneck; 400-label evaluation | p.4 |
| Training-set size 70M | AUC / d-prime / mAP | 0.923 / 2.019 / 0.206 | - | - | 3K labels, ResNet-50 | p.4 |
| Training-set size 7M | AUC / d-prime / mAP | 0.922 / 2.006 / 0.202 | - | - | 3K labels, ResNet-50 | p.4 |
| Training-set size 700K | AUC / d-prime / mAP | 0.921 / 1.997 / 0.203 | - | - | 3K labels, ResNet-50 | p.4 |
| Training-set size 70K | AUC / d-prime / mAP | 0.909 / 1.883 / 0.162 | - | - | 3K labels, ResNet-50 | p.4 |
| Training-set size 23K | AUC / d-prime / mAP | 0.868 / 1.581 / 0.118 | - | - | 3K labels, ResNet-50 | p.4 |
| AudioSet raw log-mel baseline | balanced mAP / AUC / d-prime | 0.137 / 0.904 / 1.846 | - | - | Fully connected AudioSet model from raw 64 x 20 log-mel patches | p.4 |
| AudioSet ResNet embedding model | mAP / AUC / d-prime | 0.314 / 0.959 / 2.452 | - | - | Embeddings from penultimate layer of best ResNet as AudioSet inputs | p.4 |

## Methods & Implementation Details
- Use sigmoid output layers for multi-label training; a softmax would be wrong because videos can contain multiple labels. *(p.2)*
- Average frame-level classifier outputs over all 960 ms segments in a video to make whole-soundtrack decisions. *(p.1-p.2)*
- Balance evaluation metrics by averaging over classes so frequent labels do not dominate AUC and mAP. *(p.2)*
- For rare classes, mAP values are typically small because mAP correlates directly with class prior, even when false alarm rates are good. *(p.2)*
- For AlexNet and ResNet-50, remove or reduce early spatial strides so activation counts remain appropriate for 96 x 64 time-frequency inputs. *(p.2-p.3)*
- For Inception V3, remove the first four stem layers up to MaxPool and remove the auxiliary network; change average pool to 10 x 6. *(p.3)*
- For ResNet-50, remove the stride of 2 from the first 7 x 7 convolution and change average pooling to 6 x 4. *(p.3)*
- The 128-dimensional bottleneck speeds training but can reduce information because it is small relative to the 2048 average-pool activations feeding it. *(p.3)*
- The AudioSet transfer experiment trains two fully connected models: one from 64 x 20 log-mel patches, one from the penultimate embedding layer of the best ResNet. *(p.4)*

## Figures of Interest
- **Fig. 1 (p.3):** Scatter plot of ResNet-50 per-class d-prime against log class-prior probability, colored by class AP. Median d-prime stays around 2 over roughly five orders of magnitude in class prior. *(p.3)*
- **Fig. 2 (p.4):** Video excerpt visualization with instantaneous ResNet-50 outputs overlaid for trumpet, piano, and guitar frames, showing separable classifier peaks as sound sources change. *(p.4)*

## Results Summary
At equal 5M-step training, every CNN beats the fully connected baseline. Inception V3 has the best AUC and d-prime at 5M steps, while ResNet-50 has the best mAP and improves further with longer training to AUC 0.926, d-prime 2.041, and mAP 0.212. *(p.3)*

Label-set experiments show modest gains from broader category training, but the bottleneck confounds some comparisons by reducing information. Training-set experiments show that 70K and 23K videos are clearly worse, while 700K, 7M, and 70M are close; the authors attribute some small-set weakness to likely overfitting and suggest regularization or augmentation might help. *(p.3-p.4)*

The AudioSet experiment shows that ResNet embeddings transfer much better than raw log-mel features, improving balanced mAP from 0.137 to 0.314 and AUC from 0.904 to 0.959. *(p.4)*

## Limitations
- Labels are weak, automatically assigned, and not guaranteed acoustically relevant; examples include labels like "Web Page" or ambiguous labels like "Beach". *(p.1-p.2)*
- The evaluation is video-level by averaging frame outputs, so the method is not a temporal detector by itself. *(p.1-p.2)*
- The paper does not quantify label weakness, so it cannot say what fraction of inherited frame labels are informative. *(p.1)*
- The 30K no-bottleneck result is omitted because training would take several months, making the label-size comparison partially confounded. *(p.3)*
- Smaller training-set models likely overfit, but the authors did not include validation plots or regularization/augmentation experiments. *(p.4)*

## Arguments Against Prior Work
- Prior audio event datasets such as TRECVID, ActivityNet, Sports1M, and TUT/DCASE 2016 are far smaller than YouTube-100M, so they cannot test large-capacity networks at this scale. *(p.1)*
- Earlier video classification work found simple averaging of frame-level CNN classifications nearly as strong as more complex temporal combination methods, motivating frame-level averaging rather than complex temporal models. *(p.1)*
- Weakly labeled AED work treats video-level labels as multiple-instance learning, but this paper targets scaling limits of weakly labeled training over very large datasets instead. *(p.1)*

## Design Rationale
- Use image CNN architectures because log-mel spectrograms create 2D image-like patches and image architectures are proven at large scale. *(p.1)*
- Use minimally altered image networks rather than audio-specific CNNs to isolate how far image-classification designs carry over to audio. *(p.1-p.3)*
- Use sigmoid and cross-entropy because labels are multi-label; softmax would imply mutual exclusivity that the labels do not have. *(p.2)*
- Use class-balanced AUC and mAP because label priors are extremely skewed, often below 1e-4. *(p.2)*
- Use ResNet embeddings for AudioSet because the target AudioSet dataset is too small relative to YouTube-100M and embedding transfer can provide richer features. *(p.4)*

## Testable Properties
- A correct implementation should produce 96 x 64 log-mel patches from 960 ms windows, 25 ms STFT windows, 10 ms hop, and 64 mel bands. *(p.2)*
- Multi-label classifier heads should use independent sigmoid outputs, not a softmax. *(p.2)*
- Video-level classification should average all frame-level output scores over the video before metric computation. *(p.2)*
- On the paper's benchmark, Inception V3 and ResNet-50 should substantially exceed the fully connected baseline's AUC 0.851 and mAP 0.058. *(p.3)*
- A ResNet embedding transfer model should outperform raw log-mel features on AudioSet AED by a large margin, roughly mAP 0.314 versus 0.137. *(p.4)*

## Relevance to Project
For audioprint, this paper is not an exact fingerprinting method, but it provides a concrete large-scale audio embedding recipe: log-mel patch construction, image-CNN architecture adaptation, frame-to-video score aggregation, and transfer from broad weak labels to smaller audio-event datasets. Its strongest use is as a semantic embedding baseline or learned feature extractor that can complement high-specificity fingerprint matching.

## Open Questions
- [ ] Would learned CNN embeddings help near-duplicate audio fingerprinting, or are they too semantic and invariant for exact identification? *(p.4)*
- [ ] Can the frame averaging scheme be replaced with temporal localization without losing the scalable weak-label training setup? *(p.1-p.2)*
- [ ] How much of AudioSet transfer performance comes from architecture versus massive weak-label pretraining scale? *(p.4)*

## Related Work Worth Reading
- Gemmeke et al. 2017, "Audio Set: An ontology and human-labeled dataset for audio events" for the target AED dataset. *(p.4-p.5)*
- He et al. 2015/2016, "Deep residual learning for image recognition" for the ResNet architecture adapted here. *(p.5)*
- Szegedy et al. 2015, "Rethinking the inception architecture for computer vision" for the Inception V3 architecture adapted here. *(p.5)*
- Kumar and Raj 2016, "Audio event detection using weakly labeled data" for the weakly labeled AED framing. *(p.1, p.5)*

## Reading Provenance
Read directly from page images `pngs/page-000.png` through `pngs/page-004.png`; `page-002.png` was regenerated with a white background after the first ImageMagick render obscured text. No PDF text extraction was used.

## Collection Cross-References

### Already in Collection
- [Audio Set: An Ontology and Human-Labeled Dataset for Audio Events](../Gemmeke_2017_AudioSetOntologyHuman-labeled/notes.md) - cited as the AudioSet ontology/dataset used for AED transfer evaluation.

### New Leads (Not Yet in Collection)
- He et al. (2015) - "Deep residual learning for image recognition" - source ResNet architecture adapted to log-mel audio.
- Szegedy et al. (2015) - "Rethinking the inception architecture for computer vision" - source Inception V3 architecture adapted to audio.
- Kumar and Raj (2016) - "Audio event detection using weakly labeled data" - weakly labeled AED framing contrasted with this paper's large-scale weak-label training.

### Supersedes or Recontextualizes
- (none)

### Cited By (in Collection)
- [Audio Set: An Ontology and Human-Labeled Dataset for Audio Events](../Gemmeke_2017_AudioSetOntologyHuman-labeled/notes.md) - cites this as the direct baseline successor for AudioSet transfer and reports the same AED baseline numbers.
- [Unsupervised Learning of Semantic Audio Representations](../Jansen_2017_UnsupervisedLearningSemanticAudio/notes.md) - reuses the ResNet-50 audio-classification architecture as the embedding backbone for unsupervised triplet training.
- [Look, Listen, and Learn More: Design Choices for Deep Audio Embeddings](../Cramer_2019_LookListenLearnMore/notes.md) - cites this paper as the VGGish/CNN large-scale AudioSet-classification predecessor.
- [PANNs: Large-Scale Pretrained Audio Neural Networks for Audio Pattern Recognition](../Kong_2019_PANNsLarge-ScalePretrainedAudio/notes.md) - cites this paper as a key large-scale AudioSet CNN baseline and predecessor.

### Conceptual Links (not citation-based)
- [PANNs: Large-Scale Pretrained Audio Neural Networks for Audio Pattern Recognition](../Kong_2019_PANNsLarge-ScalePretrainedAudio/notes.md) - Strong connection: PANNs continues the large-scale AudioSet CNN pretraining line with newer CNN families, mixup, balancing, transfer workflows, and open pretrained models.
- [Look, Listen, and Learn More: Design Choices for Deep Audio Embeddings](../Cramer_2019_LookListenLearnMore/notes.md) - Moderate connection: both evaluate learned AudioSet-derived embeddings for transfer, but Hershey uses weakly supervised video labels while Cramer uses self-supervised audio-video correspondence.
- [Unsupervised Learning of Semantic Audio Representations](../Jansen_2017_UnsupervisedLearningSemanticAudio/notes.md) - Strong connection: Jansen et al. takes this paper's ResNet audio-classification architecture and replaces supervised class labels with semantic triplet constraints for unlabeled embedding learning.
