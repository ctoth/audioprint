---
title: "Large-Scale Contrastive Language-Audio Pretraining with Feature Fusion and Keyword-to-Caption Augmentation"
authors: "Yusong Wu, Ke Chen, Tianyu Zhang, Yuchen Hui, Marianna Nezhurina, Taylor Berg-Kirkpatrick, Shlomo Dubnov"
year: 2023
venue: "ICASSP 2023"
doi_url: "https://doi.org/10.1109/ICASSP49357.2023.10095969"
pages: 10
arxiv_id: "2211.06687"
---

# Large-Scale Contrastive Language-Audio Pretraining with Feature Fusion and Keyword-to-Caption Augmentation

## One-Sentence Summary
The paper introduces LAION-Audio-630K and a CLAP-style language-audio pretraining pipeline with encoder selection, variable-length audio feature fusion, and keyword-to-caption augmentation for retrieval and audio classification. *(p.1-p.4)*

## Problem Addressed
Audio tasks often require expensive annotations, while contrastive multimodal pretraining can use noisy audio-text pairs collected from the internet. Existing language-audio models were trained on smaller datasets, focused mostly on text-to-audio retrieval, and did not fully evaluate audio representations on downstream classification. *(p.1)* The paper addresses dataset scale, encoder selection, variable-length audio handling, and weak label-to-caption conversion. *(p.1-p.4)*

## Key Contributions
- Releases LAION-Audio-630K, 633,526 audio-text pairs totaling 4,325.39 hours from multiple public sources. *(p.1-p.2, p.6)*
- Evaluates PANN and HTSAT audio encoders with CLIP Transformer, BERT, and RoBERTa text encoders; HTSAT-RoBERTa is the strongest baseline pairing. *(p.3-p.4)*
- Adds attentional feature fusion to process variable-length audio and keyword-to-caption augmentation to turn AudioSet labels/keywords into richer captions. *(p.3-p.4, p.7-p.8)*
- Tests text-to-audio retrieval, zero-shot audio classification, and supervised audio classification, reporting strong retrieval and state-of-the-art zero-shot classification. *(p.4)*

## Methodology
The model uses separate audio and text encoders followed by two-layer ReLU MLP projection heads into a shared D-dimensional contrastive space. For paired audio-text item i, the audio encoder produces an embedding from audio waveform input and the text encoder produces an embedding from caption or generated label text. Training follows CLIP-style symmetric contrastive learning between audio and text embeddings. *(p.2)*

Training data comes from three settings: AudioCaps+Clotho (about 55K training samples), LAION-Audio-630K (about 630K audio-text pairs), and AudioSet with keyword-to-caption augmentation (1.9M audio samples with labels converted to captions). Overlapping data in evaluation sets is excluded. *(p.2, p.9)*

For variable-length audio, the paper avoids simple slice-and-vote averaging. If audio length T is <= a fixed chunk duration d=10 s, the audio is repeated and zero-padded; for a 3-second clip, the input becomes 3 x 3 = 9 seconds plus 1 second zero padding. If T > d, the audio is downsampled to d seconds for global input and three d-second local clips are sliced from the first third, middle third, and last third. Local clips pass through early encoder layers and are merged by another 2D convolution before fusion. *(p.3)*

Keyword-to-caption augmentation uses a pretrained T5 model to generate captions from AudioSet labels/keywords. It post-processes generated text to reduce gender bias, replacing "woman" and "man" with "person" as gender debiasing. The appendix notes that clips shorter than 2 seconds are excluded for keyword-to-caption because single events can match captions poorly, and that AudioSet training uses only keyword-to-caption generated captions, excluding template-generated captions. *(p.3, p.8)*

## Key Equations / Statistical Models

$$
E_i^a = MLP_{audio}(f_{audio}(X_i^a))
$$
Where: `X_i^a` is audio input for item i, `f_audio` is the audio encoder, and `MLP_audio` maps encoder output into the shared embedding dimension. *(p.2)*

$$
E_i^t = MLP_{text}(f_{text}(X_i^t))
$$
Where: `X_i^t` is text input for item i, `f_text` is the text encoder, and `MLP_text` maps text encoder output into the same shared embedding dimension. *(p.2)*

$$
L = -\frac{1}{2N}\sum_{i=1}^{N}\left(\log\frac{\exp(E_i^a \cdot E_i^t/\tau)}{\sum_{j=1}^{N}\exp(E_i^a \cdot E_j^t/\tau)} + \log\frac{\exp(E_i^t \cdot E_i^a/\tau)}{\sum_{j=1}^{N}\exp(E_i^t \cdot E_j^a/\tau)}\right)
$$
Where: `N` is batch size during training, `tau` is a learnable temperature parameter, and the two log terms are audio-to-text and text-to-audio contrastive logits. *(p.2)*

$$
X_{fusion}^{a} = \alpha X_{global}^{a} + (1-\alpha)X_{local}^{a}
$$
Where: `X_global^a` is the global 10-second audio representation, `X_local^a` is the merged local representation, and `alpha = f_AFF(X_global^a, X_local^a)` is learned by attentional feature fusion. *(p.3)*

## Parameters

| Name | Symbol | Units | Default | Range | Page | Notes |
|------|--------|-------|---------|-------|------|-------|
| LAION-Audio-630K size | - | pairs | 633,526 | - | p.1-p.2 | Public audio-text pairs. |
| LAION-Audio-630K duration | - | hours | 4,325.39 | - | p.2 | Table 1. |
| AudioCaps+Clotho size | - | pairs | about 55K | - | p.2, p.4 | Used as small training baseline. |
| AudioSet size | - | samples | 1.9M | - | p.2 | Labels converted to captions. |
| Audio sample rate | - | Hz | 48,000 | - | p.2 | Mono FLAC preprocessing. |
| Fixed audio chunk duration | d | seconds | 10 | - | p.3 | Used for input shaping and feature fusion. |
| Local slices for long audio | - | slices | 3 | - | p.3 | First third, middle third, last third. |
| Local slice stride | - | seconds | 3 | - | p.3 | Used before fusion. |
| Input time frames | T | frames | 1024 | - | p.3 | Audio encoder input shape T x F. |
| Mel bins | F | bins | 64 | - | p.3 | STFT/mel-spectrogram features. |
| Hop size | - | samples | 480 | - | p.3 | Audio feature extraction. |
| Window size | - | samples | 1024 | - | p.3 | Audio feature extraction. |
| Text max token length | - | tokens | 77 | - | p.3 | Tokenized text input cap. |
| PANN output dimension | L_PANN | dimensions | 2048 | - | p.3 | Penultimate-layer vector. |
| HTSAT output dimension | L_HTSAT | dimensions | 768 | - | p.3 | Penultimate-layer vector. |
| CLIP text encoder output dimension | L_CLIP | dimensions | 512 | - | p.3 | Text encoder candidate. |
| BERT text encoder output dimension | L_BERT | dimensions | 768 | - | p.3 | Text encoder candidate. |
| RoBERTa text encoder output dimension | L_RoBERTa | dimensions | 768 | - | p.3 | Text encoder candidate. |
| Projection MLP output dimension | D | dimensions | 512 | - | p.3 | Shared audio/text embedding size. |
| Adam beta1 | beta_1 | - | 0.99 | - | p.3 | Optimizer setting. |
| Adam beta2 | beta_2 | - | 0.9 | - | p.3 | Optimizer setting. |
| Learning rate | - | - | 1e-4 | cosine decay | p.3 | Warm-up and cosine schedule. |
| Batch size, AudioCaps+Clotho | - | samples | 768 | - | p.3 | Training batch size. |
| Batch size, LAION-Audio-630K | - | samples | 2304 | - | p.3 | Training batch size. |
| Batch size, AudioSet | - | samples | 4608 | - | p.3 | Training batch size. |
| Training duration | - | epochs | 45 | - | p.3 | Main model training. |
| Keyword-to-caption minimum duration | - | seconds | 2 | - | p.8 | Clips shorter than this excluded from K2C training. |

## Effect Sizes / Key Quantitative Results

| Outcome | Measure | Value | CI | p | Population/Context | Page |
|---------|---------|-------|----|---|--------------------|------|
| HTSAT+RoBERTa, AudioCaps T-to-A | mAP@10 | 51.3 | - | - | Encoder sweep best combination | p.3 |
| HTSAT+RoBERTa, AudioCaps A-to-T | mAP@10 | 45.7 | - | - | Encoder sweep best combination | p.3 |
| HTSAT+RoBERTa fusion, Clotho T-to-A R@10 | recall | 66.9 | - | - | AudioCaps+Clotho+LA training | p.4 |
| HTSAT+RoBERTa K2C, AudioCaps A-to-T R@5 | recall | 82.9 | - | - | AudioCaps+Clotho+LA+AudioSet K2C aug | p.4 |
| CLAP+K2C Aug, ESC-50 zero-shot | top-1 accuracy | 91.0 | - | - | Zero-shot classification | p.4 |
| CLAP+K2C Aug, UrbanSound8K zero-shot | top-1 accuracy | 77.0 | - | - | Zero-shot classification | p.4 |
| CLAP+K2C Aug, VGGSound zero-shot | top-1 accuracy | 46.2 | - | - | Zero-shot classification | p.4 |
| CLAP supervised VGGSound | top-1 accuracy | 75.4 | - | - | Supervised fine-tuning | p.4 |
| CLAP supervised FSD50K | mAP | 64.9 | - | - | Supervised fine-tuning | p.4 |
| LAION-Audio-630K Freesound subset | duration | 3003.38 hours | - | - | 515,581 samples, 1-2 captions per audio | p.6 |
| Freesound retrieval with fusion | mAP@10 | 26.4 A-to-T, 24.9 T-to-A | - | - | AudioCaps+Clotho+LA training | p.7 |

## Methods & Implementation Details
- Preprocess all audio to mono channel at 48 kHz in FLAC format. *(p.2)*
- For label-only datasets, generate captions by either templates such as "The sound of label-1, label-2, ..., and label-n" or keyword-to-caption T5 generation; this increases usable audio-text training samples to 2.5M. *(p.2)*
- For text-to-audio retrieval, audio query embedding finds nearest text embedding by cosine similarity among M texts. *(p.3)*
- For zero-shot audio classification, construct prompt texts like "the sound of class-name" for M classes and classify by audio-text cosine similarity. *(p.3)*
- For supervised audio classification, add a projection layer after the audio encoder and fine-tune on fixed categories. *(p.3)*
- Use HTSAT-RoBERTa as the main setting after encoder sweeps; PANN+BERT and PANN+RoBERTa are close, but CLIP Transformer underperforms for text in this setup. *(p.3-p.4)*
- Retrieval evaluation uses R@1, R@5, R@10, and mAP. For AudioCaps/Clotho, each audio sample has five text ground truths; each text is treated as an independent test sample and audio-to-text recall takes the best result from five captions. *(p.5)*
- For zero-shot classification, exclude overlapping samples between training data and evaluation data before calculating metrics. *(p.4, p.9)*

## Figures of Interest
- **Fig. 1 (p.2):** Full architecture: audio encoder with repeat/pad or local/global slicing, text encoder with captions/labels/K2C augmentation, projection MLPs, contrastive matrix, zero-shot classification, and supervised fine-tuning branch.
- **Fig. 2 (p.7):** Epidemic Sound and Freesound length distributions show long variable-length tails, motivating feature fusion rather than one fixed clip.
- **Fig. 3 (p.7):** Concat-AFF attention module: global average pooling, point-wise convolutions, ReLU, concatenation, sigmoid coefficient, and weighted fusion of global/local inputs.
- **Fig. 4 (p.8):** Keyword-to-caption examples show T5 raw sentences and gender-debiased post-processed sentences.

## Results Summary
The best encoder sweep is HTSAT-RoBERTa, with AudioCaps mAP@10 of 45.7 A-to-T and 51.3 T-to-A, and Clotho mAP@10 of 13.8 A-to-T and 20.4 T-to-A. *(p.3)* Scaling from AudioCaps+Clotho to LAION-Audio-630K improves Clotho more than AudioCaps because AudioCaps overlaps with AudioSet, while adding AudioSet with template or keyword-to-caption augmentation improves AudioCaps again but can reduce Clotho due to distribution shift. *(p.4)* Keyword-to-caption and feature fusion both improve performance on many metrics, with fusion especially useful for datasets containing audio longer than 10 seconds. *(p.4, p.7)*

For classification, CLAP+K2C augmentation reaches 91.0 on ESC-50 zero-shot, 77.0 on UrbanSound8K zero-shot, and 46.2 on VGGSound zero-shot, exceeding prior reported numbers in Table 4. *(p.4)* Supervised CLAP reaches 75.4 on VGGSound and 64.9 mAP on FSD50K, close to or above state-of-the-art baselines depending on dataset. *(p.4)*

## Limitations
Adding AudioSet can move the model distribution toward AudioSet-like audio and away from general audio, reducing Clotho/Freesound performance in some settings. *(p.4, p.7)* Some datasets provide only filenames or weak labels as captions, requiring generated captions that can introduce caption errors or bias. *(p.2-p.3, p.8)* The paper explicitly excludes overlapping data for zero-shot classification, showing leakage is a real concern in large scraped audio datasets. *(p.4, p.9)*

## Arguments Against Prior Work
- Earlier language-audio contrastive work used smaller datasets and did not demonstrate the full potential of large-scale audio-text pretraining. *(p.1)*
- Prior studies focused heavily on text-to-audio retrieval and often did not evaluate downstream audio representations. *(p.1)*
- Slice-and-vote style handling of long audio can be computationally inefficient; the feature-fusion design processes slices only in early layers and fuses local/global information. *(p.3)*

## Design Rationale
- HTSAT is chosen over PANN for the main audio encoder because it performs better with RoBERTa/BERT in retrieval experiments. *(p.3-p.4)*
- RoBERTa is chosen over BERT and CLIP text Transformer because it has stronger retrieval and lower overfitting than CLIP Transformer in convergence observations. *(p.4)*
- Feature fusion targets variable-length audio without discarding all local information or averaging full encoder outputs over many chunks. *(p.3, p.7)*
- Keyword-to-caption augmentation enriches sparse labels into language-like captions and performs better than simple template prompting in most settings. *(p.3-p.4, p.8)*

## Testable Properties
- Audio preprocessing should output mono 48 kHz FLAC-derived features, 64 mel bins, hop size 480, window size 1024, and audio encoder input shape T=1024, F=64. *(p.2-p.3)*
- Text inputs should be capped at 77 tokens. *(p.3)*
- The shared projection dimension should be 512 for both audio and text. *(p.3)*
- For long audio T > 10 s, create one downsampled global 10-second input and three local 10-second slices from first/middle/last thirds before feature fusion. *(p.3)*
- Zero-shot classification should use prompt text "the sound of class-name" and cosine similarity against audio embeddings. *(p.3-p.4)*
- Evaluation must remove overlap samples between training and zero-shot evaluation sets. *(p.4, p.9)*

## Relevance to Project
This is a strong semantic-audio retrieval reference for audioprint. It is not an exact fingerprinting system, but it gives practical defaults for audio-text embedding training, large-scale noisy data handling, and variable-length audio representation that could be used as a semantic search layer, reranker, or metadata/query expansion model around exact audio fingerprints.

## Open Questions
- [ ] Can a LAION-CLAP embedding rerank fingerprint candidates without increasing false-positive risk for exact audio identification? *(p.4)*
- [ ] How should long-track feature fusion interact with short-query fingerprint windows in an audioprint system? *(p.3, p.7)*
- [ ] Does keyword-to-caption augmentation help music or broadcast audio metadata, where labels may be sparse or ambiguous? *(p.3-p.4, p.8)*

## Related Work Worth Reading
- Radford et al. (CLIP) for the contrastive objective adapted to audio-text. *(p.5)*
- Guzhov et al. (AudioCLIP) and Wu et al. (DCASE text-to-audio retrieval) for predecessor language-audio contrastive systems. *(p.5)*
- Chen et al. (HTS-AT), Kong et al. (PANNs), and Liu et al. (RoBERTa) for the main encoder components. *(p.5)*
- Mei et al. and Oncescu et al. for retrieval metrics and benchmarks. *(p.5)*

## Collection Cross-References

### Already in Collection
- [AudioCLIP: Extending CLIP to Image, Text and Audio](../Guzhov_2021_AudioCLIPExtendingCLIPImage/notes.md) - cited as a predecessor contrastive image-audio / image-audio-language model; LAION-CLAP narrows to audio-text at larger scale and adds feature fusion plus keyword-to-caption augmentation.
- [CLAP: Learning Audio Concepts From Natural Language Supervision](../Elizalde_2022_CLAPLearningAudioConcepts/notes.md) - cited as an earlier CLAP-style audio-language contrastive model; LAION-CLAP increases data scale, evaluates encoder combinations, and adds long-audio and weak-label handling.
- [PANNs: Large-Scale Pretrained Audio Neural Networks for Audio Pattern Recognition](../Kong_2019_PANNsLarge-ScalePretrainedAudio/notes.md) - cited as the PANN audio encoder candidate in the audio/text encoder sweep.
- [Audio Set: An Ontology and Human-Labeled Dataset for Audio Events](../Gemmeke_2017_AudioSetOntologyHuman-labeled/notes.md) - cited as the label-only corpus used for keyword-to-caption augmentation and large-scale audio representation training.

### New Leads (Not Yet in Collection)
- Chen et al. (2022) - "HTS-AT: A hierarchical token-semantic audio transformer for sound classification and detection" - best audio encoder family for this paper's main HTSAT-RoBERTa setting.
- Dai et al. (2021) - "Attentional feature fusion" - source of the local/global feature-fusion module for variable-length audio.
- Drossos et al. (2020), Kim et al. (2019), and Fonseca et al. (2022) - Clotho, AudioCaps, and FSD50K datasets used in training/evaluation.
- Piczak (2015) - "ESC: Dataset for Environmental Sound Classification" - ESC-50 dataset used for zero-shot classification evaluation. -> NOW IN COLLECTION: [ESC: Dataset for Environmental Sound Classification](../Piczak_2015_ESCDatasetEnvironmentalSound/notes.md)

### Now in Collection (previously listed as leads)
- [ESC: Dataset for Environmental Sound Classification](../Piczak_2015_ESCDatasetEnvironmentalSound/notes.md) - Defines ESC-50, the 2,000-clip, 50-class environmental-sound benchmark used in LAION-CLAP's zero-shot classification evaluation.

### Supersedes or Recontextualizes
- [CLAP: Learning Audio Concepts From Natural Language Supervision](../Elizalde_2022_CLAPLearningAudioConcepts/notes.md) - recontextualizes CLAP by showing how larger audio-text data, HTSAT/RoBERTa encoder choice, keyword-to-caption augmentation, and variable-length feature fusion change retrieval and zero-shot classification behavior.

### Cited By (in Collection)
- (none found)

### Conceptual Links (not citation-based)
- [AudioCLIP: Extending CLIP to Image, Text and Audio](../Guzhov_2021_AudioCLIPExtendingCLIPImage/notes.md) - Strong connection: both extend CLIP-style contrastive representation learning to audio, but AudioCLIP uses tri-modal AudioSet video/class-name alignment while LAION-CLAP focuses on scalable audio-text pairs and long-audio fusion.
- [CLAP: Learning Audio Concepts From Natural Language Supervision](../Elizalde_2022_CLAPLearningAudioConcepts/notes.md) - Strong connection: both use natural-language supervision for zero-shot audio classification; LAION-CLAP directly addresses CLAP's data-scale limitation and adds methods for noisy weak labels.
- [Contrastive Learning of General-Purpose Audio Representations](../Saeed_2020_ContrastiveLearningGeneral-PurposeAudio/notes.md) - Moderate connection: both train broad transferable audio embeddings with contrastive learning, but COLA uses self-supervised audio-only positives/negatives while LAION-CLAP aligns audio with text captions.
- [Look, Listen, and Learn More: Design Choices for Deep Audio Embeddings](../Cramer_2019_LookListenLearnMore/notes.md) - Moderate connection: both show that pretraining data scale and representation choices strongly affect downstream transfer, with L3-Net using audio-visual correspondence and LAION-CLAP using audio-language alignment.
