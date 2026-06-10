---
title: "AudioCLIP: Extending CLIP to Image, Text and Audio"
authors: "Andrey Guzhov, Federico Raue, Jorn Hees, Andreas Dengel"
year: 2022
venue: "ICASSP 2022"
doi_url: null
pages: 14
arxiv_id: "2106.13043"
---

# AudioCLIP: Extending CLIP to Image, Text and Audio

## One-Sentence Summary
AudioCLIP adds an ESResNeXt audio encoder to CLIP's text-image embedding space so audio, image, and text can be classified and queried in one shared contrastive representation. *(p.1, p.3-p.4)*

## Problem Addressed
Audio classification had strong domain-specific models, but multimodal audio systems usually paired audio with only one other modality and lacked CLIP-like zero-shot/general-purpose querying across text, images, and audio. *(p.1-p.3)* The paper targets a tri-modal architecture that preserves CLIP's zero-shot text/image capability while adding audio classification and cross-modal retrieval. *(p.2-p.4)*

## Key Contributions
- Integrates ESResNeXt as an audio head into a ResNet-based CLIP model, creating a three-head text-image-audio network with shared multimodal embeddings and three pairwise contrastive losses. *(p.3-p.4)*
- Uses AudioSet video frames, audio snippets, and class names as the glue data for tri-modal cooperative training. *(p.5, p.7-p.8)*
- Reports new supervised classification results of 90.07% on UrbanSound8K and 97.15% on ESC-50, plus zero-shot baselines of 68.78% and 69.40% respectively. *(p.10-p.12)*
- Publishes model weights, implementation details, and hyperparameters for reproduction. *(p.12)*

## Methodology
The model begins from CLIP's text and image heads and adds ESResNeXt for audio. CLIP text uses a modified Transformer with byte-pair vocabulary size 49,408 and a maximum sequence length clipped to 76; CLIP image uses a lower-compute modified ResNet-50 variant rather than ViT. Both CLIP branches map into a 1024-dimensional multimodal embedding space optimized by symmetric cross-entropy over cosine similarities. *(p.4)*

ESResNeXt is selected as the audio encoder because it is based on ResNeXt-50, uses a trainable time-frequency transformation with complex frequency B-spline wavelets, has about 30M parameters, performs competitively on AudioSet/UrbanSound8K/ESC-50, and supports multichannel input plus robustness to additive white Gaussian noise and sample-rate decrease. *(p.4)* AudioCLIP replaces/modifies the ESResNeXt classification layer so audio embeddings are compatible with the CLIP embedding space. *(p.7)*

Training is staged. First, the ESResNeXt audio head is initialized from ImageNet weights and pretrained longer on AudioSet as a standalone audio classifier. Second, the audio head is inserted into AudioCLIP and cooperatively trained with frozen text and image heads under text-image supervision, using AudioSet snippets, extracted video frames, and class labels. Third, the audio head is fine-tuned on UrbanSound8K and ESC-50 in bimodal audio-text form while text/image heads remain frozen. *(p.7-p.8)*

## Key Equations / Statistical Models
The paper relies on CLIP's cosine-similarity objective and symmetric cross-entropy over pairwise text-image, text-audio, and image-audio similarities, but does not print a full loss equation. The implementation-relevant invariant is that each branch emits a representation linearly mapped into the same 1024-dimensional embedding space and pairwise similarity is cosine similarity. *(p.4)*

## Parameters

| Name | Symbol | Units | Default | Range | Page | Notes |
|------|--------|-------|---------|-------|------|-------|
| CLIP text vocabulary size | - | tokens | 49,408 | - | p.4 | Lower-case byte pair encoding vocabulary. |
| CLIP max text sequence length | - | tokens | 76 | - | p.4 | Clipped for computational constraints. |
| Shared embedding dimension | - | dimensions | 1024 | - | p.4 | Linear projection target for CLIP heads and audio head. |
| ESResNeXt parameter count | - | parameters | about 30M | - | p.4 | Moderate audio model size. |
| AudioSet classes | - | classes | 527 | - | p.5 | Non-exclusive audio event labels. |
| AudioSet training/eval size | - | samples | about 1.8M training, about 20K eval | - | p.5 | Each sample up to 10 seconds from YouTube. |
| Video frames sampled per training video | - | frames | 10 | - | p.5 | Equally distant frames, one randomly selected for AudioCLIP training. |
| UrbanSound8K clips | - | tracks | 8,732 | - | p.5 | Mono/binaural, <=4 s, 10 classes, 10 folds. |
| UrbanSound8K sample rate range | - | kHz | - | 16-48 | p.5 | Source clips vary by sample rate. |
| ESC-50 clips | - | tracks | 2,000 | - | p.6 | Single-channel 5 s clips, 50 classes, 5 folds. |
| ESC-50 sample rate | - | kHz | 44.1 | - | p.6 | Single-channel audio. |
| Time scaling factor | - | multiplier | random | -1.5 to 1.5 | p.6 | Used as augmentation; combines time stretch and pitch shift effects. |
| Time inversion probability | - | probability | 0.5 | - | p.6 | Random reversal along time axis during training. |
| Random noise SNR | - | dB | random | 10-120 | p.6 | Additive white Gaussian noise augmentation. |
| Random noise probability | - | probability | 0.25 | - | p.6 | Probability that AWGN is present. |
| SGD momentum | - | - | 0.9 | - | p.8 | Nesterov momentum. |
| Weight decay | - | - | 5e-4 | - | p.8 | All training phases. |
| Batch size | - | samples | 64 | - | p.8 | All training phases. |
| Audio-head pretraining learning rate | eta | - | 1e-4 | decays with gamma=0.95 | p.9 | Standalone pretraining. |
| Fine-tuning learning rate | eta | - | 5e-5 | decays with gamma=0.98 | p.9 | Downstream fine-tuning. |
| AudioSet training epochs | - | epochs | 30 | - | p.9 | Compared with original 5 epoch ESResNeXt training. |
| Downstream fine-tuning epochs | - | epochs | 50 | - | p.9 | UrbanSound8K/ESC-50 fine-tuning. |

## Effect Sizes / Key Quantitative Results

| Outcome | Measure | Value | CI | p | Population/Context | Page |
|---------|---------|-------|----|---|--------------------|------|
| AudioSet standalone ESResNeXt | mAP | 34.14% | - | - | 30 epoch training vs 28.17% for 5 epochs | p.9-p.10 |
| UrbanSound8K standalone ESResNeXt | accuracy | 89.49% | - | - | 30 epoch AudioSet pretraining | p.9-p.10 |
| ESC-50 standalone ESResNeXt | accuracy | 95.90% | - | - | 30 epoch AudioSet pretraining | p.9-p.10 |
| AudioCLIP full training on UrbanSound8K | accuracy | 90.07% | - | - | Supervised/on-target full model | p.10-p.11 |
| AudioCLIP full training on ESC-50 | accuracy | 97.15% | - | - | Supervised/on-target full model | p.10-p.11 |
| AudioCLIP zero-shot UrbanSound8K | accuracy | 68.78% | - | - | Full model, no target training | p.10-p.11 |
| AudioCLIP zero-shot ESC-50 | accuracy | 69.40% | - | - | Partial training, no target training | p.10-p.11 |
| AudioSet full AudioCLIP querying, text to audio | mAP | 30.79 | - | - | Full model | p.12 |
| UrbanSound8K querying, text to audio | mAP | 80.04 | - | - | Full model | p.12 |
| ESC-50 querying, text to audio | mAP | 76.97 | - | - | Full model; slightly below audio-head mAP 77.20 | p.12 |

## Methods & Implementation Details
- Use the ResNet-based CLIP variant instead of ViT because the ResNet-based model has lower computational complexity for the hybrid setup. *(p.4)*
- For AudioSet tri-modal training, pair each audio snippet with extracted video frames and AudioSet class names. During training choose one of ten equally distant frames at random; during evaluation use the central frame. *(p.5)*
- Standalone audio-head pretraining uses AudioSet only and increases epochs from 5 to 30, improving AudioSet mAP from 28.17% to 34.14%. *(p.7, p.9-p.10)*
- Cooperative pretraining freezes text/image heads and trains the audio head so its outputs align with the vanilla CLIP embedding distribution; the frozen CLIP heads act as teachers in a multimodal distillation setup. *(p.7)*
- Full AudioCLIP training tunes all three heads together on AudioSet to account for distributions of audio samples, video frames, and class names. *(p.8)*
- Downstream fine-tuning to UrbanSound8K/ESC-50 updates only audio-head parameters while text and image heads stay frozen; textual class labels provide one label per audio sample. *(p.8)*
- Querying uses modality-specific sample sets and top-1 precision/recall plus mAP; classification can be considered a subtask of querying where image/audio query results are represented by text labels. *(p.9, p.11-p.12)*

## Figures of Interest
- **Fig. 1 (p.3):** Overview of tri-modal AudioCLIP: CLIP text/image heads on the left, ESResNeXt audio head on the right, all linked through shared embedding alignment and pairwise cross-modal interactions.

## Results Summary
Longer standalone ESResNeXt pretraining improves audio-head quality across AudioSet, UrbanSound8K, and ESC-50. *(p.9-p.10)* Partial AudioCLIP training already beats prior supervised ESC-50 baselines and creates zero-shot baselines; full tri-modal training further improves supervised UrbanSound8K/ESC-50 but can reduce ImageNet and some zero-shot audio performance because AudioSet shifts the distribution. *(p.10-p.12)* Full training improves text-audio querying on AudioSet and UrbanSound8K, while ESC-50 mAP is marginally lower than the audio-head-only result. *(p.12)*

## Limitations
The AudioSet image/text distribution does not match CLIP's original training distribution, which can hurt ImageNet and some cross-modal querying results after full model training. *(p.8, p.11)* The paper suggests that stronger image/audio backbones and broader datasets/tasks may further improve performance. *(p.12)*

## Arguments Against Prior Work
- Prior multimodal audio work usually used two modalities at once, while AudioCLIP targets three simultaneous modalities. *(p.2-p.3)*
- Audio-only classifiers have strong task-specific performance but do not provide CLIP-style zero-shot text/image/audio querying. *(p.1-p.3)*
- Scarce high-quality labels constrain both unimodal and multimodal audio learning; contrastive learning with textual descriptions is proposed as a way to reduce the dependence on explicit target labels. *(p.2-p.3)*

## Design Rationale
- ESResNeXt is chosen for audio because it is a strong AudioSet-pretrained audio classifier, has manageable parameter count, and already handles robustness issues relevant to audio. *(p.4)*
- ResNet CLIP is chosen over ViT CLIP for lower computational complexity in the tri-modal architecture. *(p.4)*
- AudioSet is used as the glue dataset because it provides audio, video frames, and class names, enabling image-audio and text-audio alignment without collecting a new tri-modal corpus. *(p.5)*
- Freezing text/image heads during cooperative pretraining keeps audio learning anchored to the CLIP embedding space; full training then trades that anchoring for better audio-domain adaptation. *(p.7-p.8)*

## Testable Properties
- AudioCLIP branch outputs must be linearly projected into a shared 1024-dimensional space. *(p.4)*
- Text inputs must be tokenized with a 49,408-entry BPE vocabulary and clipped to at most 76 tokens. *(p.4)*
- AudioSet samples should be treated as up to 10-second snippets with 527 non-exclusive labels. *(p.5)*
- For downstream fine-tuning, only the audio head should update while text and image heads remain frozen. *(p.8)*
- A reproduction should use SGD with Nesterov momentum 0.9, weight decay 5e-4, batch size 64, 30 AudioSet epochs, and 50 downstream epochs. *(p.8-p.9)*
- Full supervised AudioCLIP should reach about 90.07% UrbanSound8K and 97.15% ESC-50 accuracy if the implementation matches the paper. *(p.10-p.11)*

## Relevance to Project
For audioprint, AudioCLIP is most useful as a semantic retrieval and query-by-text/audio/image layer rather than an exact fingerprint. It supplies an implementation recipe for aligning audio embeddings with language and image embeddings, and its evaluation tables give benchmarks for audio classification and cross-modal querying that can complement robust hash or landmark matching.

## Open Questions
- [ ] How much of AudioCLIP's performance depends on the exact ESResNeXt preprocessing pipeline versus the contrastive tri-modal objective? *(p.4-p.9)*
- [ ] Can exact audio fingerprint candidates be reranked with AudioCLIP embeddings without damaging specificity? *(p.10-p.12)*
- [ ] Would a modern audio transformer backbone improve the weak ImageNet/querying tradeoffs seen after full training? *(p.11-p.12)*

## Related Work Worth Reading
- Radford et al., "Learning transferable visual models from natural language supervision" for the base CLIP objective and embedding-space design. *(p.13)*
- Guzhov et al., "ESResNeXt-fbsp: Learning robust time-frequency transformation of audio" for the audio encoder. *(p.13)*
- Gemmeke et al., "Audio Set: An ontology and human-labeled dataset for audio events" for the key pretraining corpus. *(p.13)*
- Xie and Virtanen zero-shot audio classification papers for semantic-embedding baselines. *(p.14)* -> NOW IN COLLECTION: [Zero-Shot Audio Classification via Semantic Embeddings](../Xie_2020_Zero-ShotAudioClassificationSemantic/notes.md)

## Collection Cross-References

### Now in Collection (previously listed as leads)
- [Zero-Shot Audio Classification via Semantic Embeddings](../Xie_2020_Zero-ShotAudioClassificationSemantic/notes.md) - Provides the bilinear acoustic-semantic compatibility baseline that AudioCLIP cites as prior zero-shot audio classification work. Xie and Virtanen use fixed VGGish plus Word2Vec/GloVe/BERT class semantics; AudioCLIP later replaces that with contrastive alignment in a shared audio-text-image embedding space.

### Conceptual Links (not citation-based)
- [Zero-Shot Audio Classification via Semantic Embeddings](../Xie_2020_Zero-ShotAudioClassificationSemantic/notes.md) - Strong connection: both target zero-shot audio classification through language semantics, but this paper uses CLIP-style multimodal contrastive training while Xie and Virtanen use bilinear compatibility between acoustic and semantic embeddings.

## Collection Cross-References

### Already in Collection
- [Audio Set: An Ontology and Human-Labeled Dataset for Audio Events](../Gemmeke_2017_AudioSetOntologyHuman-labeled/notes.md) - cited as the AudioSet corpus that supplies audio snippets, video frames, and class labels for ESResNeXt pretraining and tri-modal AudioCLIP training.

### New Leads (Not Yet in Collection)
- Radford et al. (2021) - "Learning transferable visual models from natural language supervision" - base CLIP contrastive image-text model that AudioCLIP extends.
- Guzhov et al. (2021) - "ESResNeXt-fbsp: Learning robust time-frequency transformation of audio" - direct audio encoder predecessor and preprocessing lineage.
- Xie and Virtanen (2019, 2021) - zero-shot audio classification baselines based on semantic class-label embeddings.

### Supersedes or Recontextualizes
- (none)

### Cited By (in Collection)
- [CLAP: Learning Audio Concepts From Natural Language Supervision](../Elizalde_2022_CLAPLearningAudioConcepts/notes.md) - cites AudioCLIP as a neighboring image-text-audio model that relies on AudioSet labels rather than direct natural-language caption supervision.
- [Large-Scale Contrastive Language-Audio Pretraining with Feature Fusion and Keyword-to-Caption Augmentation](../Wu_2022_Large-scaleContrastiveLanguage-AudioPretraining/notes.md) - cites AudioCLIP as a predecessor contrastive image-audio / image-audio-language pretraining model.

### Conceptual Links (not citation-based)
- [CLAP: Learning Audio Concepts From Natural Language Supervision](../Elizalde_2022_CLAPLearningAudioConcepts/notes.md) - Strong connection: both align audio with language-derived embeddings for zero-shot audio classification, but AudioCLIP anchors audio to an existing image-text CLIP space via AudioSet labels while CLAP trains directly from natural-language audio captions.
- [Large-Scale Contrastive Language-Audio Pretraining with Feature Fusion and Keyword-to-Caption Augmentation](../Wu_2022_Large-scaleContrastiveLanguage-AudioPretraining/notes.md) - Strong connection: LAION-CLAP scales the audio-language contrastive path that AudioCLIP opened, replacing tri-modal CLIP alignment with larger audio-text data, encoder sweeps, feature fusion, and keyword-to-caption augmentation.
- [PANNs: Large-Scale Pretrained Audio Neural Networks for Audio Pattern Recognition](../Kong_2019_PANNsLarge-ScalePretrainedAudio/notes.md) - Moderate connection: PANNs is a major AudioSet-pretrained audio representation baseline; AudioCLIP instead uses ESResNeXt but targets the same AudioSet-to-downstream-transfer problem.
