---
title: "CLAP: Learning Audio Concepts From Natural Language Supervision"
authors: "Benjamin Elizalde, Soham Deshmukh, Mahmoud Al Ismail, Huaming Wang"
year: 2023
venue: "ICASSP 2023"
doi_url: null
pages: 9
arxiv_id: "2206.04769"
---

# CLAP: Learning Audio Concepts From Natural Language Supervision

## Extraction Provenance
Read from local page images `pngs/page-000.png` through `pngs/page-008.png` on 2026-06-10. No PDF text extraction was used as the basis for these notes.

## One-Sentence Summary
CLAP trains an audio encoder and text encoder on natural-language audio captions with a CLIP-style symmetric contrastive loss, producing a shared audio-text embedding space for zero-shot audio classification and supervised transfer across 16 downstream tasks. *(p.1-p.4)*

## Problem Addressed
Mainstream audio analytics systems usually learn one predefined class-label set for one task, so they require labeled audio for every new task and cannot predict user-defined classes at inference time. *(p.1)* Self-supervised audio models reduce class-label dependence, but without natural-language supervision they still lack flexible semantic class prediction. *(p.1)* CLAP addresses this by aligning audio with natural language descriptions so arbitrary text labels or prompts can define classes at inference. *(p.1-p.2)*

## Key Contributions
- Introduces Contrastive Language-Audio Pretraining (CLAP), a two-encoder audio-text model trained on audio-caption pairs with contrastive learning. *(p.1-p.2)*
- Uses 128,010 audio-text pairs from FSD50K, ClothoV2, AudioCaps, and MACS rather than relying on class labels. *(p.2, p.7)*
- Demonstrates zero-shot prediction by embedding candidate class prompts and testing audio in the same multimodal space, then using cosine similarity and softmax/sigmoid conversion for classification. *(p.2)*
- Evaluates on 16 downstream tasks across 8 domains: sound event classification, music, instrument classification, acoustic scene classification, emotion recognition, keyword spotting, vocal sound classification, and speaker counting. *(p.2-p.3, p.7-p.8)*
- Reports zero-shot state-of-the-art on established sound event classification datasets and supervised state-of-the-art on five tasks. *(p.3-p.4)*
- Shows prompt wording matters: for ESC-50, "this is a sound of [class label]" reaches 0.826 accuracy versus 0.786 for "i can hear [class label]". *(p.4)*

## Study Design
- **Type:** Multimodal representation-learning system paper with zero-shot and supervised downstream evaluation. *(p.1-p.4)*
- **Population:** 128,010 audio-text pairs from four caption datasets and 16 downstream audio datasets across 8 task domains. *(p.2-p.3, p.7-p.8)*
- **Intervention(s):** Contrastively trained audio/text encoders with projection layers into a 1024-dimensional joint embedding space. *(p.2-p.3)*
- **Comparator(s):** Random baseline, zero-shot literature benchmark, supervised best literature benchmark, YAMNet, OpenL3, Wav2CLIP, PANN, Wav2Vec2, CLAP feature extraction, and CLAP fine-tuning. *(p.3, p.9)*
- **Primary endpoint(s):** Accuracy for most tasks; mAP for FSD50K and AudioSet; F1 for DCASE2017 Task 4 in Table 1. *(p.3)*
- **Secondary endpoint(s):** Average zero-shot score under encoder-freezing conditions, ESC-50 prompt sensitivity, batch-size effect on zero-shot performance, and AudioSet-as-training-data experiment. *(p.4, p.8)*
- **Follow-up:** Not longitudinal; cross-validation and train/validation/test splits are used according to each downstream dataset. *(p.7-p.8)*

## Methodology
CLAP receives a batch of paired audio and text. Processed audio is represented as `X_a` with shape `F x T`, where `F` is the number of spectral components such as mel bins and `T` is the number of time bins. Text is represented as `X_t`. Each paired batch item is passed through an audio encoder `f_a(.)` and text encoder `f_t(.)`, then each representation is projected into a shared `d`-dimensional multimodal space by learnable linear projections `L_a` and `L_t`. *(p.2)*

Similarity is computed as a temperature-scaled matrix product between text and audio embeddings. The resulting `N x N` matrix has `N` correct diagonal pairs and `N^2 - N` incorrect off-diagonal pairs. Training uses symmetric cross entropy over the text and audio axes. *(p.2)* At inference for zero-shot classification, class labels are converted into natural-language prompts, class-prompt text embeddings are compared against testing audio embeddings by cosine similarity, and logits are turned into probabilities with softmax for binary/multiclass tasks or sigmoid for multilabel tasks. *(p.2)*

The audio encoder is CNN14 from PANNs with 80.8 million parameters and a 2048-dimensional embedding, pretrained with 2 million AudioSet clips. The text encoder is BERT base uncased from HuggingFace with 110 million parameters; the max text sequence length is limited to 100 characters, and the final-layer `[CLS]` token gives a 768-dimensional text embedding. Audio and text embeddings are projected into a 1024-dimensional common space. *(p.3)*

Preprocessing uses log-mel spectrograms at 44.1 kHz, hop size 320, window size 1024, 64 mel bins from 50-8000 Hz, and random 5-second contiguous training segments with zero padding if shorter. Captions are not altered, and audio/text pairs are randomly sampled during training. *(p.3)* Training unfreezes both encoders for 40 epochs using Adam, initial learning rate 1e-3, reduce-on-plateau factor 1e-1 with patience 10, PyTorch Distributed Data Parallel, 16 GB V100 GPUs, and scaling from 8 to 24 GPUs. The temperature parameter `tau` is learnable, initialized to 0.007, and logits scaled by `tau` are clipped to maximum 100 to prevent instability. *(p.3)*

For supervised feature extraction, CLAP is frozen and a classifier with one or three fully connected layers is trained with Adam, learning rate 1e-3, for 30 epochs. For supervised fine-tuning, the audio encoder and attached classifier are unfrozen and trained with Adam, learning rate 1e-4, for 30 epochs. The authors did not grid-search hyperparameters because of compute constraints. *(p.3)*

## Key Equations / Statistical Models

$$
\hat{X}_a = f_a(X_a); \hat{X}_t = f_t(X_t)
$$

Where `f_a` is the audio encoder, `f_t` is the text encoder, `X_a` is audio input, `X_t` is text input, `\hat{X}_a in R^{N x V}`, and `\hat{X}_t in R^{N x U}` for batch size `N`. *(p.2)*

$$
E_a = L_a(X_a); E_t = L_t(X_t)
$$

Where `E_a in R^{N x d}`, `E_t in R^{N x d}`, and `L_a`, `L_t` are learnable linear projections into the shared multimodal dimension `d`. *(p.2)*

$$
C = \tau * (E_t \cdot E_a^T)
$$

Where `C in R^{N x N}` is the similarity matrix and `tau` is the learnable temperature/logit-scaling parameter; the diagonal contains the correct pairs. *(p.2)*

$$
\mathcal{L} = 0.5 * (\ell_{text}(C) + \ell_{audio}(C))
$$

Where the total loss is the average of text-axis and audio-axis cross entropy over the similarity matrix. *(p.2)*

$$
\ell_k = -\frac{1}{N}\sum_{i=0}^{N}\log diag(softmax(C))
$$

Where `k` indexes text or audio axis loss and the diagonal term corresponds to the correct paired item after softmax. *(p.2)*

## Parameters

| Name | Symbol | Units | Default | Range | Page | Notes |
|------|--------|-------|---------|-------|------|-------|
| Training audio-text pairs | N | pairs | 128,010 | - | p.2, p.7 | Sum of FSD50K, ClothoV2, AudioCaps, and MACS pairs. |
| Unique training audios | - | audios | 90,947 | - | p.7 | Table 4 total. |
| Unique captions | - | captions | 128,010 | - | p.7 | Table 4 total. |
| Audio sample rate | - | Hz | 44,100 | - | p.3 | Log-mel preprocessing. |
| STFT hop size | - | samples | 320 | - | p.3 | Paper says "secs" but context is samples. |
| STFT window size | - | samples | 1024 | - | p.3 | Log-mel preprocessing. |
| Mel bins | F | bins | 64 | - | p.3 | Spectral components. |
| Mel frequency range | - | Hz | 50-8000 | - | p.3 | Lower/upper mel range. |
| Training audio crop length | - | s | 5 | - | p.3 | Random contiguous segment; pad if shorter. |
| CNN14 parameters | - | parameters | 80.8M | - | p.3 | Audio encoder from PANNs. |
| CNN14 embedding size | - | dimensions | 2048 | - | p.3 | Audio encoder output before CLAP projection. |
| BERT parameters | - | parameters | 110M | - | p.3 | BERT base uncased. |
| Max text sequence length | - | characters | 100 | - | p.3 | For computation efficiency. |
| BERT text embedding size | - | dimensions | 768 | - | p.3 | Final-layer `[CLS]`. |
| Shared projection dimension | d | dimensions | 1024 | - | p.3 | Joint multimodal embedding size. |
| Temperature initialization | tau | - | 0.007 | learnable | p.3 | Logit scale temperature. |
| Max clipped scaled logit | - | - | 100 | - | p.3 | Prevents training instability. |
| CLAP training epochs | - | epochs | 40 | - | p.3 | Both encoders unfrozen. |
| CLAP initial learning rate | - | - | 1e-3 | - | p.3 | Adam optimizer. |
| LR plateau reduction | - | factor | 1e-1 | - | p.3 | Patience 10. |
| GPU type | - | - | 16 GB V100 | 8-24 GPUs | p.3, p.8 | Distributed training and batch-size analysis. |
| Supervised feature LR | - | - | 1e-3 | - | p.3 | Adam, 30 epochs. |
| Supervised fine-tune LR | - | - | 1e-4 | - | p.3 | Adam, 30 epochs. |

## Effect Sizes / Key Quantitative Results

| Outcome | Measure | Value | CI | p | Population/Context | Page |
|---------|---------|-------|----|---|--------------------|------|
| ESC-50 zero-shot | accuracy | 0.826 | - | - | Table 1, CLAP(ZS) | p.3 |
| FSD50K zero-shot | mAP | 0.3024 | - | - | Table 1, CLAP(ZS) | p.3 |
| UrbanSound8K zero-shot | accuracy | 0.7324 | - | - | Table 1, CLAP(ZS) | p.3 |
| DCASE2017 Task 4 zero-shot | F1 | 0.300 | - | - | Table 1, CLAP(ZS) | p.3 |
| AudioSet zero-shot | mAP | 0.058 | - | - | Table 1, CLAP(ZS) | p.3 |
| GTZAN music/speech zero-shot | accuracy | 1.000 | - | - | Table 1, CLAP(ZS) | p.3 |
| GTZAN music genres zero-shot | accuracy | 0.252 | - | - | Table 1, CLAP(ZS) | p.3 |
| Mridangam stroke zero-shot | accuracy | 0.3447 | - | - | Table 1, CLAP(ZS) | p.3 |
| Mridangam tonic zero-shot | accuracy | 0.1965 | - | - | Table 1, CLAP(ZS) | p.3 |
| Beijing opera percussion zero-shot | accuracy | 0.4746 | - | - | Table 1, CLAP(ZS) | p.3 |
| TUT2017 zero-shot | accuracy | 0.2963 | - | - | Table 1, CLAP(ZS) | p.3 |
| CREMA-D zero-shot | accuracy | 0.1784 | - | - | Table 1, CLAP(ZS) | p.3 |
| RAVDESS zero-shot | accuracy | 0.1599 | - | - | Table 1, CLAP(ZS) | p.3 |
| Speech Commands zero-shot | accuracy | 0.1063 | - | - | Table 1, CLAP(ZS) | p.3 |
| Vocal Sound zero-shot | accuracy | 0.4945 | - | - | Table 1, CLAP(ZS) | p.3 |
| LibriCount zero-shot | accuracy | 0.1788 | - | - | Table 1, CLAP(ZS) | p.3 |
| ESC-50 supervised fine-tune | accuracy | 0.9670 | - | - | CLAP(Best) | p.3, p.9 |
| GTZAN music/speech supervised | accuracy | 1.000 | - | - | CLAP(Best) | p.3, p.9 |
| GTZAN music genre supervised | accuracy | 0.9130 | - | - | CLAP(Best) | p.3, p.9 |
| Mridangam stroke supervised | accuracy | 0.9794 | - | - | CLAP(Best) | p.3, p.9 |
| Vocal Sound supervised | accuracy | 0.9795 | - | - | CLAP(Best) | p.3, p.9 |
| Encoder freezing best average ZS | Avg. ZS score / ESC-50 | 0.3265 / 0.826 | - | - | Both encoders unfrozen | p.4 |
| Encoder freezing worst average ZS | Avg. ZS score / ESC-50 | 0.2809 / 0.5555 | - | - | Both encoders frozen | p.4 |
| ESC-50 best prompt | accuracy | 0.826 | - | - | "this is a sound of [class label]" | p.4 |
| ESC-50 weakest tested prompt | accuracy | 0.786 | - | - | "i can hear [class label]" | p.4 |
| AudioSet text-pair experiment | ESC-50 accuracy | 0.6715 | - | - | Adding about 1.7M AudioSet pairs dropped from 0.826 | p.8 |
| AudioSet text-pair experiment | US8K accuracy | 0.7093 | - | - | Dropped from 0.7324 | p.8 |
| AudioSet text-pair experiment | Speech Commands V2 accuracy | 0.150 | - | - | Improved from about 0.100 | p.8 |

## Methods & Implementation Details
- For zero-shot sound event classification, use the prompt template `This is a sound of [class label]`; for emotion recognition, use `this person is feeling [class label]`; for keyword spotting, use only the keyword; for speaker counting, use `[number between 0-10] persons speaking`. *(p.3)*
- Batch sampling is random over paired audio/text records; captions are not modified during training. *(p.3)*
- `C` has diagonal positives and off-diagonal negatives, so batch size affects negative diversity; appendix C.1 reports performance improves from batch size 32 to 256 but drops at 768. *(p.2, p.8)*
- For CLAP supervised evaluation, no hyperparameter grid search was performed, so reported CLAP(Best) numbers are not necessarily fully tuned. *(p.3)*
- The PANN CNN14 encoder is the audio backbone, so CLAP inherits PANN preprocessing/representation strengths and any bias from AudioSet supervised pretraining. *(p.3, p.6)*
- The authors tried adding about 1.7M AudioSet-derived title/class-label text pairs but zero-shot performance dropped overall, likely because YouTube titles/descriptions often describe the whole video rather than the acoustic segment. *(p.8)*

## Figures of Interest
- **Fig. 1 (p.2):** CLAP pretraining and zero-shot inference. Audio/text pairs enter separate encoders; pairwise similarities train a diagonal contrastive objective; at inference, class prompts and testing audio are embedded and compared.
- **Fig. 2 (p.8):** Batch size effect on zero-shot performance: increasing batch size helps through 256 but performance decreases at 768.
- **Table 1 (p.3):** Main zero-shot and supervised results across 16 downstream datasets.
- **Table 2 (p.4):** Freezing/unfreezing audio/text encoders; unfreezing both is best, freezing both is worst.
- **Table 3 (p.4):** ESC-50 prompt wording sensitivity.
- **Table 4 (p.7):** Training-pair sources and counts.
- **Table 5 (p.8):** Downstream dataset file counts, durations, classes, metrics, and evaluation setups.
- **Table 6 (p.9):** Supervised feature extraction and fine-tuning versus YAMNet, OpenL3, Wav2CLIP, PANN, and Wav2Vec2.
- **Table 7 (p.9):** Raw caption examples from ClothoV2, AudioCaps, FSD50K, and MACS.

## Results Summary
CLAP zero-shot is strongest on sound event classification and some music/vocal categories, reaching ESC-50 accuracy 0.826, UrbanSound8K accuracy 0.7324, FSD50K mAP 0.3024, and GTZAN music/speech accuracy 1.0. *(p.3-p.4)* It is weaker on human speech/emotion tasks, such as CREMA-D 0.1784, RAVDESS 0.1599, and Speech Commands 0.1063, because the caption data has less human-speech semantic coverage. *(p.3-p.4)* In supervised settings, CLAP reaches state-of-the-art on five tasks, including ESC-50 0.9670, GTZAN music/speech 1.0, GTZAN music genre 0.9130, Mridangam stroke 0.9794, and Vocal Sound 0.9795. *(p.3-p.4, p.9)* Prompt design and encoder unfreezing both matter materially for zero-shot transfer. *(p.4)*

## Limitations
CLAP underperforms on speech-heavy and emotion tasks because training captions mostly describe sound events, acoustic scenes, actions, and objects rather than speech content or context. *(p.4)* It trains with only 128k audio-text pairs, far fewer than comparable vision-language models, and the authors identify larger/better audio-text datasets as future work. *(p.4, p.8)* Public AudioSet title/class-label pseudo-pairs degraded performance overall, showing noisy large-scale text is not automatically useful. *(p.8)* Hyperparameters were not grid-searched due to compute constraints. *(p.3)* Batch size 768 unexpectedly dropped zero-shot performance, so the scaling behavior remains unsettled. *(p.8)*

## Arguments Against Prior Work
- Class-label audio systems are inflexible because they can predict only predefined categories and require labeled audio to train new tasks. *(p.1)*
- Self-supervised learning reduces label dependence but excludes semantic knowledge from natural language, so it cannot directly support flexible class names. *(p.1)*
- Existing audio-language or audio-visual systems such as Wav2CLIP and AudioCLIP either distill from CLIP or rely on AudioSet class labels rather than directly learning from audio and natural-language captions. *(p.1)*
- AudioSet-derived text from titles/class labels can be noisy or mismatched to the actual acoustic segment, and adding many such pairs hurt zero-shot performance. *(p.8)*

## Design Rationale
- CLIP-style contrastive learning is chosen because it lets audio and natural-language text occupy one embedding space, enabling zero-shot class prediction. *(p.1-p.2)*
- Symmetric text-axis and audio-axis cross entropy trains both retrieval directions over the same similarity matrix. *(p.2)*
- CNN14 is selected as audio encoder to compare fairly against prior state-of-the-art models and because it is already pretrained on 2M AudioSet clips. *(p.3)*
- BERT base uncased provides the text encoder, with `[CLS]` as a compact text embedding. *(p.3)*
- Prompt templates are used to bridge the distribution gap between natural caption sentences and downstream datasets whose classes are often short labels. *(p.3-p.4)*

## Testable Properties
- A reproduced zero-shot CLAP setup with the paper's prompt should reach roughly ESC-50 0.826 and US8K 0.7324 accuracy. *(p.3-p.4)*
- Replacing `This is a sound of [class label]` with `i can hear [class label]` should reduce ESC-50 zero-shot accuracy from 0.826 to about 0.786. *(p.4)*
- Freezing both encoders during CLAP training should reduce average zero-shot score to about 0.2809 and ESC-50 to 0.5555. *(p.4)*
- Unfreezing both encoders should be best among the four freezing combinations, with average zero-shot score about 0.3265 and ESC-50 0.826. *(p.4)*
- Adding noisy AudioSet title/class-label text pairs should not be assumed beneficial; in the paper it reduced ESC-50 from 0.826 to 0.6715 and US8K from 0.7324 to 0.7093. *(p.8)*

## Relevance to Project
CLAP is relevant to `audioprint` as a semantic audio embedding and query-by-text/class-label layer, not as an exact fingerprinting algorithm. It can help classify or cluster candidate audio matches, add natural-language search over a library, or provide a broad semantic prefilter before exact fingerprint verification. The paper also warns that semantic audio-language embeddings may be weak on speech/emotion or exact identity tasks unless the training text covers those acoustic phenomena.

## Open Questions
- [ ] Whether CLAP embeddings are stable enough for near-duplicate or exact audio retrieval, or whether they collapse distinctions that matter for fingerprinting. *(p.1-p.4)*
- [ ] Whether CLAP should be used only as a semantic prefilter followed by classical landmark or learned exact retrieval. *(p.1-p.4)*
- [ ] Whether larger modern audio-text corpora would eliminate the speech/emotion weakness observed here. *(p.4, p.8)*
- [ ] Whether prompt ensembling would improve zero-shot behavior over the single templates tested. *(p.4)*

## Related Work Worth Reading
- PANNs/CNN14 because CLAP uses it as the audio encoder. *(p.3, ref. 23)*
- AudioSet because both PANNs and CLAP rely on it for audio representation or labels. *(p.5, ref. 11)* -> NOW IN COLLECTION: [Audio Set: An Ontology and Human-Labeled Dataset for Audio Events](../Gemmeke_2017_AudioSetOntologyHuman-labeled/notes.md)
- Wav2CLIP and AudioCLIP for neighboring audio-language/audio-visual representation approaches. *(p.1, p.5, refs. 9-10)* -> NOW IN COLLECTION: [AudioCLIP: Extending CLIP to Image, Text and Audio](../Guzhov_2021_AudioCLIPExtendingCLIPImage/notes.md)
- CLIP because CLAP directly adapts its natural-language contrastive supervision idea to audio. *(p.1, p.5, ref. 6)*

## Collection Cross-References

### Already in Collection
- [PANNs: Large-Scale Pretrained Audio Neural Networks for Audio Pattern Recognition](../Kong_2019_PANNsLarge-ScalePretrainedAudio/notes.md) - cited as the CNN14 audio encoder source; CLAP uses PANNs' AudioSet-pretrained 80.8M-parameter, 2048-dimensional audio backbone before projecting into the audio-text embedding space.

### New Leads (Not Yet in Collection)
- Radford et al. (2021) - "Learning transferable visual models from natural language supervision" - CLIP training precedent that CLAP adapts to audio.
- Wu et al. (2022) - "Wav2CLIP: Learning robust audio representations from CLIP" - neighboring audio representation approach that distills from CLIP.
- Fonseca et al. (2022), Drossos et al. (2020), Kim et al. (2019), and Martin-Morato and Mesaros (2021) - FSD50K, Clotho, AudioCaps, and MACS, the datasets used to build CLAP's 128k audio-text training pairs.

### Now in Collection (previously listed as leads)
- [Audio Set: An Ontology and Human-Labeled Dataset for Audio Events](../Gemmeke_2017_AudioSetOntologyHuman-labeled/notes.md) - Defines the large audio-event ontology and corpus behind the AudioSet-pretrained PANN/CNN14 backbone reused by CLAP; also explains why AudioSet-derived title/class pseudo-text can be noisy segment supervision.
- [AudioCLIP: Extending CLIP to Image, Text and Audio](../Guzhov_2021_AudioCLIPExtendingCLIPImage/notes.md) - Neighboring ICASSP 2022 image-text-audio model that relies on AudioSet class labels and ESResNeXt to align audio with CLIP, contrasting with CLAP's direct natural-language caption supervision.

### Supersedes or Recontextualizes
- [PANNs: Large-Scale Pretrained Audio Neural Networks for Audio Pattern Recognition](../Kong_2019_PANNsLarge-ScalePretrainedAudio/notes.md) - CLAP does not supersede PANNs; it reuses PANNs as the audio encoder and adds natural-language supervision plus zero-shot class prediction.

### Cited By (in Collection)
- [Large-Scale Contrastive Language-Audio Pretraining with Feature Fusion and Keyword-to-Caption Augmentation](../Wu_2022_Large-scaleContrastiveLanguage-AudioPretraining/notes.md) - cites CLAP as an earlier audio-language contrastive model and expands the recipe with larger audio-text data, HTSAT/RoBERTa encoder selection, feature fusion, and keyword-to-caption augmentation.

### Conceptual Links (not citation-based)
- [Look, Listen, and Learn More: Design Choices for Deep Audio Embeddings](../Cramer_2019_LookListenLearnMore/notes.md) - Strong connection: both evaluate large-scale learned audio embeddings for transfer; Cramer studies self-supervised audio-visual correspondence and design choices, while CLAP aligns audio with text for zero-shot semantic prediction.
- [CDPAM: Contrastive Learning for Perceptual Audio Similarity](../Manocha_2021_CDPAMContrastiveLearningPerceptual/notes.md) - Moderate connection: both train contrastive audio embeddings, but CDPAM optimizes perceptual distance and separates acoustic/content factors while CLAP aligns audio with natural language for class prediction.
- [Neural Audio Fingerprint for High-Specific Audio Retrieval Based on Contrastive Learning](../Chang_2020_NeuralAudioFingerprintHigh-specific/notes.md) - Moderate connection: both use contrastive learning to produce audio embeddings, but Chang targets exact segment retrieval with MIPS and CLAP targets semantic audio-text classification.

---

**See also:** [Large-Scale Contrastive Language-Audio Pretraining with Feature Fusion and Keyword-to-Caption Augmentation](../Wu_2022_Large-scaleContrastiveLanguage-AudioPretraining/notes.md) - Recontextualizes CLAP by testing larger audio-text data, HTSAT/RoBERTa encoders, feature fusion for variable-length audio, and keyword-to-caption augmentation for weak labels.
