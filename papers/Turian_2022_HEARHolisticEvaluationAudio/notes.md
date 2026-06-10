---
title: "HEAR: Holistic Evaluation of Audio Representations"
authors: "Joseph Turian, Jordie Shier, Humair Raj Khan, Bhiksha Raj, Björn W. Schuller, Christian J. Steinmetz, Colin Malloy, George Tzanetakis, Gissel Velarde, Kirk McNally, Max Henry, Nicolas Pinto, Camille Noufi, Christian Clough, Dorien Herremans, Eduardo Fonseca, Jesse Engel, Justin Salamon, Philippe Esling, Pranay Manocha, Shinji Watanabe, Zeyu Jin, Yonatan Bisk"
year: 2022
venue: "Proceedings of Machine Learning Research / HEAR 2021"
doi_url: "https://arxiv.org/abs/2203.03022"
pages: 29
---

# HEAR: Holistic Evaluation of Audio Representations

## One-Sentence Summary
HEAR defines a reusable benchmark/API for comparing frozen audio representations across 19 downstream tasks from 16 datasets, covering speech, environmental sound, music, timestamp prediction, few-shot-like low-resource settings, and open/secret challenge splits. *(p.1-p.11, p.22-p.29)*

## Problem Addressed
Audio representation learning lacks a broad, reproducible evaluation suite analogous to GLUE/SuperGLUE/VTAB. Prior audio shared tasks often require custom tooling, YouTube scraping, closed-access datasets, or task-specific evaluation code, making it hard to know which representation transfers to a novel audio task. *(p.2, p.5)*

## Key Contributions
- Defines the HEAR benchmark and NeurIPS 2021 shared challenge: five open tasks and fourteen secret tasks, all using the same representation API and frozen embeddings. *(p.2, p.6)*
- Packages datasets in a common format with standard splits, human-readable metadata, and tarball distribution to reduce engineering effort and dataset rot. *(p.2, p.11)*
- Evaluates 29 models from 13 external teams on 19 tasks across speech, environmental audio, music, and cross-domain tasks. *(p.1, p.11)*
- Shows that task categories are fragile: some tasks that seem similar do not correlate in practice, and unusual/few-shot audio tasks expose gaps in existing pretraining regimes. *(p.9-p.11)*
- Reports model/task heatmaps, normalized score t-SNEs, task-task correlations, model-model correlations, and a model property table with input type, pretraining data, parameter counts, embedding dimensions, and embedding time. *(p.8-p.10, p.25-p.28)*

## Study Design
- **Type:** Benchmark/shared-task evaluation of frozen audio embeddings with shallow downstream predictors. *(p.5-p.6)*
- **Population:** 29 evaluated models, including three baseline models and 13 external teams' submissions. *(p.6-p.8, p.25)*
- **Intervention(s):** Each model supplies scene and/or timestamp embeddings through a common HEAR-compatible API; no representation fine-tuning is used. *(p.5-p.6, p.29)*
- **Comparator(s):** Models are compared per downstream task; summary views normalize per task but the authors discourage reducing all results to one single score. *(p.8-p.9)*
- **Primary endpoint(s):** Task-specific metrics such as accuracy, mAP, AUROC, pitch accuracy, and onset FMS. *(p.22)*
- **Follow-up:** The paper frames longitudinal studies as enabled by the open evaluation code, models, and datasets. *(p.1, p.11)*

## Methodology
HEAR evaluates frozen audio embeddings. For scene-based tasks, a model embeds an entire clip or clip-level representation that is passed to a shallow downstream MLP. For timestamp-based tasks, regular-interval frame embeddings are treated as sequence labels and postprocessed into event intervals when needed. Fine-tuning can improve downstream performance but is intentionally not part of the benchmark, keeping evaluation code in PyTorch regardless of whether the embedding model was implemented in TensorFlow or PyTorch. *(p.5-p.6)*

All relevant datasets are preprocessed to common sample rates: 16000, 22050, 32000, and 44100 Hz. Clip lengths are fixed where possible, training splits are predefined, and datasets are packaged with human-readable metadata. Open tasks were Speech Commands v2 full/5h, NSynth Pitch 50h/5h, and DCASE 2016 Task 2. *(p.6)*

## Key Equations / Statistical Models
No central mathematical model is introduced. The benchmark uses standard downstream predictors and score normalization:

$$
z_{m,t} = \frac{s_{m,t} - \mu_t}{\sigma_t}
$$

Where `s_{m,t}` is model `m`'s score on task `t`, and scores are standardized to zero mean and unit variance within each task for summary figures. The authors then Winsorize/clamp standardized scores to variance within `[-1, +1]` to reduce the effect of extreme task-specific scores in inter-task comparison. *(p.9)*

## Parameters

| Name | Symbol | Units | Default | Range | Page | Notes |
|------|--------|-------|---------|-------|------|-------|
| Evaluated models | - | models | 29 | - | 1, 11 | 13 external teams plus baselines. |
| Downstream tasks | - | tasks | 19 | - | 1, 2, 22 | From 16 datasets. |
| Open challenge tasks | - | tasks | 5 | - | 2, 6 | Speech Commands v2 full/5h, NSynth Pitch 50h/5h, DCASE 2016 Task 2. |
| Secret tasks | - | tasks | 14 | - | 2, 6 | Withheld during challenge evaluation. |
| Common sample rates | - | Hz | - | 16000, 22050, 32000, 44100 | 6 | Preprocessed dataset sample-rate variants. |
| HEAR API wrapping effort | - | lines of code | ~75 | - | 5 | Approximate code needed to wrap existing models. |
| Timestamp postprocessing median filter | - | ms | 250 | - | 23, 29 | Used for DCASE/timestamp validation. |
| Timestamp event duration candidates | - | ms | 125 or 250 | 125-250 | 23, 29 | Selected at each validation step to maximize onset-only event FMS. |
| Maximum downstream epochs | - | epochs | 500 | - | 29 | Early-stopped. |
| Validation check interval | - | epochs | 3 | 3 or 10 | 29 | DCASE 2016 Task 2 checked every 10 epochs. |
| Early stopping patience | - | validation steps | 20 | - | 29 | Stop if no validation improvement. |
| Deterministic grid points used | - | grid points | 8 | 8 of 16 | 29 | Selected deterministic random grid points. |
| Hidden layer counts | - | layers | - | 1-2 | 29 | Hyperparameter table. |
| Hidden dimension | - | units | 1024 | - | 29 | Hyperparameter table. |
| Dropout | - | probability | 0.1 | - | 29 | Hyperparameter table. |
| Learning rates | - | - | - | 3.2e-3, 1e-3, 3.2e-4, 1e-4 | 29 | Hyperparameter table. |
| Batch size | - | examples | 1024 | - | 29 | Hyperparameter table. |
| Optimizer | - | - | Adam | - | 29 | Hyperparameter table. |
| Speech Commands clip duration | - | seconds | 1.0 | - | 22 | Full: 100,503 clips; 5h: 22,890 clips. |
| NSynth Pitch duration | - | seconds | 4.0 | - | 22 | 50h: 49,060 clips; 5h: 5,000 clips. |
| DCASE 2016 Task 2 duration | - | seconds | 120.0 | - | 22 | Timestamp, multilabel, 72 clips. |
| FSD50K clip duration | - | seconds | variable | 0.3-30.0 | 22, 23 | 51,185 clips, mAP metric. |
| Beehive States duration | - | seconds | 600.0 | - | 22, 23 | Longest audio clips in HEAR. |
| Gunshot Triangulation clips | - | clips | 88 | - | 22, 23 | Smallest dataset in HEAR; seven folds. |
| MAESTRO 5h duration | - | seconds | 120.0 | - | 22, 24 | Timestamp transcription with onset FMS. |

## Effect Sizes / Key Quantitative Results

| Outcome | Measure | Value | CI | p | Population/Context | Page |
|---------|---------|-------|----|---|--------------------|------|
| Non-deterministic downstream rerun stability | median 95% CI | 2.5e-3 | - | - | Model weights and hyperparameter grid points selected non-deterministically | 8 |
| CP-JKU PaSST on FSD50K | mAP | 0.641 | - | - | New state of the art without fine-tuning | 9 |
| Most difficult timestamp/large scene tasks | runtime | up to 24 hours | - | - | One model-task pair on A100 GPU despite no fine-tuning | 11 |
| NSynth Pitch task correlation | task correlation | 0.97 | - | - | 5h vs 50h normalized scores | 27 |
| Speech Commands task correlation | task correlation | 0.95 | - | - | 5h vs full normalized scores | 27 |
| FSD50K vs GTZAN Genre correlation | task correlation | 0.98 | - | - | Normalized score task-task correlation | 27 |
| ESC-50 vs FSD50K correlation | task correlation | 0.96 | - | - | Normalized score task-task correlation | 27 |
| Mridangam Stroke vs Tonic correlation | task correlation | 0.86 | - | - | Normalized score task-task correlation | 27 |

## Evaluation Tasks

| Task | Embed Type | Predictor | Split | Duration (s) | Clips | Metric | Novel | Page |
|------|------------|-----------|-------|--------------|-------|--------|-------|------|
| DCASE 2016 Task 2 | timestamp | multilabel | TVT | 120.0 | 72 | Onset FMS | yes | 22 |
| NSynth Pitch 5h | scene | multiclass | TVT | 4.0 | 5000 | Pitch Acc. | yes | 22 |
| NSynth Pitch 50h | scene | multiclass | TVT | 4.0 | 49060 | Pitch Acc. | yes | 22 |
| Speech Commands 5h | scene | multiclass | TVT | 1.0 | 22890 | Accuracy | yes | 22 |
| Speech Commands full | scene | multiclass | TVT | 1.0 | 100503 | Accuracy | no | 22 |
| Beehive States | scene | multiclass | TVT | 600.0 | 576 | AUCROC | no | 22 |
| Beijing Opera Percussion | scene | multiclass | 5-fold | 4.77 | 236 | Accuracy | yes | 22-23 |
| CREMA-D | scene | multiclass | 5-fold | 5.0 | 7438 | Accuracy | no | 22-23 |
| ESC-50 | scene | multiclass | 5-fold | 5.0 | 2000 | Accuracy | no | 22-23 |
| FSD50K | scene | multilabel | TVT | 0.3-30.0 | 51185 | mAP | no | 22-23 |
| Gunshot Triangulation | scene | multiclass | 7-fold | 1.5 | 88 | Accuracy | yes | 22-23 |
| GTZAN Genre | scene | multiclass | 10-fold | 30.0 | 1000 | Accuracy | no | 22, 24 |
| GTZAN Music/Speech | scene | multiclass | 10-fold | 30.0 | 128 | Accuracy | no | 22, 24 |
| LibriCount | scene | multiclass | 5-fold | 5.0 | 5720 | Accuracy | no | 22, 24 |
| MAESTRO 5h | timestamp | multilabel | 5-fold | 120.0 | 185 | Onset FMS | yes | 22, 24 |
| Mridangam Stroke | scene | multiclass | 5-fold | 0.81 | 6977 | Accuracy | yes | 22, 24 |
| Mridangam Tonic | scene | multiclass | 5-fold | 0.81 | 6977 | Accuracy | yes | 22, 24 |
| Vocal Imitations | scene | multiclass | 3-fold | 11.26 | 5601 | mAP | yes | 22, 24 |
| VoxLingua107 Top10 | scene | multiclass | 5-fold | 18.64 | 972 | Accuracy | yes | 22, 24 |

## Model Families and Implementation Details
- Baselines: `wav2vec2` is a 1-D CNN plus positional transformer pretrained self-supervised on 100K hours of VoxPopuli speech; `CREPE` is a 1-D CNN pretrained for pitch tracking on 16 hours of synthesized music; `OpenL3` is a 2-D CNN pretrained by multimodal contrastive audio/video correspondence on 6K hours of AudioSet/YouTube content. *(p.6-p.7)*
- Submitted model examples include wav2vec2+DDSP, wav2vec2 music+speech, PaSST variants, PANNs, Wav2CLIP, gated MLPs over MFCCs, BYOL-S, HuBERT/wav2vec2/CREPE fusions, EfficientNet-B2, ViT, YAMNet, and Audio DBERT. *(p.7-p.8)*
- Table 3 records whether each model consumes raw audio or spectrograms, whether it is pretrained on speech/broad/music data, parameter count, scene/timestamp embedding dimensions, and Speech Commands V2 embedding time. *(p.25)*
- Large GURA fused models reach roughly 1.0B-1.339B parameters, while small MLP entrants have 0.2M-0.4M parameters; embedding dimensions range from 8 timestamp dimensions for IUT-CSE MLP audio to 15,360 scene dimensions for one GURA fused model. *(p.25)*
- Embedding time is not treated as a full performance picture because some submitted wrappers did not optimize simple batching; CREPE and GURA wrappers are explicitly noted as not exploiting GPU batch parallelism. *(p.25)*

## Downstream Training Details
- For scene multiclass tasks, the final layer is softmax with cross-entropy loss. *(p.29)*
- For scene multilabel tasks and multilabel frame reductions of timestamp tasks, the final layer is sigmoid with cross-entropy loss. *(p.29)*
- Validation monitors score, not loss. *(p.29)*
- Timestamp validation invokes a full CPU-based `sed_eval` run with 250 ms median filter and event duration candidates of 125 ms and 250 ms. *(p.29)*
- The same RNG seed is used for every model-task downstream training so grid points and weight initialization are identical. *(p.29)*
- Hyperparameter model selection uses validation score for early stopping and model choice. *(p.29)*

## Figures of Interest
- **Fig. 1 (p.10):** Heatmap of primary score for submitted models on each task; missing cells indicate GPU memory exhaustion or over-24-hour downstream training time.
- **Fig. 2 (p.26):** t-SNE visualizations of normalized task and model scores; missing normalized scores imputed with scikit-learn `multivariate IterativeImputer`.
- **Fig. 3 (p.27):** Task-task correlation matrix over normalized scores, showing strong correlations among broad semantic object tagging tasks and pitch tasks, plus negative correlations between pitch tasks and some semantic/environmental tasks.
- **Fig. 4 (p.28):** Model-model correlation matrix over normalized scores, showing clusters among GURA speech/fusion models and among broad AudioSet-like spectrogram models.

## Results Summary
The authors avoid a single global leaderboard because a single score strips out task-specific nuance. For summary plots, they normalize each task to compare task/model geometry and find common aggregation techniques highly correlated, settling on simple mean top-1 for presentation. *(p.8-p.9)*

Pitch tasks are best served by models with CREPE embeddings, as expected because pitch estimation requires pitch modeling and CREPE was trained for pitch. Semantic and speech models are not entirely pitch-agnostic: OpenL3 and wav2vec2 perform decently on pitch tasks. *(p.9)*

FSD50K and ESC-50 semantic-object tagging are strongly correlated, and GTZAN genre tagging also correlates strongly with them. PaSST models achieve FSD50K mAP 0.641 without fine-tuning, a reported new state of the art. *(p.9)*

Speech-related tasks form a rough gradient: LibriCount and Vocal Imitations are similar to CREMA-D emotion detection, which is similar to VoxLingua107 language ID, which correlates with Speech Commands. Strong speech models do best in this region. *(p.11)*

Several tasks break simple pretraining stories: DCASE 2016 Task 2 seems similar to FSD50K/ESC-50 a priori but does not behave that way; Gunshot Triangulation has only 88 instances; Beijing Opera and Mridangam are non-Western music tasks; the authors characterize the benchmark's contribution on these as negative evidence that no obvious current pretraining data attacks them. *(p.11)*

## Limitations
- HEAR does not fine-tune representations; it isolates frozen embedding transfer and therefore does not measure full task-specific modeling potential. *(p.5-p.6)*
- Timestamp tasks can be CPU-gated by `sed_eval` validation and sometimes require up to 24 hours for one model-task pair on an A100 GPU. *(p.11, p.29)*
- Some submitted model runtime results are affected by wrapper optimization quality, so embedding time is not a full efficiency comparison. *(p.25)*
- GTZAN Genre uses the common 10-fold evaluation but not the corrected artist-conditional splits, which can matter for leakage-sensitive music evaluation. *(p.24)*
- The central question remains unresolved: the paper does not identify a single general-purpose audio representation that performs as holistically as human hearing. *(p.1, p.11)*

## Arguments Against Prior Work
- Prior audio shared tasks such as MIREX, DCASE, and INTERSPEECH ComParE improved modeling but required substantial custom organizer/participant tooling. *(p.5)*
- SUPERB and Speech Commands v2 task activities focus heavily on speech processing, while HEAR targets speech, environmental sound, music, and odd boundary-crossing tasks. *(p.5)*
- HARES differs from HEAR because it has no few-shot tasks, no external submissions, no provided evaluation code/dataset links, and includes AudioSet/VoxCeleb tasks that require YouTube scraping. *(p.5)*
- YouTube-scraped datasets hurt reproducibility because videos can disappear unpredictably. *(p.5)*

## Design Rationale
- Freeze embeddings to allow a common downstream evaluation harness and make TensorFlow/PyTorch source implementation irrelevant to benchmark code. *(p.6)*
- Use open, preprocessed dataset tarballs to remove scraping, closed-access forms, and inconsistent preprocessing as confounds. *(p.2, p.11)*
- Include both easy/common tasks and unusual or low-resource tasks to reveal representation boundary failures rather than only establish SOTA on familiar datasets. *(p.2, p.11)*
- Retain per-task scores and correlation views because global averages hide which domains and task structures a model actually supports. *(p.8-p.9)*

## Testable Properties
- A HEAR-compatible model wrapper should require roughly tens of lines of boilerplate and expose embeddings through a common API, allowing model swaps by changing one line of code. *(p.2, p.5)*
- Downstream evaluation must keep representations frozen and use shallow MLP predictors rather than fine-tuning the encoder. *(p.5-p.6, p.29)*
- Scene multiclass tasks should use softmax plus cross-entropy; scene multilabel and reduced timestamp multilabel tasks should use sigmoid plus cross-entropy. *(p.29)*
- Timestamp postprocessing must use 250 ms median filtering and tune minimum event duration among 125 ms and 250 ms on validation. *(p.23, p.29)*
- Deterministic evaluation should use the same RNG seed across model-task downstream runs so grid points and initialization are identical. *(p.29)*
- Task-normalized summaries should standardize within each task and clamp/Winsorize extreme standardized scores for inter-task comparison. *(p.9)*

## Relevance to Project
HEAR is relevant to audioprint as an evaluation harness pattern and as a warning against claiming a single audio embedding is broadly useful from one retrieval or tagging benchmark. Its strongest direct use is to structure learned embedding evaluation around frozen representations, consistent dataset packaging, task-specific metrics, and explicit task clusters before deciding whether an embedding should complement exact fingerprinting.

## Open Questions
- [ ] Which HEAR-style tasks best predict usefulness for audio fingerprint reranking, cover matching, or degraded-query retrieval? *(p.9-p.11)*
- [ ] Should audioprint adopt frozen-embedding probes before training any project-specific embedding model? *(p.5-p.6, p.29)*
- [ ] Which modern post-2022 embeddings would dominate the HEAR task clusters without fine-tuning? *(p.1, p.11)*
- [ ] How should exact-identification metrics be combined with HEAR-like semantic/task transfer metrics? *(p.8-p.11)*

## Related Work Worth Reading
- SUPERB and Speech Commands v2 for speech-oriented representation benchmarks. *(p.5)*
- OpenL3, PANNs, PaSST, BYOL-A/BYOL-S, Wav2CLIP, HuBERT, wav2vec2, CREPE, YAMNet, and BEATs/PANNs-adjacent AudioSet models as embedding baselines or successors. *(p.6-p.8, p.25)*
- VTAB/GLUE/SuperGLUE/ERASER as benchmark design precedents from vision/NLP. *(p.2-p.5)*

## Collection Cross-References

### Already in Collection
- [Look, Listen, and Learn More: Design Choices for Deep Audio Embeddings](../Cramer_2019_LookListenLearnMore/notes.md) — cited as the OpenL3/L3-Net audio-video representation family; HEAR includes OpenL3 as a baseline and uses it as a broad-domain embedding comparator.
- [Audio Set: An Ontology and Human-Labeled Dataset for Audio Events](../Gemmeke_2017_AudioSetOntologyHuman-labeled/notes.md) — cited as the large-scale AudioSet source behind many pretrained embedding backbones evaluated in HEAR.
- [PANNs: Large-Scale Pretrained Audio Neural Networks for Audio Pattern Recognition](../Kong_2019_PANNsLarge-ScalePretrainedAudio/notes.md) — cited/evaluated through the CVSSP PANNs CNN14 submission and as a strong AudioSet-pretrained representation baseline.
- [Contrastive Learning of General-Purpose Audio Representations](../Saeed_2020_ContrastiveLearningGeneral-PurposeAudio/notes.md) — cited as a contrastive audio representation approach in the self-supervised training background.
- [BYOL for Audio: Self-Supervised Learning for General-Purpose Audio Representation](../Niizumi_2021_BYOLAudioSelf-SupervisedLearning/notes.md) — cited as BYOL-A, the audio adaptation behind the BYOL-S speech/audio representation lineage discussed by HEAR.
- [CNN Architectures for Large-Scale Audio Classification](../Hershey_2016_CNNArchitecturesLarge-ScaleAudio/notes.md) — cited in the representation-learning background as a CNN audio embedding architecture precedent.

### New Leads (Not Yet in Collection)
- SUPERB / Yang et al. (2021) — speech-focused benchmark complement to HEAR.
- PaSST / Koutini et al. (2021) — Patchout spectrogram transformer; HEAR reports strong FSD50K results for CP-JKU PaSST submissions.
- CREPE / Kim et al. (2018) — pitch-estimation representation that dominates pitch-sensitive HEAR tasks.
- OpenL3 / Cramer et al. implementation lineage — collected through the design-choice paper, but exact OpenL3 implementation details remain useful as a direct baseline lead.
- GTZAN critique / Sturm (2013) — important for interpreting HEAR's GTZAN Genre split caveat.

### Supersedes or Recontextualizes
- None identified.

### Cited By (in Collection)
- [CLAP: Learning Audio Concepts From Natural Language Supervision](../Elizalde_2022_CLAPLearningAudioConcepts/notes.md) — cites HEAR as a broad downstream audio-representation benchmark while CLAP evaluates audio-language transfer and zero-shot classification.

### Conceptual Links (not citation-based)
- [CLAP: Learning Audio Concepts From Natural Language Supervision](../Elizalde_2022_CLAPLearningAudioConcepts/notes.md) — HEAR supplies the benchmark philosophy for broad frozen-representation evaluation, while CLAP adds language-conditioned zero-shot audio evaluation and prompt sensitivity that HEAR does not cover.
- [Audio Embeddings as Teachers for Music Classification](../Wang_2023_AudioEmbeddingsTeachers/notes.md) — both treat pretrained embeddings as reusable structure; HEAR evaluates frozen embeddings across many tasks, while this paper distills teacher geometry into smaller music classifiers.
- [Zero-Shot Audio Classification via Semantic Embeddings](../Xie_2020_Zero-ShotAudioClassificationSemantic/notes.md) — HEAR emphasizes broad supervised probes over frozen embeddings; this paper probes label/semantic embedding alignment for zero-shot audio classes, a complementary evaluation axis.
