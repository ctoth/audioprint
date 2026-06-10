---
title: "Contrastive Learning of General-Purpose Audio Representations"
authors: "Aaqib Saeed, David Grangier, Neil Zeghidour"
year: 2021
venue: "ICASSP 2021"
doi_url: "https://doi.org/10.1109/ICASSP39728.2021.9413528"
pages: 5
---

# Contrastive Learning of General-Purpose Audio Representations

## One-Sentence Summary
COLA learns a transferable audio encoder by contrasting two randomly sampled segments from the same clip against segments from other clips, then transfers the frozen or fine-tuned encoder to nine speech, music, acoustic-scene, and animal-sound classification tasks *(p.1-p.4)*.

## Problem Addressed
Prior self-supervised audio systems often focused on speech, triplet mining, temporal-distance prediction, or future-latent prediction, and many depended on careful negative-example construction or assumptions about temporal proximity. COLA asks whether a simple instance-discrimination objective over general AudioSet clips can learn broad-purpose audio representations without speech-specific objectives or augmentation-heavy positive construction *(p.1-p.2)*.

## Key Contributions
- Defines COLA, a contrastive self-supervised audio method using two random segments from the same recording as positives and segments from different recordings in the same batch as negatives *(p.1-p.2)*.
- Uses log-compressed mel-filterbank inputs and an EfficientNet-B0 encoder with a bilinear projection-head similarity, then discards the projection head for downstream tasks *(p.2-p.3)*.
- Evaluates one pretrained embedding across nine downstream tasks spanning speaker ID, speech commands, acoustic scenes, birdsong, music/speech/noise, language ID, and musical instrument classification *(p.3)*.
- Reports that fine-tuned COLA averages 85.1% across the nine tasks, beating a supervised-from-scratch average of 83.9%, and frozen COLA averages 74.3% versus 29.1% for a random frozen encoder *(p.3)*.
- Shows bilinear similarity substantially outperforms cosine similarity and that pretraining batch size 1024 is best on average among 256, 512, 1024, and 2048 *(p.4)*.

## Study Design
- **Type:** Self-supervised representation learning with downstream benchmark transfer and ablation studies *(p.2-p.4)*.
- **Pretraining population/data:** AudioSet, described as 2 million 10-second YouTube audio excerpts with over 500 multi-label classes, used without labels *(p.3)*.
- **Intervention(s):** COLA pretraining on unlabeled AudioSet with random same-clip positive segment pairs and in-batch different-clip negatives *(p.2-p.3)*.
- **Comparator(s):** Random frozen encoder, fully supervised downstream training, CBoW, SG, TemporalGap, Triplet Loss, TRILL, cosine similarity, and batch-size variants *(p.3-p.4)*.
- **Primary endpoint(s):** Downstream test accuracy on nine datasets and average accuracy across tasks *(p.3-p.4)*.
- **Secondary endpoint(s):** Accuracy under frozen transfer, fine-tuning, similarity-function choice, and pretraining batch size *(p.3-p.4)*.

## Methodology
COLA samples two segments from the same audio clip, converts each raw waveform segment to log-compressed mel-filterbanks, and passes both through the same encoder `f`. A projection head `g` maps encoder embeddings into a space where a bilinear similarity is computed. The method maximizes agreement between same-clip segments while treating other same-batch clips as negatives. Downstream transfer uses the pretrained encoder with either a frozen linear classifier or full fine-tuning *(p.2)*.

## Key Equations / Statistical Models

$$
s(x, x') = g(f(x))^\top W g(f(x'))
$$

Where `x` and `x'` are audio segments, `f` is the encoder, `g` is a shallow projection head, and `W` contains bilinear comparison parameters. The encoder output is `h = f(x) in R^d`; the projection is `z = g(h)` *(p.2)*.

$$
\mathcal{L} = -\log \frac{\exp(s(x,x^+))}{\sum_{x^- \in \mathcal{X}^-(x)\cup\{x^+\}} \exp(s(x,x^-))}
$$

Where `x+` is the positive segment associated with anchor `x`, and `X-(x)` is the set of negative distractors. The authors use multi-class cross entropy over similarities and leverage multiple in-batch distractors rather than a memory bank *(p.2)*.

## Parameters

| Name | Symbol | Units | Default | Range | Page | Notes |
|------|--------|-------|---------|-------|------|-------|
| Pretraining corpus size | - | clips | 2,000,000 | 10 s excerpts | p.3 | AudioSet, unlabeled for COLA pretraining |
| AudioSet label count | - | classes | >500 | - | p.3 | Labels not used for self-supervised training |
| Mel filterbank count | N | bins | 64 | 60-7800 Hz | p.3 | Log-compressed mel-filterbank input |
| Analysis window | - | ms | 25 | - | p.3 | Feature extraction window |
| Hop size | - | ms | 10 | - | p.3 | Feature extraction hop |
| Frames per pretraining segment | T | frames | 96 | 960 ms | p.3 | Randomly selected for pretraining and downstream classifier training |
| Encoder architecture | f | - | EfficientNet-B0 | - | p.3 | 2D log-mel structure used without adjustment |
| Encoder embedding size | h | dimensions | 1280 | - | p.3 | Global max pooling on final encoder layer |
| Projection-head hidden units | - | units | 512 | - | p.3 | Fully connected layer with LayerNorm and tanh |
| Pretraining optimizer | - | - | Adam | - | p.3 | Used for all pretrained models |
| Pretraining learning rate | - | - | 1e-4 | - | p.3 | 500 epochs |
| Pretraining epochs | - | epochs | 500 | - | p.3 | All COLA models |
| Downstream classifier batch size | - | examples | 64 | - | p.3 | Linear downstream classifier training |
| Downstream classifier learning rate | - | - | 1e-3 | - | p.3 | Trained on random 960 ms segments |
| Evaluated pretraining batch sizes | - | examples | 1024 | 256-2048 | p.4 | 1024 is best average in Table 4 |
| Cosine temperature | tau | - | 0.2 | - | p.4 | Used only for cosine-similarity ablation |

## Effect Sizes / Key Quantitative Results

| Outcome | Measure | Value | CI | p | Population/Context | Page |
|---------|---------|-------|----|---|--------------------|------|
| Frozen COLA average | accuracy | 74.3% | - | - | 9 downstream tasks | p.3 |
| Fine-tuned COLA average | accuracy | 85.1% | - | - | 9 downstream tasks | p.3 |
| Supervised average | accuracy | 83.9% | - | - | Same tasks, supervised from scratch | p.3 |
| Random frozen encoder average | accuracy | 29.1% | - | - | Same tasks | p.3 |
| Speaker ID LBS | accuracy | 100.0% | - | - | Random, supervised, frozen COLA, and fine-tuned COLA all reach 100.0 except random 0.4 | p.3 |
| Speech Commands V1 fine-tuned COLA | accuracy | 98.1% | - | - | Table 1 | p.3 |
| Speech Commands V2 fine-tuned COLA | accuracy | 95.5% | - | - | Table 1 | p.3 |
| Acoustic scenes fine-tuned COLA | accuracy | 99.2% | - | - | Table 1 | p.3 |
| VoxCeleb speaker ID fine-tuned COLA | accuracy | 37.7% | - | - | Table 1 | p.3 |
| Birdsong detection fine-tuned COLA | accuracy | 80.2% | - | - | Table 1 | p.3 |
| Music/speech/noise fine-tuned COLA | accuracy | 99.4% | - | - | Table 1 | p.3 |
| Language ID fine-tuned COLA | accuracy | 82.9% | - | - | Table 1 | p.3 |
| Music instrument fine-tuned COLA | accuracy | 73.0% | - | - | Table 1 | p.3 |
| COLA non-TRILL average | accuracy | 82.5% | - | - | Compared with CBoW 66.25, SG 66.0, TemporalGap 64.3, Triplet 64.4 | p.4 |
| COLA vs TRILL average on TRILL tasks | accuracy | 57.6% | - | - | TRILL average 59.9; TRILL is speech-only pretraining | p.4 |
| Bilinear similarity average | accuracy | 74.3% | - | - | Frozen downstream classifiers | p.4 |
| Cosine similarity average | accuracy | 67.2% | - | - | Same setting, tau = 0.2 | p.4 |
| Best batch-size average | accuracy | 74.3% | - | - | Batch size 1024 | p.4 |
| Batch size 2048 average | accuracy | 72.2% | - | - | Larger batch worsens most cases | p.4 |

## Methods & Implementation Details
- Sample positive segment pairs from the same audio clip; treat all other segments in the current training batch as negatives for each anchor *(p.2)*.
- Pairing each example with every other anchor in the batch avoids maintaining a MoCo-style memory bank and lets the method reuse batch examples as both positives and negatives *(p.2)*.
- Reshuffle data every training epoch so a given audio segment sees diverse positive and negative pairings over training *(p.2)*.
- Use log-compressed mel-filterbanks with 25 ms windows, 10 ms hop, 64 mel bins over 60-7800 Hz, and 96 frames per 960 ms segment *(p.3)*.
- Use EfficientNet-B0 as a lightweight 2D convolutional encoder over mel-filterbanks, followed by global max pooling to produce a 1280-dimensional embedding *(p.3)*.
- Projection head is a fully connected layer with 512 units, Layer Normalization, and tanh activation; discard the projection head for downstream tasks *(p.3)*.
- Pretrain with Adam, learning rate 1e-4, for 500 epochs; train downstream linear classifiers with batch size 64 and learning rate 1e-3 *(p.3)*.
- For downstream evaluation on entire sequences, split each sequence into non-overlapping 960 ms segments, run encoder plus classifier on each, and average predictions *(p.3)*.

## Figures of Interest
- **Fig. 1 (p.2):** End-to-end COLA pipeline: sample pair generation from a large unlabeled audio dataset, shared encoder/projection-head contrastive training, then frozen or fine-tuned downstream classifiers.
- **Table 1 (p.3):** Main downstream comparison for random initialization, supervised training, frozen COLA, and fine-tuned COLA.
- **Table 2 (p.4):** Linear-classifier comparison against CBoW, SG, TemporalGap, Triplet Loss, and TRILL.
- **Table 3 (p.4):** Bilinear similarity outperforms cosine similarity on all listed tasks.
- **Table 4 (p.4):** Batch-size ablation; 1024 is best average, while 2048 degrades average performance.

## Results Summary
Frozen COLA embeddings strongly outperform a random frozen encoder, averaging 74.3% versus 29.1% across nine tasks. Fine-tuning COLA reaches 85.1% average and slightly exceeds the supervised-from-scratch average of 83.9%. COLA beats CBoW, SG, TemporalGap, and Triplet Loss on non-TRILL tasks and is competitive with TRILL even though TRILL is speech-specific and COLA is trained broadly on AudioSet. Bilinear similarity is consistently better than cosine similarity, and batch size improves performance up to 1024 before degrading at 2048 *(p.3-p.4)*.

## Limitations
The paper reports classification transfer only, not retrieval, localization, or exact matching. The positive-pair assumption is same-clip membership rather than semantic identity, so unrelated events in a long AudioSet clip may be treated as positives. Pretraining uses a large AudioSet corpus and 500 epochs, making reproduction more expensive than the algorithmic simplicity suggests. The paper does not report robustness to audio fingerprinting distortions such as compression, pitch shift, time-scale modification, microphone playback, or adversarial noise *(p.2-p.4)*.

## Arguments Against Prior Work
- Triplet-based objectives depend heavily on mining negative samples, and learned-feature quality can vary with sample generation schemes *(p.1)*.
- Prior audio representation learning focused disproportionately on speech, often ignoring acoustic scenes, animal vocalizations, and other audio tasks *(p.1)*.
- CPC predicts future latent representations, while COLA does not require future-prediction structure *(p.1-p.2)*.
- MoCo-style memory banks are unnecessary in COLA because each batch supplies many in-batch negatives per anchor *(p.2)*.
- Cosine similarity underperforms bilinear similarity across all reported downstream tasks *(p.4)*.

## Design Rationale
- Same-clip positives avoid audio-specific augmentation engineering and keep pair generation simple *(p.1-p.2)*.
- In-batch negatives avoid memory-bank machinery and make batch examples reusable in both positive and negative roles *(p.2)*.
- Bilinear similarity gives the comparison model trainable structure beyond fixed cosine similarity and yields higher accuracy in the ablation *(p.4)*.
- Discarding the projection head follows contrastive-learning practice: the encoder embedding is used for transfer while the head absorbs training-objective-specific structure *(p.3)*.
- Averaging predictions over non-overlapping segments supports whole-sequence downstream evaluation when the encoder was trained on short 960 ms chunks *(p.3)*.

## Testable Properties
- A COLA implementation should compute `s(x,x') = g(f(x))^T W g(f(x'))` and train with cross-entropy over the positive plus in-batch negatives *(p.2)*.
- Input features should be 64-bin log-mel filterbanks over 60-7800 Hz with 25 ms windows, 10 ms hop, and 96 frames per training segment *(p.3)*.
- With the paper's setup, bilinear-similarity frozen transfer should beat cosine-similarity frozen transfer on every listed downstream task *(p.4)*.
- Batch size 1024 should be a strong default; increasing to 2048 should not be assumed beneficial because Table 4 shows lower average accuracy *(p.4)*.
- Fine-tuned COLA should exceed supervised-from-scratch average accuracy on the paper's nine-task suite, while frozen COLA should substantially exceed a random frozen encoder *(p.3)*.

## Relevance to Project
COLA is most useful to audioprint as a learned general-purpose audio embedding baseline rather than a direct exact-match fingerprint. It suggests a simple AudioSet-pretrained encoder can supply semantic candidates, reranking features, or robustness features that complement classical landmark hashes. Its segmenting, log-mel defaults, batch-negative objective, and bilinear similarity are concrete enough to reproduce as an embedding module, then evaluate separately from exact audio identification.

## Open Questions
- [ ] Does same-clip positive sampling help or hurt exact audio fingerprint retrieval where local timing and identity preservation matter more than broad semantic similarity?
- [ ] Can COLA embeddings be quantized or indexed efficiently enough for large-catalog audioprint search?
- [ ] How robust are COLA embeddings to pitch shift, time scaling, microphone playback, codec compression, and short query clips?
- [ ] Does bilinear similarity still matter if the downstream use is nearest-neighbor vector search rather than classifier transfer?

## Related Work Worth Reading
- SimCLR and MoCo for contrastive design patterns and batch/memory-bank tradeoffs *(p.5)*.
- CPC for future-prediction contrastive representation learning *(p.5)*.
- TRILL and wav2vec-style systems for speech-focused self-supervised baselines *(p.5)*.
- AudioSet and downstream datasets used for reproducible transfer evaluation *(p.3-p.5)*.

## Reading Provenance
Read directly from page images `pngs/page-000.png` through `pngs/page-004.png`. No PDF text extraction was used.

## Collection Cross-References

### Already in Collection
- [Unsupervised Learning of Semantic Audio Representations](../Jansen_2017_UnsupervisedLearningSemanticAudio/notes.md) - cited as a triplet-loss audio representation-learning predecessor that uses explicit semantic constraints rather than COLA's same-clip contrastive positives.

### New Leads (Not Yet in Collection)
- Chen et al. (2020) - "A Simple Framework for Contrastive Learning of Visual Representations" - SimCLR visual contrastive-learning recipe that motivates the instance-discrimination design.
- He et al. (2020) - "Momentum Contrast for Unsupervised Visual Representation Learning" - memory-bank/queue contrastive-learning comparator that COLA avoids with in-batch negatives.
- Shor et al. (2020) - "Towards Learning a Universal Non-Semantic Representation of Speech" - TRILL speech-focused self-supervised baseline compared against COLA.
- Tan and Le (2019) - "EfficientNet: Rethinking Model Scaling for Convolutional Neural Networks" - encoder family used as COLA's feature extractor.

### Now in Collection (previously listed as leads)
- [Audio Set: An Ontology and Human-Labeled Dataset for Audio Events](../Gemmeke_2017_AudioSetOntologyHuman-labeled/notes.md) - Defines the pretraining corpus and ontology that underlie COLA's AudioSet-style general-purpose representation evaluation.

### Supersedes or Recontextualizes
- [BYOL for Audio: Self-Supervised Learning for General-Purpose Audio Representation](../Niizumi_2021_BYOLAudioSelf-SupervisedLearning/notes.md) - later evaluates a reproduced COLA' baseline, argues against two-segment temporal assumptions, and shows single-segment BYOL-A with audio augmentations outperforms COLA' on the six-task average.

### Cited By (in Collection)
- [BYOL for Audio: Self-Supervised Learning for General-Purpose Audio Representation](../Niizumi_2021_BYOLAudioSelf-SupervisedLearning/notes.md) - cites COLA as the direct contrastive audio baseline and compares reproduced COLA' against BYOL-A.

### Conceptual Links (not citation-based)
- [Unsupervised Learning of Semantic Audio Representations](../Jansen_2017_UnsupervisedLearningSemanticAudio/notes.md) - Moderate connection: both learn transfer-oriented audio embeddings from unlabeled AudioSet-style data, but Jansen uses hand-designed triplet constraints and COLA uses in-batch contrastive same-clip positives.
- [BYOL for Audio: Self-Supervised Learning for General-Purpose Audio Representation](../Niizumi_2021_BYOLAudioSelf-SupervisedLearning/notes.md) - Strong connection: BYOL-A is a direct methodological successor/comparator that removes COLA's negative samples and two-segment positive assumption while keeping the general-purpose AudioSet transfer goal.
- [Contrastive Learning of Musical Representations](../Spijkervet_2021_ContrastiveLearningMusicalRepresentations/notes.md) - Moderate connection: both adapt contrastive learning to audio embeddings, but COLA targets broad AudioSet transfer from log-mel segments while CLMR targets music classification from raw waveform augmentations.
- [Look, Listen, and Learn More: Design Choices for Deep Audio Embeddings](../Cramer_2019_LookListenLearnMore/notes.md) - Moderate connection: both learn transferable audio embeddings without downstream labels, but Cramer uses audio-visual correspondence and COLA uses audio-only same-clip contrast.
- [PANNs: Large-Scale Pretrained Audio Neural Networks for Audio Pattern Recognition](../Kong_2019_PANNsLarge-ScalePretrainedAudio/notes.md) - Moderate connection: both use AudioSet-scale learning for broad downstream transfer, but PANNs is supervised AudioSet tagging while COLA is self-supervised contrastive pretraining.
