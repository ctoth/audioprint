---
tags: [audio-embeddings, acoustic-tokenizers, self-supervised-learning, audioset, discrete-labels]
---
BEATs presents an iterative audio pretraining framework where acoustic tokenizers generate semantic discrete labels and a ViT-style audio SSL model learns masked label prediction. It reports state-of-the-art AudioSet and ESC-50 performance, with self-distilled tokenizers producing labels that cluster by semantic audio content better than reconstruction targets. It is relevant to audioprint as a learned semantic-token layer that could complement exact fingerprints for robust candidate filtering or reranking.
