---
tags: [audio-embeddings, masked-autoencoders, self-supervised-learning, audioset, spectrograms]
---
Masked Autoencoders that Listen adapts MAE-style masked reconstruction to log-mel audio spectrogram patches with high-ratio masking and a local-attention decoder. It reports strong AudioSet, ESC-50, Speech Commands, and VoxCeleb transfer from audio-only pretraining, with reconstruction alone outperforming added contrastive objectives. It is relevant to audioprint as a self-supervised spectrogram encoder recipe for robust semantic embeddings, reranking, or learned robustness pretraining around exact fingerprint retrieval.
