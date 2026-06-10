---
tags: [audio-embeddings, byol, self-supervised-learning, data-augmentation, audioset]
---
This paper introduces BYOL-A, a self-supervised audio representation method that learns from two augmented views of a single log-mel segment without negative samples. It reports 77.8% average linear-evaluation accuracy across six downstream tasks with a 2048-dimensional model, and ablations show that mixup, random resize crop, pre-normalization, and post-normalization each contribute. It is relevant to audioprint as a learned embedding and augmentation recipe for robust semantic or perceptual audio matching alongside exact fingerprints.
