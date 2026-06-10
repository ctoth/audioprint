---
tags: [audio-embeddings, self-supervised-learning, l3-net, environmental-sound, transfer-learning]
---
This paper evaluates L3-Net design choices for self-supervised deep audio embeddings, including Mel versus linear spectrograms, AudioSet subset choice, and pretraining data volume. It finds that 256-bin Mel inputs and at least 40M training samples matter more than matching the pretraining domain to the downstream task, and that L3-Net beats VGGish and SoundNet on three environmental sound benchmarks. It is relevant to audioprint as a learned embedding baseline and feature-extraction reference alongside classical audio fingerprints.
