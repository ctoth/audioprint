---
tags: [audio-embeddings, transfer-learning, bias-correction, domain-adaptation, instrument-recognition]
---
This paper studies how pre-trained audio embeddings propagate dataset and genre bias in instrument recognition transfer. It proposes LDA, multiple-LDA, and kernelized projection methods that remove dataset- or genre-separating directions from fixed VGGish, OpenL3, and YAMNet embeddings, with modest cross-domain ROC-AUC gains. It is relevant to audioprint as a lightweight post-processing recipe for making learned audio embedding retrieval or reranking less sensitive to source catalog, genre, or recording-domain artifacts.
