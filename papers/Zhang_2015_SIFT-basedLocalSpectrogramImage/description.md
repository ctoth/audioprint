---
tags: [audio-fingerprinting, sift, spectrograms, lsh, pitch-shift]
---
This paper presents a robust music-identification fingerprint that computes SIFT local descriptors from log-frequency spectrogram images and retrieves them with LSH. It reports strong robustness under serious time stretching, pitch shifting, and time scaling, with concrete defaults for STFT construction, SIFT descriptors, E2LSH lookup, and ratio-test matching. It is directly relevant to audioprint as an implementation blueprint for a classical image-feature audio fingerprint baseline.
