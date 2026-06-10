---
tags: [audio-fingerprinting, wavelets, minhash, lsh, robust-matching]
---
Waveprint presents a robust audio fingerprinting system that converts short spectrogram slices into sparse top-wavelet signatures, compresses them with MinHash, and retrieves matches through LSH plus temporal verification. It reports 97.9% forced-choice retrieval accuracy on 60-second distorted probes over a 10,000-song database, with concrete memory and compute estimates. It is directly relevant to audioprint as a compact, scalable wavelet/MinHash baseline for robust audio identification.
