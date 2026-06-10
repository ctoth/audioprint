# Abstract

## Original Text (Verbatim)

In this paper, we introduce Waveprint, a novel method for audio identification. Waveprint uses a combination of computer-vision techniques and large-scale-data-stream processing algorithms to create compact fingerprints of audio data that can be efficiently matched. The resulting system has excellent identification capabilities for small snippets of audio that have been degraded in a variety of manners, including competing noise, poor recording quality, and cell-phone playback. We explicitly measure the tradeoffs between performance, memory usage, and computation through extensive experimentation.

---

## Our Interpretation

Waveprint treats audio snippets as image-like spectrogram patches and borrows wavelet image-retrieval machinery to build robust fingerprints. Its main implementation value is the full pipeline from top-wavelet sparse signatures through MinHash, LSH candidate generation, and tempo-tolerant temporal verification.
