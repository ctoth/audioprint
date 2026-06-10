# Abstract

## Original Text (Verbatim)

We propose an audio fingerprinting method that adapts findings from the field of blind astronomy to define simple, efficiently representable characteristic feature combinations called quads. Based on these, an audio identification algorithm is described that is robust to noise and severe time-frequency scale distortions and accurately identifies the underlying transform factors. The low number and compact representation of content features allows for efficient application of exact fixed-radius near-neighbour search methods for fingerprint matching in large audio collections. We demonstrate the practicability of the method on a collection of 100,000 songs, analyse its performance for a diverse set of noise as well as severe speed, tempo and pitch scale modifications, and identify a number of advantages of our method over two state-of-the-art distortion-robust audio identification algorithms.

---

## Our Interpretation

The paper replaces quantized triplet-style hashes with continuous quad hashes and fixed-radius lookup, reducing aliasing and increasing discriminability. Its strongest implementation guidance is the full candidate pipeline: construct quads, retrieve nearby hash points, filter by scale coherence, estimate match sequences, and verify candidates by aligning nearby reference peaks in query space.
