# Abstract

## Original Text (Verbatim)

Large music collections, ranging from thousands to millions of tracks, are unsuited to manual searching, motivating the development of automatic search methods. When different musicians perform the same underlying song or piece, these are known as cover versions. We describe a system that attempts to identify such a relationship between music audio recordings. To overcome variability in tempo, we use beat tracking to describe each piece with one feature vector per beat. To deal with variation in instrumentation, we use 12-dimensional chroma feature vectors that collect spectral energy supporting each semitone of the octave. To compare two recordings, we simply cross-correlate the entire beat-by-chroma representation for two tracks and look for sharp peaks indicating good local alignment between the pieces. Evaluation on several databases indicate good performance, including best performance on an independent international evaluation, where the system achieved a mean reciprocal ranking of 0.49 for true cover versions among top-10 returns.

---

## Our Interpretation

The paper treats cover identification as transposition- and tempo-tolerant sequence matching over beat-level chroma. Its main implementation value is the simple end-to-end baseline: beat tracking, chroma folding, all-key rotation, correlation over beat offset, and peak scoring. Its main caveat is scalability, because direct pairwise comparison is expensive without an additional candidate-generation layer.
