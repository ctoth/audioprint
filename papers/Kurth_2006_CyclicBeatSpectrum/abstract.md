# Abstract

## Original Text (Verbatim)

In this paper, we present a novel set of tempo-related audio features for applications in audio retrieval. As opposed to existing feature sets commonly used in the retrieval domain which mainly focus on local spectral characteristics of the audio signal, our features capture its local temporal behaviour w.r.t. tempo, rhythm, and meter. As a key component to obtaining a high level of feature robustness we introduce the cyclic beat spectrum (CBS) consisting of residual tempo classes which are constructed similarly to the well-known pitch chroma classes. We illustrate the use of the newly constructed features by applying them to robust time-scale invariant audio identification.

---

## Our Interpretation

The paper shifts retrieval evidence from harmonic/spectral content to temporal structure: local tempo, rhythm, and meter. Its main implementation value is the CBS feature construction, which folds tempo harmonics and subharmonics into modular tempo classes so speed changes and tempo doubling/halving do not destroy matching. For audioprint, it is most useful as a complementary feature channel for time-scale robustness and percussive or harmonically ambiguous material.
