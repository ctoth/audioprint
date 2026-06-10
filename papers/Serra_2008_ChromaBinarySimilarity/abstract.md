# Abstract

## Original Text (Verbatim)

We present a new technique for audio signal comparison based on tonal subsequence alignment and its application to detect cover versions (i.e., different performances of the same underlying musical piece). Cover song identification is a task whose popularity has increased in the music information retrieval (MIR) community along the past, as it provides a direct and objective way to evaluate music similarity algorithms. This paper first presents a series of experiments carried out with two state-of-the-art methods for cover song identification. We have studied several components of these (such as chroma resolution and similarity, transposition, beat tracking or dynamic time warping constraints), in order to discover which characteristics would be desirable for a competitive cover song identifier. After analyzing many cross-validated results, the importance of these characteristics is discussed, and the best performing ones are finally applied to the newly proposed method. Multiple evaluations of this one confirm a large increase in identification accuracy when comparing it with alternative state-of-the-art approaches.

---

## Our Interpretation

The paper systematically diagnoses which parts of chroma-based cover identification help or hurt, then builds a stronger method around high-resolution HPCP, pairwise OTI transposition, binary similarity, and local dynamic-programming alignment. Its implementation value is high because it provides equations, parameters, comparative ablations, and target benchmark values. For audioprint, it is most useful as a cover/version matching subsystem rather than an exact recording fingerprint.
