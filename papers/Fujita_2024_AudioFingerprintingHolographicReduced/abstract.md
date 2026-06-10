# Abstract

## Original Text (Verbatim)

This paper proposes an audio fingerprinting model with holographic reduced representation (HRR). The proposed method reduces the number of stored fingerprints, whereas conventional neural audio fingerprinting requires many fingerprints for each audio track to achieve high accuracy and time resolution. We utilize HRR to aggregate multiple fingerprints into a composite fingerprint via circular convolution and summation, resulting in fewer fingerprints with the same dimensional space as the original. Our search method efficiently finds a combined fingerprint in which a query fingerprint exists. Using HRR's inverse operation, it can recover the relative position within a combined fingerprint, retaining the original time resolution. Experiments show that our method can reduce the number of fingerprints with modest accuracy degradation while maintaining the time resolution, outperforming simple decimation and summation-based aggregation methods.

---

## Our Interpretation

The paper treats neural audio fingerprints as dense vectors that can be compressed by HRR binding rather than by dropping or summing raw segment vectors. The useful implementation idea is a block-level FAISS index that stores one composite vector for `M` segments while still decoding a query to both block and position. The empirical result is strongest for longer queries and smaller aggregation blocks; short one-second queries still lose accuracy versus storing every fingerprint.
