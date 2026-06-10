# Abstract

## Original Text (Verbatim)

Perceptual hash functions provide a tool for fast and reliable identification of content. We present new audio hash functions based on summarization of the time-frequency spectral characteristics of an audio document. The proposed hash functions are based on the periodicity series of the fundamental frequency or on singular-value description of the cepstral frequencies. They are found, on one hand, to perform very satisfactorily in identification and verification tests, and on the other hand, to be very resilient to a large variety of attacks. Moreover, we address the issue of security of hashes and propose a keying technique, and thereby a key-dependent hash function.

---

## Our Interpretation

The paper provides three concrete perceptual audio hash designs: LSPE periodicity, CPE periodicity, and SVD-MFCC. Its main value is not just the feature definitions but the reported robustness, verification, token-length, keyed-hash, and broadcast-monitoring experiments that turn those features into implementable audio identification systems.
