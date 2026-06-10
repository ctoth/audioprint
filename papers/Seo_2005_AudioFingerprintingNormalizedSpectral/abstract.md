# Abstract

## Original Text (Condensed)

The paper proposes an audio fingerprinting method based on normalized spectral subband centroids. It motivates SSC by resilience to equalization, compression, and noise, and reports reliability and robustness across MP3 compression, equalization, random starts, time-scale modification, and linear speed change.

---

## Our Interpretation

The paper replaces cepstral or tonality-style fingerprints with a normalized critical-band spectral-centroid representation. The core implementation value is not just the feature definition, but the statistical distance model that provides a concrete threshold and expected false-alarm behavior.
