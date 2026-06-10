# Abstract

## Original Text (Verbatim)

This paper presents the latest improvements on AudioPrint: the IRCAM audio fingerprint system. Cosine filters are introduced in the short-term spectral analysis, in order to compensate the effect of pitch shifting, and a simple solution is proposed for the determination of the frame positions, robust to audio degradations, with nearly no additional cost. We then show that both contributions significantly improve the AudioPrint system, with evaluations both on a free corpus, made publicly available, and a real-world corpus of broadcast radio streams.

---

## Our Interpretation

The paper improves AudioPrint without changing its basic representation: smoother spectral filters reduce pitch-shift sensitivity and energy-based frame anchoring improves synchronization using already-computed features. For this project, it supplies concrete frame sizes, code dimensions, and synchronization logic for an AudioPrint-style implementation.
