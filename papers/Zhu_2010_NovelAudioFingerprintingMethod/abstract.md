# Abstract

## Original Text (Verbatim)

A novel audio fingerprinting method that is highly robust to Time Scale Modification (TSM) and pitch shifting is proposed. Instead of simply employing spectral or tempo-related features, our system is based on computer-vision techniques. We transform each 1-D audio signal into a 2-D image and treat TSM and pitch shifting of the audio signal as stretch and translation of the corresponding image. Robust local descriptors are extracted from the image and matched against those of the reference audio signals. Experimental results show that our system is highly robust to various audio distortions, including the challenging TSM and pitch shifting.

---

## Our Interpretation

The paper reframes robust audio fingerprinting as a local image-feature matching problem over spectrograms. Its main value for audioprint is the concrete SIFT descriptor pipeline and result targets for time-scale and pitch-shift invariance, balanced by an explicit warning that exhaustive descriptor matching is too slow for large-scale use.
