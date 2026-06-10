# Abstract

## Original Text (Verbatim)

Existing music recognition applications require a connection to a server that performs the actual recognition. In this paper we present a low-power music recognizer that runs entirely on a mobile device and automatically recognizes music without user interaction. To reduce battery consumption, a small music detector runs continuously on the mobile device's digital signal processor (DSP) chip and wakes up the main application processor only when it is confident that music is present. Once woken, the recognizer on the application processor is provided with a few seconds of audio which is fingerprinted and compared to the stored fingerprints in the on-device fingerprint database of tens of thousands of songs. Our presented system, Now Playing, has a daily battery usage of less than 1% on average, respects user privacy by running entirely on-device and can passively recognize a wide range of music.

---

## Our Interpretation

Now Playing is a system paper about making audio fingerprinting fit inside mobile power, privacy, storage, and offline constraints. Its main implementation value is the split between a tiny DSP gatekeeper and a compressed neural-fingerprint recognizer that only wakes on likely music.
