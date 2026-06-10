# Abstract

## Original Text (Verbatim)

We have developed and commercially deployed a flexible audio search engine. The algorithm is noise and distortion resistant, computationally efficient, and massively scalable, capable of quickly identifying a short segment of music captured through a cellphone microphone in the presence of foreground voices and other dominant noise, and through voice codec compression, out of a database of over a million tracks. The algorithm uses a combinatorially hashed time-frequency constellation analysis of the audio, yielding unusual properties such as transparency, in which multiple tracks mixed together may each be identified. Furthermore, for applications such as radio monitoring search times on the order of a few milliseconds per query are attained, even on a massive music database.

---

## Our Interpretation

The paper describes the core production architecture behind Shazam-style recognition. Its implementation value is highest in the landmark hash construction, inverted index shape, and offset-histogram scoring procedure.
