# Abstract

## Original Text (Verbatim)

Cover song recognition, also known as version identification, can only be solved by exposing the underlying tonal content of music. Apart from obvious applications in copyright enforcement, techniques for cover identification can also be used to find patterns and structure in music datasets too large for any musicologist to listen to even once. Much progress has been made on cover song recognition, but work to date has been reported on datasets of at most a few thousand songs, using algorithms that simply do not scale beyond the capacity of a small portable music player. In this paper, we consider the problem of finding covers in a database of a million songs, considering only algorithms that can deal with such data. Using a fingerprinting-inspired model, we present the first results of cover song recognition on the Million Song Dataset. The availability of industrial-scale datasets to the research community presents a new frontier for version identification, and this work is intended to be the first step toward a practical solution.

---

## Our Interpretation

This paper adapts audio-fingerprint landmark hashing to cover-song retrieval by replacing spectrogram peak pairs with chroma jumpcodes that can survive key transposition and coarse structural variation. It is useful for audioprint as a scalable but deliberately coarse first-stage candidate generator for million-track cover search, with explicit warnings about hash explosion, SQLite limits, and the need for later refinement stages.
