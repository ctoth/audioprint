# Abstract

## Original Text (Verbatim)

The goal of live song identification is to allow concertgoers to identify a live performance by recording a few seconds of the performance on their cell phone. This article proposes a multi-step approach to address this problem for popular bands. In the first step, GPS data is used to associate the audio query with a concert in order to infer who the musical artist is. This reduces the search space to a dataset containing the artist's studio recordings. In the next step, the known-artist search is solved by representing the audio as a sequence of binary codes called hashprints, which can be efficiently matched against the database using a two-stage cross-correlation approach. The hashprint representation is derived from a set of spectro-temporal filters that are learned in an unsupervised, artist-specific manner. On the Gracenote live song identification benchmark, the proposed system outperforms five other baseline systems and improves the mean reciprocal rank of the previous state-of-the-art from .68 to .79, while simultaneously reducing the average runtime per query from 10 seconds to 0.9 seconds. We conduct extensive analyses of major factors affecting system performance.

---

## Our Interpretation

The paper is a practical recipe for short-query live song matching when artist identity is already known from event metadata. Its main engineering value is the compact CQT-derived hashprint representation and the downsample/rescore cross-correlation search that gives an explicit accuracy-latency tradeoff.
