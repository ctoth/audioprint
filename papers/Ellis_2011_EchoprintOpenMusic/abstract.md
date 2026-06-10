# Abstract

## Original Text (Verbatim)

We discuss Echoprint, an open source and open data music identification service available to anyone. Echoprint is efficient and speedy and works by generating dozens of hashes a second from input audio (microphone or files) and then matching those hashes in a large scale inverted index for queries. We discuss the signal code generator and the server component.

---

## Our Interpretation

Echoprint is a practical, open implementation blueprint for classical music identification. Its core value for this project is the concrete end-to-end path from onset-timing hashes to Solr-style inverted lookup and offset-histogram verification.
