---
title: "FMA: A Dataset for Music Analysis"
authors: "Michael Defferrard, Kirell Benzi, Pierre Vandergheynst, Xavier Bresson"
year: 2017
venue: "Proceedings of the 18th International Society for Music Information Retrieval Conference"
doi_url: null
pages: 8
---

# FMA: A Dataset for Music Analysis

## One-Sentence Summary
FMA defines an open, reproducible MIR benchmark with downloadable Creative Commons audio, rich metadata, predefined subsets/splits, precomputed feature files, and baseline genre-recognition results suitable for testing audio retrieval and embedding pipelines.

## Problem Addressed
Large MIR datasets were either unavailable, closed around proprietary music, limited to short or low-quality clips, lacking metadata, or reproducibility-hostile because audio had to be reacquired from third-party services. FMA targets the gap with redistributable audio, reusable scripts, metadata, features, and canonical splits. *(p.1)*

## Key Contributions
- Releases 106,574 tracks from 16,341 artists and 14,854 albums, arranged in a 161-genre hierarchy, with 917 GiB and 343 days of Creative Commons-licensed audio. *(p.1)*
- Provides full-length/high-quality audio, precomputed features, track/user metadata, tags, biographies, examples, code, and stable archive checksums. *(p.1, p.2)*
- Defines four subsets: small, medium, large, and full, plus an 80/10/10 train/validation/test split with stratification and artist filtering. *(p.4, p.5)*
- Supplies genre-recognition baselines with librosa feature sets and scikit-learn classifiers as a lower-bound implementation reference. *(p.5)*

## Study Design

## Methodology
The dataset was built from the Free Music Archive, which combines Creative Commons music with human curation. As of April 1, 2017, the archive's largest track id was 155,320; 109,727 ids were valid, 45,594 probably corresponded to deleted tracks, 180 MP3s could not be downloaded, 286 could not be trimmed by ffmpeg, features could not be extracted from 71, and license constraints prevented redistribution of 2,616, leaving 106,574 tracks. The authors deliberately did not remove long tracks, rare genres, or high-genre-count tracks so the dataset remains closer to real-world data. *(p.2, p.3)*

Metadata was cleaned, uniformly formatted, merged, and stored in `tracks.csv`; audio files are named by track id; raw metadata includes `raw_tracks.csv`, `raw_albums.csv`, and `raw_artists.csv`; dataset creation code is in `creation.ipynb`. *(p.3)* Genre hierarchy is stored in `genres.csv`; per-track genres come from artists, `genres_all` traverses to roots, and `genres_top` stores top-level roots. *(p.4)*

## Key Equations / Statistical Models
No formal equations are presented. The only model-like prescription is the fixed 80/10/10 data split plus feature/classifier baselines. *(p.5)*

## Parameters

| Name | Symbol | Units | Default | Range | Page | Notes |
|------|--------|-------|---------|-------|------|-------|
| Total downloadable audio | - | GiB | 917 | - | p.1 | Full FMA audio size. |
| Total duration | - | days | 343 | - | p.1 | Full FMA duration. |
| Total tracks | - | tracks | 106,574 | - | p.1 | Final redistributable collection size. |
| Artists | - | artists | 16,341 | - | p.1 | In full dataset. |
| Albums | - | albums | 14,854 | - | p.1 | In full dataset. |
| Genre hierarchy size | - | genres | 161 | - | p.1 | Hierarchical taxonomy. |
| Highest observed track id | - | id | 155,320 | - | p.3 | Archive state on April 1, 2017. |
| Valid track ids | - | tracks | 109,727 | - | p.3 | Before failed downloads/trimming/features/license filtering. |
| Missing/deleted ids | - | ids | 45,594 | - | p.3 | Probably deleted tracks. |
| Failed MP3 downloads | - | tracks | 180 | - | p.3 | Excluded during creation. |
| Failed ffmpeg trimming | - | tracks | 286 | - | p.3 | Excluded during creation. |
| Failed feature extraction | - | tracks | 71 | - | p.3 | Excluded during creation. |
| License-prohibited redistribution | - | tracks | 2,616 | - | p.3 | Excluded from release. |
| Audio sampling rate | - | Hz | 44,100 | - | p.3 | Most tracks. |
| Audio bitrate | - | kbit/s | 320 | 263 average | p.3 | MP3 encoded, stereo. |
| Feature window length | - | samples | 2,048 | - | p.4 | librosa features except zero-crossing rate. |
| Feature hop length | - | samples | 512 | - | p.4 | librosa features except zero-crossing rate. |
| Per-window summary statistics | - | count | 7 | - | p.4 | Mean, standard deviation, skew, kurtosis, median, minimum, maximum. |
| Precomputed feature dimensionality | - | features | 518 | - | p.4, p.5 | All listed features with statistics. |
| Split ratio | - | percent | 80/10/10 | train/validation/test | p.5 | Validation may merge with training for cross-validation. |
| Small subset size | - | clips | 8,000 | 8 genres | p.5 | 30 s clips, 7.4 GiB, 2.8 days. |
| Medium subset size | - | clips | 25,000 | 16 genres | p.5 | 30 s clips, 23 GiB, 8.7 days. |
| Large subset size | - | clips | 106,574 | 161 genres | p.5 | 30 s clips, 98 GiB, 37 days. |
| Full subset size | - | clips | 106,574 | 161 genres | p.5 | Average 278 s, 917 GiB, 343 days. |
| kNN neighbors | k | neighbors | 200 | - | p.5 | Baseline classifier setting. |
| MLP hidden units | - | units | 100 | - | p.5 | Baseline classifier setting. |

## Effect Sizes / Key Quantitative Results

| Outcome | Measure | Value | CI | p | Population/Context | Page |
|---------|---------|-------|----|---|--------------------|------|
| Chroma + LR/kNN/SVM/MLP | accuracy (%) | 44/44/48/49 | - | - | Medium subset top-genre recognition | p.5 |
| Tonnetz + LR/kNN/SVM/MLP | accuracy (%) | 40/37/42/41 | - | - | Medium subset top-genre recognition | p.5 |
| MFCC + LR/kNN/SVM/MLP | accuracy (%) | 58/55/61/53 | - | - | Medium subset top-genre recognition | p.5 |
| Spectral centroid + LR/kNN/SVM/MLP | accuracy (%) | 42/45/46/48 | - | - | Medium subset top-genre recognition | p.5 |
| Spectral bandwidth + LR/kNN/SVM/MLP | accuracy (%) | 41/45/44/45 | - | - | Medium subset top-genre recognition | p.5 |
| Spectral contrast + LR/kNN/SVM/MLP | accuracy (%) | 51/50/54/53 | - | - | Medium subset top-genre recognition | p.5 |
| Spectral rolloff + LR/kNN/SVM/MLP | accuracy (%) | 42/46/48/48 | - | - | Medium subset top-genre recognition | p.5 |
| RMS energy + LR/kNN/SVM/MLP | accuracy (%) | 37/39/39/39 | - | - | Medium subset top-genre recognition | p.5 |
| Zero-crossing rate + LR/kNN/SVM/MLP | accuracy (%) | 42/45/45/46 | - | - | Medium subset top-genre recognition | p.5 |
| MFCC + spectral contrast | accuracy (%) | 60/55/63/54 | - | - | 189-dimensional combined features | p.5 |
| MFCC + spectral contrast + spectral centroid | accuracy (%) | 60/55/63/53 | - | - | 273-dimensional combined features | p.5 |
| All feature sets | accuracy (%) | 61/52/63/58 | - | - | 518-dimensional combined features | p.5 |

## Methods & Implementation Details
- Dataset artifacts are simple downloadable archives: `.zip` archives containing `.csv` metadata and `.mp3` audio, plus Jupyter examples in `usage.ipynb`. *(p.2)*
- All files and archives are checksummed and hosted in a long-term digital archive; the released code covers collection, analysis, subset/split generation, feature computation, and baseline tests. *(p.2)*
- `tracks.csv` is a relational table in which each row is one track; redundancy from artist-level columns is tolerated because compression mitigates storage and categorical columns reduce memory use. *(p.3)*
- Audio filenames are the track ids; most files are MP3, 44.1 kHz, 320 kbit/s, stereo. *(p.3)*
- Subsets are designed to trade off scale and compute: `small` is balanced and GTZAN-like, `medium` is a root-genre single-label subset, `large` clips all tracks to 30 s, and `full` keeps full-length audio. *(p.4, p.5)*
- Split construction uses stratified sampling and an artist filter so no artist appears in more than one split; 2,231 tracks without genre labels in full/large are assigned to training. *(p.5)*
- Baselines use scikit-learn 0.18.1: L2-penalized linear regression, kNN with `k = 200`, RBF SVM, and an MLP with 100 hidden neurons, all otherwise default settings. *(p.5)*

## Figures of Interest
- **Table 1 (p.1):** Compares common MIR/audio datasets by clips, artists, year, and audio availability; FMA is 106,574 clips, 16,341 artists, 2017, audio yes.
- **Table 2 (p.2):** Lists metadata fields and coverage for tracks, albums, and artists, including track id/title/license/duration/listens/date created at 100%, genres and genres_all at 98%, genre_top at 47%, album id/title at 100%, artist id/name at 100%.
- **Fig. 1 (p.3):** Archive growth since 2009 and album release-year distribution.
- **Table 3 (p.3):** Example rows from `tracks.csv`, including track ids, title, `genres_all`, `genre_top`, duration, listens, album title/listens/tags, artist name/location.
- **Fig. 2 (p.3):** Track-duration distribution, min 0, max 3 hours, concentrated around roughly 2-4 minutes.
- **Fig. 3 (p.3):** Album-listen distribution, min 0, max 3.6 million.
- **Table 4 (p.4):** Genre hierarchy excerpt with roots Experimental, Electronic, Rock, Instrumental and subgenres like Punk, Post-Punk, Avant-Garde.
- **Fig. 5 (p.4):** Genre hierarchy and per-track genre counts; `genres` max 25, `genres_all` max 31, `genres_top` max 8.
- **Fig. 6 (p.4):** Full-set and medium-set genre distributions; experimental music is much less represented in curated medium.
- **Table 5 (p.5):** Exact subset sizes, genre counts, clip lengths, sizes, and durations.
- **Table 6 (p.5):** Baseline top-genre recognition accuracies for feature/classifier combinations.

## Results Summary
FMA is large enough for data-hungry MIR and deep learning work while remaining open and reproducible. Its best reported baseline top-genre accuracy on the medium subset is 63% with SVM over MFCC + spectral contrast or over all features; all-features MLP reaches 58%, and all-features LR reaches 61%. The authors emphasize these are lower bounds and task-difficulty indicators, not state of the art. *(p.5)*

## Limitations
Metadata can be missing, especially mood classification/instrument recognition-related fields; the authors suggest deeper tag investigation is needed. *(p.6)* Only aggregate listening and download counts are public; private listening/download logs might exist but are unavailable without anonymization. *(p.6)* The collection is biased toward experimental, electronic, and rock music, lacks mainstream music and commercially successful artists, and CC-licensed music may be substantially lower quality or different from mainstream catalogs. *(p.6)* Recommendation-style tasks are less certain because they depend on factors beyond acoustic content. *(p.6)*

## Arguments Against Prior Work
- GTZAN remains widely used despite mislabeling, repetitions, artist duplicates, small size, and missing metadata, making it poor for controlling artist/album effects. *(p.1)*
- Large datasets such as MSD and AudioSet force researchers to download audio from online services, creating copyright, availability, and reproducibility problems. *(p.1)*
- Feature-only releases prevent feature learning and end-to-end learning on waveforms, while link-only releases leave researchers without control over audio segments and future availability. *(p.2)*
- MIREX-style evaluation on private datasets has linear cost in submissions and sustainability risk. *(p.2)*

## Design Rationale
- Redistributable Creative Commons audio is central: it allows waveform access, feature learning, and reproducible benchmarks without crawling or licensing ambiguity. *(p.1, p.2)*
- The authors intentionally keep outliers and noisy real-world metadata rather than over-cleaning, because algorithms should handle outliers and thresholds can be applied by downstream users. *(p.3)*
- Genre labels are artist-provided and treated as one ground truth among many, not authoritative taxonomy truth; the hierarchy preserves archive semantics while leaving room for crowdsourcing or expert complementation. *(p.4)*
- Artist-disjoint splits are used to avoid optimistic performance from artist/album leakage. *(p.5)*

## Testable Properties
- `tracks.csv` should contain exactly 106,574 final tracks in the released dataset. *(p.1, p.3)*
- Full FMA should contain 161 genres and audio totaling 917 GiB / 343 days. *(p.1, p.5)*
- The medium subset should contain 25,000 clips, 16 genres, 30 s length, 23 GiB, and 8.7 days. *(p.5)*
- The split should be 80/10/10 with no artist appearing in more than one split. *(p.5)*
- Precomputed features should have 518 dimensions when all feature sets/statistics are combined. *(p.4, p.5)*
- A baseline implementation using all features and SVM should be near 63% top-genre accuracy on the medium subset. *(p.5)*

## Relevance to Project
FMA is most useful as a large, redistributable music corpus for testing audio fingerprinting, learned embeddings, genre-aware metadata filters, duplicate/cover robustness, and retrieval evaluation without relying on proprietary catalogs. For audioprint, the artist-disjoint split and multiple subset scales are directly useful for avoiding leakage and for separating fast local tests from larger benchmark runs.

## Open Questions
- [ ] How well do exact audio fingerprints behave on FMA's full-length versus 30 s clipped subsets?
- [ ] Are FMA's artist-supplied genre labels too noisy for supervised retrieval evaluation without additional curation?
- [ ] Can track-level metadata and genre hierarchy improve candidate filtering before acoustic fingerprint matching?
- [ ] How much do CC-catalog biases affect models intended for mainstream commercial catalogs?

## Related Work Worth Reading
- Flexer 2007 on artist filters for genre classification leakage. *(p.7)*
- Bertin-Mahieux et al. 2011 on the Million Song Dataset. *(p.7)*
- Gemmeke et al. 2017 on AudioSet. *(p.7)*
- McFee et al. 2016 on sustainable MIR evaluation. *(p.7)*
- Tzanetakis and Cook 2002 on GTZAN and genre classification. *(p.8)*

## Collection Cross-References

### Already in Collection
- [Audio Set: An Ontology and Human-Labeled Dataset for Audio Events](../Gemmeke_2017_AudioSetOntologyHuman-labeled/notes.md) - cited as a large audio dataset comparator; FMA contrasts itself by distributing music audio directly rather than requiring downstream retrieval from third-party services.

### New Leads (Not Yet in Collection)
- Bertin-Mahieux et al. (2011) - "The million song dataset" - relevant as FMA's closest large-scale music metadata/audio-feature comparator.
- Tzanetakis and Cook (2002) - "Musical genre classification of audio signals" - relevant for GTZAN and the historical genre-recognition baseline FMA explicitly improves on.
- Flexer (2007) - "A closer look on artist filters for musical genre classification" - relevant for leakage-resistant artist-disjoint split design.

### Supersedes or Recontextualizes
- None.

### Conceptual Links (not citation-based)
- [Deep Content-Based Music Recommendation](../Oord_2013_DeepContent-BasedMusicRecommendation/notes.md) - uses the Million Song Dataset and log-mel CNNs for music recommendation, while FMA supplies a redistributable audio corpus that can support similar content-based music learning without commercial catalog constraints.
- [Contrastive Learning of Musical Representations](../Spijkervet_2021_ContrastiveLearningMusicalRepresentations/notes.md) - relies on MagnaTagATune/MSD-style music benchmarks; FMA provides a larger open waveform corpus and metadata surface suitable for similar self-supervised music representation experiments.
- [Transfer Learning and Bias Correction with Pre-trained Audio Embeddings](../Wang_2023_TransferLearningBiasCorrection/notes.md) - studies dataset and genre bias in transferred audio embeddings; FMA's genre hierarchy, artist filtering, and CC-catalog bias discussion provide a concrete benchmark surface for measuring those effects.

### Cited By (in Collection)
- (none found in current collection notes during this pass)
