# Citations

## Reference List

[1] A. Wang, "An industrial strength audio search algorithm," in *Proceedings of the 4th International Conference on Music Information Retrieval (ISMIR 2003)*, 2003.

[2] D. Eck, P. Lamere, T. Bertin-Mahieux, and S. Green, "Automatic generation of social tags for music recommendation," in *Advances in Neural Information Processing Systems 20*. Cambridge, MA: MIT Press, 2008.

[3] T. Bertin-Mahieux, D. Ellis, B. Whitman, and P. Lamere, "The million song dataset," in *Proceedings of the 12th International Society for Music Information Retrieval Conference (ISMIR 2011)*, 2011, submitted.

[4] J. Serra, "Identification of versions of the same musical composition by processing audio descriptions," Ph.D. dissertation, Universitat Pompeu Fabra, Barcelona, 2011.

[5] D. Ellis and G. Poliner, "Identifying cover songs with chroma features and dynamic programming beat tracking," in *Proceedings of the 2007 International Conference on Acoustics, Speech and Signal Processing (ICASSP)*. IEEE Signal Processing Society, 2007.

[6] M. Casey and M. Slaney, "Fast recognition of remixed music audio," in *Proceedings of the 2007 International Conference on Acoustics, Speech and Signal Processing (ICASSP)*. IEEE Signal Processing Society, 2007.

[7] S. Kim and S. Narayanan, "Dynamic chroma feature vectors with applications to cover song identification," in *Multimedia Signal Processing, 2008 IEEE 10th Workshop on*. IEEE, 2008, pp. 984-987.

[8] The Echo Nest Analyze, API, http://developer.echonest.com.

## Key Citations for Follow-up

- Wang 2003 is the explicit fingerprinting inspiration: sparse landmarks, hash codes, and fast inverted lookup.
- Ellis and Poliner 2007 is the chroma/DTW baseline the paper compares against and treats as too slow for million-song deployment.
- Serra 2011 is cited as the complete cover-song-recognition background and source for the five-step task decomposition.
- Kim and Narayanan 2008 is a prior chroma-change hashing approach, but evaluated at much smaller scale.
- The Echo Nest Analyze API is operationally important because the algorithm relies on its segment, beat, loudness, and chroma outputs.
