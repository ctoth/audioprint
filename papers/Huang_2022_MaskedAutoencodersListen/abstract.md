# Abstract

## Original Text (Verbatim)

This paper studies a simple extension of image-based Masked Autoencoders (MAE) to self-supervised representation learning from audio spectrograms. Following the Transformer encoder-decoder design in MAE, our Audio-MAE first encodes audio spectrogram patches with a high masking ratio, feeding only the non-masked tokens through encoder layers. The decoder then re-orders and decodes the encoded context padded with mask tokens, in order to reconstruct the input spectrogram. We find it beneficial to incorporate local window attention in the decoder, as audio spectrograms are highly correlated in local time and frequency bands. We then fine-tune the encoder with a lower masking ratio on target datasets. Empirically, Audio-MAE sets new state-of-the-art performance on six audio and speech classification tasks, outperforming other recent models that use external supervised pre-training. Our code and models are available at https://github.com/facebookresearch/AudioMAE.

---

## Our Interpretation

Audio-MAE shows that MAE-style masked patch reconstruction can train useful audio representations from spectrograms without visual pretraining or labels. The implementation-critical choices are to discard masked patches before the encoder, reconstruct only masked spectrogram patches, and use local decoder attention because spectrogram time-frequency position is semantically meaningful.
