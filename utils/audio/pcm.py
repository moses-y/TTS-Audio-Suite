"""Conversion for integer PCM returned by audio decoders."""

import torch


def pcm_to_float(waveform: torch.Tensor) -> torch.Tensor:
    """Scale once by PCM bit depth. Float WAV samples can legitimately exceed unity."""
    if waveform.is_floating_point():
        return waveform.float()
    if waveform.dtype == torch.uint8:
        return (waveform.float() - 128) / 128
    # scipy returns 24-bit PCM left-aligned in int32, using the same scale as 32-bit.
    return waveform.float() / -torch.iinfo(waveform.dtype).min
