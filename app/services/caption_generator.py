"""
Unified Caption Generator module exposing image and audio caption services.
"""
from app.services.image_caption import ImageCaptioner
from app.services.audio_caption import AudioCaptioner

__all__ = ["ImageCaptioner", "AudioCaptioner"]
