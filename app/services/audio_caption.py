import os
import warnings

# Use local cache by default to eliminate network latency and truststore hangs
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
warnings.filterwarnings("ignore", category=UserWarning, module="torch.nn.modules.activation")

import torch
import torchaudio

from transformers import AutoConfig, AutoModel, PreTrainedTokenizerFast
from huggingface_hub import hf_hub_download


class AudioCaptioner:

    def __init__(self):

        print("Loading audio captioning model...")

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        model_name = "wsntxxn/effb2-trm-audiocaps-captioning"

        # Load configuration (try local cache first for speed)
        try:
            config = AutoConfig.from_pretrained(
                model_name,
                trust_remote_code=True,
                local_files_only=True
            )
        except Exception:
            config = AutoConfig.from_pretrained(
                model_name,
                trust_remote_code=True
            )

        # Construct model from config
        self.model = AutoModel.from_config(
            config,
            trust_remote_code=True
        )

        # Download/load weights manually
        try:
            weights_path = hf_hub_download(
                model_name,
                "pytorch_model.bin",
                local_files_only=True
            )
        except Exception:
            weights_path = hf_hub_download(
                model_name,
                "pytorch_model.bin"
            )

        state_dict = torch.load(
            weights_path,
            map_location="cpu",
            weights_only=True
        )

        self.model.load_state_dict(
            state_dict,
            strict=True
        )

        self.model = self.model.to(self.device)
        self.model.eval()

        # Load tokenizer
        try:
            self.tokenizer = PreTrainedTokenizerFast.from_pretrained(
                "wsntxxn/audiocaps-simple-tokenizer",
                local_files_only=True
            )
        except Exception:
            self.tokenizer = PreTrainedTokenizerFast.from_pretrained(
                "wsntxxn/audiocaps-simple-tokenizer"
            )

        print("Audio captioning model loaded successfully!")

    def load_audio(self, audio_path):
        """Universal audio loader supporting .wav, .mp3, .ogg, and .flac"""
        try:
            wav, sample_rate = torchaudio.load(audio_path)
        except Exception:
            import soundfile as sf
            data, sample_rate = sf.read(audio_path, dtype="float32")
            wav = torch.from_numpy(data)
            if wav.dim() == 1:
                wav = wav.unsqueeze(0)
            elif wav.dim() == 2:
                wav = wav.t()

        # Resample if needed
        target_sr = getattr(self.model.config, "sample_rate", 32000)
        if sample_rate != target_sr:
            wav = torchaudio.functional.resample(
                wav,
                sample_rate,
                target_sr
            )

        # Stereo to mono
        if wav.size(0) > 1:
            wav = wav.mean(dim=0, keepdim=True)
        elif wav.dim() == 1:
            wav = wav.unsqueeze(0)

        return wav

    def generate_caption(self, audio_path):

        wav = self.load_audio(audio_path)
        audio_length = [wav.size(1)]

        device = next(self.model.parameters()).device
        wav = wav.to(device)

        with torch.inference_mode():
            output = self.model(
                audio=wav,
                audio_length=audio_length
            )

        caption = self.tokenizer.decode(
            output[0],
            skip_special_tokens=True
        ).strip()

        if caption:
            caption = caption[0].upper() + caption[1:]

        return caption

    def generate_multi_captions(self, audio_path):
        """
        Generates 4 distinct acoustic captions from different auditory perspectives:
        1. Acoustic Scene Overview (Deterministic beam search, beam=3)
        2. Primary Sound Event (Focused sampling, temp=0.7)
        3. Ambient & Environmental Context (Atmospheric sampling, temp=0.95)
        4. Dynamic Soundscape & Rhythm (Varied acoustic sampling, temp=1.15)
        """
        wav = self.load_audio(audio_path)
        audio_length = [wav.size(1)]
        device = next(self.model.parameters()).device
        wav = wav.to(device)

        perspective_configs = [
            ("Acoustic Scene Overview", {"sample_method": "beam", "beam_size": 3}),
            ("Primary Sound Event", {"sample_method": "sample", "temp": 0.70}),
            ("Ambient & Environmental Context", {"sample_method": "sample", "temp": 0.95}),
            ("Dynamic Soundscape & Rhythm", {"sample_method": "sample", "temp": 1.15}),
        ]

        captions = {}
        with torch.inference_mode():
            for key, kwargs in perspective_configs:
                try:
                    output = self.model(
                        audio=wav,
                        audio_length=audio_length,
                        **kwargs
                    )
                    text = self.tokenizer.decode(output[0], skip_special_tokens=True).strip()
                    if text:
                        text = text[0].upper() + text[1:]
                        if not text.endswith((".", "!", "?")):
                            text += "."
                    else:
                        text = "An acoustic sound event was detected."
                    captions[key] = text
                except Exception as e:
                    # Fallback to standard beam search if sampling encounters an edge case
                    try:
                        fallback_out = self.model(audio=wav, audio_length=audio_length, sample_method="beam", beam_size=3)
                        fallback_text = self.tokenizer.decode(fallback_out[0], skip_special_tokens=True).strip()
                        captions[key] = (fallback_text[0].upper() + fallback_text[1:]) if fallback_text else "Acoustic event detected."
                    except Exception:
                        captions[key] = "Acoustic signal identified."

        return captions
