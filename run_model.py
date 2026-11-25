"""
CLI runner for Multimodal (Image & Audio) Caption Generation.

Usage:
  .venv/bin/python run_model.py                        # Runs sample image
  .venv/bin/python run_model.py path/to/image.jpg      # Generates 4 image captions
  .venv/bin/python run_model.py path/to/audio.wav      # Generates 4 audio captions
"""

import sys
import os
import argparse

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(line_buffering=True)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Multimodal (Image & Audio) Caption Generation CLI"
    )
    parser.add_argument(
        "file_path",
        nargs="?",
        default=None,
        help="Path to an image (.jpg, .png, .webp) or audio file (.wav, .mp3, .ogg, .flac)"
    )
    return parser.parse_args()


def main():
    args = parse_args()
    workspace_dir = os.path.dirname(os.path.abspath(__file__))
    file_path = args.file_path

    if not file_path:
        default_sample = os.path.join(workspace_dir, "outputs", "sample-city-park-400x300.jpg")
        print("💡 No file path specified. Using default sample image:")
        print(f"   {default_sample}\n")
        file_path = default_sample

    if not os.path.exists(file_path):
        print(f"❌ Error: File not found: {file_path}")
        return

    ext = os.path.splitext(file_path)[1].lower()
    audio_extensions = {".wav", ".mp3", ".ogg", ".flac"}

    if ext in audio_extensions:
        print("=======================================================")
        print(f"🎵 Audio Caption Generation: {os.path.basename(file_path)}")
        print("=======================================================\n")
        print("🔍 Synthesizing acoustic spectrogram & sound events...\n")

        from app.services.audio_caption import AudioCaptioner
        captioner = AudioCaptioner()
        captions = captioner.generate_multi_captions(file_path)

        print("-------------------------------------------------------")
        for perspective, text in captions.items():
            print(f"• {perspective.upper()}:")
            print(f"  {text}\n")
        print("-------------------------------------------------------")
    else:
        print("=======================================================")
        print(f"📸 Image Caption Generation: {os.path.basename(file_path)}")
        print("=======================================================\n")
        print("🔍 Synthesizing visual semantics across 4 perspectives...\n")

        from app.services.image_caption import ImageCaptioner
        captioner = ImageCaptioner()
        captions = captioner.generate_multi_captions(file_path)

        print("-------------------------------------------------------")
        for perspective, text in captions.items():
            print(f"• {perspective.upper()}:")
            print(f"  {text}\n")
        print("-------------------------------------------------------")


if __name__ == "__main__":
    main()
