import os
import sys
import time

# Ensure project root is in sys.path
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from app.services.audio_caption import AudioCaptioner


def run_tests():
    print("=" * 60)
    print(" 🎵 Multi-Model Audio Caption Generation Test Runner")
    print("=" * 60)

    # Determine files to test
    if len(sys.argv) > 1:
        target_files = [sys.argv[1]]
    else:
        candidates = [
            "data/audio/test.wav",
            "outputs/car-horn.wav",
            "outputs/fifths.wav",
            "outputs/echomorph-hpf.wav",
            "outputs/echomorph-nohpf.wav"
        ]
        target_files = [f for f in candidates if os.path.exists(f)]

    if not target_files:
        print("[ERROR] No audio files found to test.")
        sys.exit(1)

    t0 = time.time()
    captioner = AudioCaptioner()
    load_time = time.time() - t0
    print(f"✓ Model loaded into memory in {load_time:.2f}s\n")

    for audio_path in target_files:
        if not os.path.exists(audio_path):
            print(f"[ERROR] Audio file not found: {audio_path}")
            continue

        print(f"▶ Testing: {audio_path}")
        t_start = time.time()
        caption = captioner.generate_caption(audio_path)
        t_elapsed = time.time() - t_start

        print(f"   Caption:  \"{caption}\"")
        print(f"   Latency:  {t_elapsed:.3f}s")
        print("-" * 60)

    print("✓ All audio caption tests completed successfully!")


if __name__ == "__main__":
    run_tests()

