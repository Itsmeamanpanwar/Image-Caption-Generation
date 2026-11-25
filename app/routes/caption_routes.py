from flask import Blueprint, request, jsonify
import os
import threading
from app.utils.file_handler import save_upload, allowed_file, ALLOWED_IMAGE_EXTENSIONS, ALLOWED_AUDIO_EXTENSIONS

caption_routes = Blueprint("caption_routes", __name__)

_image_captioner = None
_audio_captioner = None
_img_lock = threading.Lock()
_audio_lock = threading.Lock()


def get_image_captioner():
    """Thread-safe retrieval / lazy-initialization of ImageCaptioner."""
    global _image_captioner
    if _image_captioner is None:
        with _img_lock:
            if _image_captioner is None:
                print("\n[INFO] Initializing Image Captioning model (BLIP Transformer) into RAM...")
                from app.services.image_caption import ImageCaptioner
                _image_captioner = ImageCaptioner()
                print("[INFO] Image Captioning model ready in RAM!\n")
    return _image_captioner


def get_audio_captioner():
    """Thread-safe retrieval / lazy-initialization of AudioCaptioner."""
    global _audio_captioner
    if _audio_captioner is None:
        with _audio_lock:
            if _audio_captioner is None:
                print("\n[INFO] Initializing Audio Captioning model (EfficientNet-B2 + Transformer) into RAM...")
                from app.services.audio_caption import AudioCaptioner
                _audio_captioner = AudioCaptioner()
                print("[INFO] Audio Captioning model ready in RAM!\n")
    return _audio_captioner


def start_background_warmup():
    """
    Spawns a background thread to preload the ImageCaptioner model into memory,
    ensuring that the application is warm and responsive on startup.
    """
    def _warmup():
        try:
            get_image_captioner()
        except Exception as e:
            print(f"[WARN] Captioner background warmup encountered: {e}")

    thread = threading.Thread(target=_warmup, daemon=True, name="CaptionerWarmupThread")
    thread.start()


@caption_routes.route("/caption/status", methods=["GET"])
def model_status():
    """Check if the multimodal models are loaded in memory."""
    return jsonify({
        "ready": _image_captioner is not None,
        "image_model_ready": _image_captioner is not None,
        "audio_model_ready": _audio_captioner is not None
    })


@caption_routes.route("/caption/image", methods=["POST"])
def caption_image():
    """Generates 4 distinct multi-perspective captions for an uploaded image."""
    if "image" not in request.files:
        return jsonify({"error": "No image uploaded"}), 400

    image = request.files["image"]
    if not image or image.filename == "":
        return jsonify({"error": "No image selected"}), 400

    if not allowed_file(image.filename, ALLOWED_IMAGE_EXTENSIONS):
        return jsonify({"error": "Unsupported image format. Allowed: JPG, PNG, WEBP, BMP"}), 400

    try:
        # Safely save uploaded image
        image_path = save_upload(image)

        # Retrieve loaded model
        captioner = get_image_captioner()

        # Generate 4 multi-perspective captions
        captions = captioner.generate_multi_captions(image_path)

        # Primary caption for backward compatibility
        primary_caption = captions.get("Concise Overview", list(captions.values())[0])

        return jsonify({
            "status": "success",
            "caption": primary_caption,
            "captions": captions
        })
    except Exception as e:
        print(f"[ERROR] Image caption generation failed: {e}")
        return jsonify({"error": f"Image caption generation failed: {str(e)}"}), 500


@caption_routes.route("/caption/audio", methods=["POST"])
def caption_audio():
    """Generates 4 distinct acoustic & environmental captions for an uploaded audio file."""
    if "audio" not in request.files:
        return jsonify({"error": "No audio uploaded"}), 400

    audio = request.files["audio"]
    if not audio or audio.filename == "":
        return jsonify({"error": "No audio selected"}), 400

    if not allowed_file(audio.filename, ALLOWED_AUDIO_EXTENSIONS):
        return jsonify({"error": "Unsupported audio format. Allowed: WAV, MP3, OGG, FLAC"}), 400

    try:
        # Safely save uploaded audio
        audio_path = save_upload(audio)

        # Retrieve loaded model
        captioner = get_audio_captioner()

        # Generate 4 distinct audio perspective captions
        captions = captioner.generate_multi_captions(audio_path)
        primary_caption = captions.get("Acoustic Scene Overview", list(captions.values())[0])

        return jsonify({
            "status": "success",
            "caption": primary_caption,
            "captions": captions
        })
    except Exception as e:
        print(f"[ERROR] Audio caption generation failed: {e}")
        return jsonify({"error": f"Audio caption generation failed: {str(e)}"}), 500
