"""
File handling and upload utilities.
"""
import os
from werkzeug.utils import secure_filename

ALLOWED_IMAGE_EXTENSIONS = {"png", "jpg", "jpeg", "webp", "bmp"}
ALLOWED_AUDIO_EXTENSIONS = {"wav", "mp3", "ogg", "flac"}


def allowed_file(filename: str, allowed_extensions: set) -> bool:
    """Check if the uploaded file has an allowed extension."""
    return "." in filename and filename.rsplit(".", 1)[1].lower() in allowed_extensions


def save_upload(file_storage, upload_folder: str = "outputs") -> str:
    """Safely save an uploaded file to the specified directory."""
    os.makedirs(upload_folder, exist_ok=True)
    filename = secure_filename(file_storage.filename)
    if not filename:
        filename = "upload"
    filepath = os.path.join(upload_folder, filename)
    file_storage.save(filepath)
    return filepath
