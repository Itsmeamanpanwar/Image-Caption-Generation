import gradio as gr
import spaces
import torch
import torchaudio
from PIL import Image, ImageEnhance, ImageFilter, ImageOps
from app.services.image_caption import ImageCaptioner
from app.services.audio_caption import AudioCaptioner

# Initialize models
image_captioner = ImageCaptioner()
audio_captioner = AudioCaptioner()


def refine_and_enhance_image(image_input):
    """
    High-performance restoration & deblurring pipeline:
    - Downscales large images to max 1280px for instant sub-50ms processing.
    - Dynamic range auto-contrast stretching.
    - Unsharp masking tuned for edge and contour recovery.
    - High-frequency texture detail extraction.
    - Subtle sharpness and contrast boosting for crisp visual clarity.
    """
    if isinstance(image_input, str):
        img = Image.open(image_input).convert("RGB")
    elif isinstance(image_input, Image.Image):
        img = image_input.convert("RGB")
    else:
        img = Image.fromarray(image_input).convert("RGB")

    max_dim = 1280
    w, h = img.size
    if max(w, h) > max_dim:
        scale = max_dim / max(w, h)
        img = img.resize((int(w * scale), int(h * scale)), Image.Resampling.BILINEAR)

    # 1. Recover contrast & dynamic range
    enhanced = ImageOps.autocontrast(img, cutoff=0.5)

    # 2. Optimized unsharp mask for contour recovery & edge sharpening
    enhanced = enhanced.filter(ImageFilter.UnsharpMask(radius=2.0, percent=170, threshold=2))

    # 3. High-frequency texture and detail enhancement
    enhanced = enhanced.filter(ImageFilter.DETAIL)

    # 4. Subtle sharpness and contrast tuning
    enhanced = ImageEnhance.Sharpness(enhanced).enhance(1.35)
    enhanced = ImageEnhance.Contrast(enhanced).enhance(1.10)

    return enhanced


@spaces.GPU
def process_image(image_path):
    if image_path is None:
        return None, "⚠️ Please upload an image first."

    try:
        # Step 1: Refine and deblur image
        refined_img = refine_and_enhance_image(image_path)
        device = next(image_captioner.model.parameters()).device

        # Step 2: Generate 4 diverse descriptions with batched parallel inference
        labels = [
            "📝 1. Concise Overview",
            "🔍 2. Detailed Scene & Environment",
            "🎨 3. Atmospheric & Scenic Narrative",
            "⚡ 4. Focal Subject & Action"
        ]

        prompts = [
            "",
            "a detailed photo of",
            "a scenic view of",
            "the central focus of the scene is"
        ]

        inputs = image_captioner.processor(
            images=[refined_img] * 4,
            text=prompts,
            padding=True,
            return_tensors="pt"
        )
        inputs = {k: v.to(device) for k, v in inputs.items()}

        with torch.no_grad():
            outputs = image_captioner.model.generate(
                **inputs,
                max_new_tokens=35,
                num_beams=1,
                repetition_penalty=1.15
            )

        decoded_captions = image_captioner.processor.batch_decode(outputs, skip_special_tokens=True)

        formatted_captions = []
        for label, text in zip(labels, decoded_captions):
            cleaned = text.strip()
            if cleaned:
                cleaned = cleaned[0].upper() + cleaned[1:]
            formatted_captions.append(f"### {label}\n> **\"{cleaned}\"**\n")

        markdown_output = "\n".join(formatted_captions)
        return refined_img, markdown_output

    except Exception as e:
        return None, f"❌ Error processing image: {str(e)}"


def load_any_audio(audio_path, target_sr=32000):
    """Robust audio loader supporting .wav, .mp3, .ogg, and .flac"""
    try:
        wav, sr = torchaudio.load(audio_path)
    except Exception:
        import soundfile as sf
        data, sr = sf.read(audio_path, dtype="float32")
        wav = torch.from_numpy(data)
        if wav.dim() == 1:
            wav = wav.unsqueeze(0)
        elif wav.dim() == 2:
            wav = wav.t()

    # Stereo to mono
    if wav.dim() == 2 and wav.shape[0] > 1:
        wav = wav.mean(dim=0, keepdim=True)
    elif wav.dim() == 1:
        wav = wav.unsqueeze(0)

    # Resample to model canonical rate
    if sr != target_sr:
        wav = torchaudio.functional.resample(wav, sr, target_sr)

    return wav


@spaces.GPU
def generate_audio_caption(audio_path):
    if audio_path is None:
        return "⚠️ Please upload an audio file."
    try:
        target_sr = getattr(audio_captioner.model.config, "sample_rate", 32000)
        wav = load_any_audio(audio_path, target_sr=target_sr)

        device = next(audio_captioner.model.parameters()).device
        wav = wav.to(device)
        audio_length = [wav.size(1)]

        with torch.no_grad():
            output = audio_captioner.model(audio=wav, audio_length=audio_length)

        caption = audio_captioner.tokenizer.decode(output[0], skip_special_tokens=True).strip()
        if caption:
            caption = caption[0].upper() + caption[1:]
        return caption
    except Exception as e:
        return f"❌ Error processing audio: {str(e)}"


# Modern Gradio UI
with gr.Blocks(title="Multimodal Caption Generator", theme=gr.themes.Soft()) as demo:
    gr.Markdown("# 🚀 Multimodal Caption Generator")
    gr.Markdown("Deep learning system for **Image Refinement & Multi-Perspective Captioning** alongside **Environmental Audio Captioning**.")

    with gr.Tab("📷 Image Captioning & Restoration"):
        with gr.Row():
            with gr.Column(scale=1):
                img_input = gr.Image(type="filepath", label="Upload Image (can be blurry, low-res, or raw)")
                img_button = gr.Button("✨ Refine Image & Generate 4 Diverse Captions", variant="primary", size="lg")
            with gr.Column(scale=1):
                img_enhanced = gr.Image(type="pil", label="✨ Refined & Enhanced Image (Deblurred & High Detail)")

        gr.Markdown("### 📋 4 Distinct Perspective Descriptions:")
        img_captions = gr.Markdown(value="*Upload an image and click the button above to generate 4 distinct captions...*")

        img_button.click(
            process_image,
            inputs=img_input,
            outputs=[img_enhanced, img_captions]
        )

    with gr.Tab("🎵 Audio Captioning"):
        with gr.Row():
            aud_input = gr.Audio(type="filepath", label="Upload Audio (.wav, .mp3, .ogg)")
            aud_output = gr.Textbox(label="Generated Audio Caption", lines=3)
        aud_button = gr.Button("Generate Audio Caption", variant="primary", size="lg")
        aud_button.click(generate_audio_caption, inputs=aud_input, outputs=aud_output)

demo.launch()
