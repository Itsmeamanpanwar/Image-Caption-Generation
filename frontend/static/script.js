// ==========================================================================
// OmniCaption AI - Multimodal Vision & Audio Captioning Client Logic
// ==========================================================================

document.addEventListener("DOMContentLoaded", () => {
    setupImageDropZone();
    setupAudioDropZone();
    pollModelStatus();
});

// --------------------------------------------------------------------------
// Image Captioning Handlers
// --------------------------------------------------------------------------

function setupImageDropZone() {
    const dropZone = document.getElementById("imageDropZone");
    const fileInput = document.getElementById("imageInput");
    const label = document.getElementById("imageFileName");

    if (!dropZone || !fileInput) return;

    dropZone.addEventListener("click", () => fileInput.click());

    fileInput.addEventListener("change", () => {
        if (fileInput.files.length > 0) {
            const file = fileInput.files[0];
            label.textContent = `${file.name} (${(file.size / 1024).toFixed(1)} KB)`;
            previewSelectedImage(file);
        }
    });

    ["dragenter", "dragover"].forEach(evt => {
        dropZone.addEventListener(evt, (e) => {
            e.preventDefault();
            e.stopPropagation();
            dropZone.classList.add("dragover");
        });
    });

    ["dragleave", "drop"].forEach(evt => {
        dropZone.addEventListener(evt, (e) => {
            e.preventDefault();
            e.stopPropagation();
            dropZone.classList.remove("dragover");
        });
    });

    dropZone.addEventListener("drop", (e) => {
        if (e.dataTransfer.files && e.dataTransfer.files.length > 0) {
            fileInput.files = e.dataTransfer.files;
            const file = e.dataTransfer.files[0];
            label.textContent = `${file.name} (${(file.size / 1024).toFixed(1)} KB)`;
            previewSelectedImage(file);
        }
    });
}

function previewSelectedImage(file) {
    const origImg = document.getElementById("originalPreview");
    const previewSec = document.getElementById("previewSection");
    const origBadge = document.getElementById("origDimBadge");

    if (origImg && previewSec) {
        origImg.src = URL.createObjectURL(file);
        previewSec.style.display = "block";

        origImg.onload = () => {
            if (origBadge) {
                origBadge.textContent = `${origImg.naturalWidth} × ${origImg.naturalHeight}px`;
            }
        };
    }
}

async function generateCaption() {
    const input = document.getElementById("imageInput");
    const btn = document.getElementById("generateImgBtn");
    const spinner = document.getElementById("imgSpinner");
    const btnText = document.getElementById("imgBtnText");

    const previewSec = document.getElementById("previewSection");
    const captionsSec = document.getElementById("captionsSection");

    const textConcise = document.getElementById("textConcise");
    const textScene = document.getElementById("textScene");
    const textAtmospheric = document.getElementById("textAtmospheric");
    const textFocal = document.getElementById("textFocal");

    if (!input || input.files.length === 0) {
        alert("Please select or drop an image first.");
        return;
    }

    const file = input.files[0];
    previewSelectedImage(file);

    // UI Loading state
    if (btn) btn.disabled = true;
    if (spinner) spinner.style.display = "inline-block";
    if (btnText) btnText.textContent = "Synthesizing 4 Perspectives...";

    if (previewSec) previewSec.style.display = "block";
    if (captionsSec) captionsSec.style.display = "block";

    [textConcise, textScene, textAtmospheric, textFocal].forEach(el => {
        if (el) el.innerHTML = "<em>Analyzing visual semantics...</em>";
    });

    const formData = new FormData();
    formData.append("image", file);

    try {
        const response = await fetch("/caption/image", {
            method: "POST",
            body: formData
        });

        const data = await response.json();

        if (response.ok && data.captions) {
            if (textConcise) {
                textConcise.textContent = data.captions["Concise Overview"] || data.caption || "A clear visual description.";
            }
            if (textScene) {
                textScene.textContent = data.captions["Detailed Scene & Environment"] || "Detailed environmental context.";
            }
            if (textAtmospheric) {
                textAtmospheric.textContent = data.captions["Atmospheric & Scenic Narrative"] || "Atmospheric setting and mood.";
            }
            if (textFocal) {
                textFocal.textContent = data.captions["Focal Subject & Action"] || "Focal subject action and focus.";
            }
        } else {
            alert(data.error || "Failed to process image.");
        }
    } catch (err) {
        console.error(err);
        alert("An error occurred while communicating with the image captioning service.");
    } finally {
        if (btn) btn.disabled = false;
        if (spinner) spinner.style.display = "none";
        if (btnText) btnText.textContent = "Generate 4 Captions";
    }
}

async function loadSampleImage() {
    try {
        const label = document.getElementById("imageFileName");
        if (label) label.textContent = "Loading sample image...";

        const sampleUrl = "/outputs/sample-city-park-400x300.jpg";
        const response = await fetch(sampleUrl);
        const blob = await response.blob();
        const file = new File([blob], "sample-city-park.jpg", { type: "image/jpeg" });

        const input = document.getElementById("imageInput");
        const dataTransfer = new DataTransfer();
        dataTransfer.items.add(file);
        input.files = dataTransfer.files;

        if (label) label.textContent = `${file.name} (${(file.size / 1024).toFixed(1)} KB)`;
        previewSelectedImage(file);

        generateCaption();
    } catch (err) {
        console.error("Failed to load sample image:", err);
        alert("Could not load sample image. Please select an image file manually.");
    }
}

// --------------------------------------------------------------------------
// Audio Captioning Handlers
// --------------------------------------------------------------------------

function setupAudioDropZone() {
    const dropZone = document.getElementById("audioDropZone");
    const fileInput = document.getElementById("audioInput");
    const label = document.getElementById("audioFileName");
    const playerContainer = document.getElementById("audioPlayerContainer");
    const audioElement = document.getElementById("audioElement");

    if (!dropZone || !fileInput) return;

    dropZone.addEventListener("click", () => fileInput.click());

    function handleAudioSelected(file) {
        label.textContent = `${file.name} (${(file.size / 1024).toFixed(1)} KB)`;
        if (playerContainer && audioElement) {
            audioElement.src = URL.createObjectURL(file);
            playerContainer.style.display = "block";
        }
    }

    fileInput.addEventListener("change", () => {
        if (fileInput.files.length > 0) {
            handleAudioSelected(fileInput.files[0]);
        }
    });

    ["dragenter", "dragover"].forEach(evt => {
        dropZone.addEventListener(evt, (e) => {
            e.preventDefault();
            e.stopPropagation();
            dropZone.classList.add("dragover");
        });
    });

    ["dragleave", "drop"].forEach(evt => {
        dropZone.addEventListener(evt, (e) => {
            e.preventDefault();
            e.stopPropagation();
            dropZone.classList.remove("dragover");
        });
    });

    dropZone.addEventListener("drop", (e) => {
        if (e.dataTransfer.files && e.dataTransfer.files.length > 0) {
            fileInput.files = e.dataTransfer.files;
            handleAudioSelected(e.dataTransfer.files[0]);
        }
    });
}

async function generateAudioCaption() {
    const input = document.getElementById("audioInput");
    const btn = document.getElementById("generateAudioBtn");
    const spinner = document.getElementById("audioSpinner");
    const btnText = document.getElementById("audioBtnText");

    const captionsSec = document.getElementById("audioCaptionsSection");

    const textOverview = document.getElementById("audioTextOverview");
    const textEvent = document.getElementById("audioTextEvent");
    const textAmbience = document.getElementById("audioTextAmbience");
    const textRhythm = document.getElementById("audioTextRhythm");

    if (!input || input.files.length === 0) {
        alert("Please select or drop an audio file first (.wav, .mp3, .ogg, .flac).");
        return;
    }

    const file = input.files[0];

    // UI Loading state
    if (btn) btn.disabled = true;
    if (spinner) spinner.style.display = "inline-block";
    if (btnText) btnText.textContent = "Synthesizing 4 Acoustic Captions...";

    if (captionsSec) captionsSec.style.display = "block";

    [textOverview, textEvent, textAmbience, textRhythm].forEach(el => {
        if (el) el.innerHTML = "<em>Analyzing acoustic waveforms & spectrogram...</em>";
    });

    const formData = new FormData();
    formData.append("audio", file);

    try {
        const response = await fetch("/caption/audio", {
            method: "POST",
            body: formData
        });

        const data = await response.json();

        if (response.ok && data.captions) {
            if (textOverview) {
                textOverview.textContent = data.captions["Acoustic Scene Overview"] || data.caption || "Acoustic event detected.";
            }
            if (textEvent) {
                textEvent.textContent = data.captions["Primary Sound Event"] || "Primary sound event detected.";
            }
            if (textAmbience) {
                textAmbience.textContent = data.captions["Ambient & Environmental Context"] || "Ambient background sound.";
            }
            if (textRhythm) {
                textRhythm.textContent = data.captions["Dynamic Soundscape & Rhythm"] || "Acoustic rhythm and progression.";
            }
        } else {
            alert(data.error || "Failed to generate audio captions.");
        }
    } catch (err) {
        console.error(err);
        alert("An error occurred while communicating with the audio model service.");
    } finally {
        if (btn) btn.disabled = false;
        if (spinner) spinner.style.display = "none";
        if (btnText) btnText.textContent = "Generate 4 Audio Captions";
    }
}

async function loadSampleAudio() {
    try {
        const label = document.getElementById("audioFileName");
        const playerContainer = document.getElementById("audioPlayerContainer");
        const audioElement = document.getElementById("audioElement");

        if (label) label.textContent = "Loading sample audio...";

        const sampleUrl = "/outputs/fifths.wav";
        const response = await fetch(sampleUrl);
        const blob = await response.blob();
        const file = new File([blob], "sample-siren-acoustic.wav", { type: "audio/wav" });

        const input = document.getElementById("audioInput");
        const dataTransfer = new DataTransfer();
        dataTransfer.items.add(file);
        input.files = dataTransfer.files;

        if (label) label.textContent = `${file.name} (${(file.size / 1024).toFixed(1)} KB)`;
        if (playerContainer && audioElement) {
            audioElement.src = URL.createObjectURL(file);
            playerContainer.style.display = "block";
        }

        generateAudioCaption();
    } catch (err) {
        console.error("Failed to load sample audio:", err);
        alert("Could not load sample audio. Please select an audio file manually.");
    }
}

// --------------------------------------------------------------------------
// Copy Caption Utility
// --------------------------------------------------------------------------

function copyCaptionText(elementId, btnElement) {
    const el = document.getElementById(elementId);
    if (!el) return;

    const textToCopy = el.textContent.trim();
    if (!textToCopy || textToCopy.startsWith("Analyzing") || textToCopy.startsWith("Awaiting") || textToCopy.startsWith("Generating")) {
        return;
    }

    navigator.clipboard.writeText(textToCopy).then(() => {
        const originalText = btnElement.textContent;
        btnElement.textContent = "Copied";
        btnElement.style.color = "#000000";
        btnElement.style.backgroundColor = "#ffffff";
        btnElement.style.borderColor = "#ffffff";

        setTimeout(() => {
            btnElement.textContent = originalText;
            btnElement.style.color = "";
            btnElement.style.backgroundColor = "";
            btnElement.style.borderColor = "";
        }, 1800);
    }).catch(err => {
        console.error("Clipboard copy failed:", err);
    });
}

// --------------------------------------------------------------------------
// Model Warm-up Status Poller
// --------------------------------------------------------------------------

function pollModelStatus() {
    const pill = document.getElementById("modelStatusIndicator");
    const text = document.getElementById("modelStatusText");
    if (!pill || !text) return;

    fetch("/caption/status")
        .then(res => res.json())
        .then(data => {
            if (data.ready) {
                pill.className = "model-status-pill ready";
                text.textContent = "AI Models Ready";
            } else {
                pill.className = "model-status-pill warming";
                text.textContent = "Warming Up Engine...";
                setTimeout(pollModelStatus, 2500);
            }
        })
        .catch(() => {
            setTimeout(pollModelStatus, 3000);
        });
}
