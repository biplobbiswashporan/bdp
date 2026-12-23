import io
import os
from typing import Optional

import cv2
import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import HTMLResponse, StreamingResponse
from PIL import Image, ImageOps
from rembg import remove, new_session

app = FastAPI(title="Bangladesh Passport Photo Maker", version="1.0.0")

# These are common document/photo presets, not a claim that every size is
# accepted for every Bangladesh passport or visa process.
PRESETS = {
    "35x45": (413, 531),       # 35 x 45 mm at 300 DPI
    "45x55": (531, 650),       # 45 x 55 mm at 300 DPI
    "25x30": (295, 354),       # 25 x 30 mm at 300 DPI
    "3r": (1050, 1500),        # 3.5 x 5 in at 300 DPI
}

session = None


def get_session():
    global session
    if session is None:
        session = new_session("u2net")
    return session


def detect_face_box(image: Image.Image) -> Optional[tuple]:
    rgb = np.array(image.convert("RGB"))
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    detector = cv2.CascadeClassifier(cascade_path)
    faces = detector.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(50, 50))
    if len(faces) == 0:
        return None
    # Use the largest detected face.
    x, y, w, h = max(faces, key=lambda f: f[2] * f[3])
    return int(x), int(y), int(w), int(h)


def crop_to_portrait(image: Image.Image, target_ratio: float) -> Image.Image:
    w, h = image.size
    face = detect_face_box(image)
    if face:
        x, y, fw, fh = face
        # Face height is targeted at roughly 70% of final frame height.
        crop_h = min(float(h), fh / 0.70)
        crop_w = crop_h * target_ratio
        cx = x + fw / 2
        # Place the face slightly above the vertical centre.
        cy = y + fh * 0.43
        left = cx - crop_w / 2
        top = cy - crop_h * 0.43
        # Shift crop inside source bounds without changing its ratio.
        if crop_w > w:
            crop_w = float(w)
            crop_h = crop_w / target_ratio
        if crop_h > h:
            crop_h = float(h)
            crop_w = crop_h * target_ratio
        left = min(max(0.0, left), w - crop_w)
        top = min(max(0.0, top), h - crop_h)
        box = (int(left), int(top), int(left + crop_w), int(top + crop_h))
        return image.crop(box)

    # Fallback: centre crop if no face is detected. User must inspect framing.
    current_ratio = w / h
    if current_ratio > target_ratio:
        new_w = int(h * target_ratio)
        left = (w - new_w) // 2
        return image.crop((left, 0, left + new_w, h))
    new_h = int(w / target_ratio)
    top = (h - new_h) // 2
    return image.crop((0, top, w, top + new_h))


@app.get("/", response_class=HTMLResponse)
def home():
    with open("templates/index.html", "r", encoding="utf-8") as f:
        return f.read()


@app.post("/api/process")
async def process_photo(
    file: UploadFile = File(...),
    preset: str = Form("35x45"),
    background: str = Form("white"),
):
    if preset not in PRESETS:
        raise HTTPException(400, "Unknown photo size preset")
    if background not in {"white", "lightgrey", "blue"}:
        raise HTTPException(400, "Unsupported background colour")
    if file.content_type not in {"image/jpeg", "image/png", "image/webp"}:
        raise HTTPException(400, "Upload a JPG, PNG or WEBP image")

    raw = await file.read()
    if len(raw) > 12 * 1024 * 1024:
        raise HTTPException(413, "Image must be 12 MB or smaller")
    try:
        source = Image.open(io.BytesIO(raw))
        source = ImageOps.exif_transpose(source).convert("RGB")
    except Exception:
        raise HTTPException(400, "The uploaded image could not be read")
    if source.width < 250 or source.height < 250:
        raise HTTPException(400, "Please upload a higher-resolution image")

    try:
        # Background removal is AI segmentation; original facial pixels are retained.
        cutout = remove(source, session=get_session()).convert("RGBA")
    except Exception as exc:
        raise HTTPException(500, f"Background removal failed: {str(exc)[:160]}")

    # Crop based on detected face in the original photo, then composite on a solid background.
    crop = crop_to_portrait(cutout, PRESETS[preset][0] / PRESETS[preset][1])
    bg = {
        "white": (255, 255, 255, 255),
        "lightgrey": (230, 230, 230, 255),
        "blue": (70, 130, 190, 255),
    }[background]
    canvas = Image.new("RGBA", crop.size, bg)
    canvas.alpha_composite(crop)
    output = canvas.convert("RGB").resize(PRESETS[preset], Image.Resampling.LANCZOS)

    buf = io.BytesIO()
    output.save(buf, format="JPEG", quality=95, optimize=True, dpi=(300, 300))
    buf.seek(0)
    return StreamingResponse(
        buf,
        media_type="image/jpeg",
        headers={"Content-Disposition": f'attachment; filename="passport-photo-{preset}.jpg"',
                 "Cache-Control": "no-store"},
    )
