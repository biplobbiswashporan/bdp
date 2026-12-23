# BD Photo Studio — AI Passport-size Photo Maker

A FastAPI website that accepts a photo, removes its background with `rembg` (U²-Net), detects a face with OpenCV Haar cascades, crops to a selected aspect ratio, composites a solid background and exports a 300-DPI JPEG.

## Important Bangladesh compliance note

Do not market the output as guaranteed compliant with Bangladesh e-passport requirements. Bangladesh's official e-passport portal says the applicant's photograph is normally captured at biometric enrolment; it lists exceptions for some minors. See https://www.epassport.gov.bd/landing/faqs/4. A Bangladesh mission FAQ also documents special newborn-photo requirements that vary by mission: https://file.mofa.gov.bd/uploads/c49ddbb6-9c7c-43ff-bcf3-a10ce9ed7bd7/65c/125/d65/65c125d65cfa7220645798.pdf

The presets in this app are general print/photo formats. Verify the exact dimensions, background and other rules with the receiving authority before use.

## Run locally

Python 3.11 is recommended.

```bash
python -m venv .venv
# Windows: .venv\\Scripts\\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
uvicorn app:app --reload
```

Open http://127.0.0.1:8000. The first background-removal request downloads the U²-Net model and can take longer.

## Deploy

1. Push this folder to a GitHub repository.
2. Create a new Web Service on Render and connect the repository.
3. Render detects `render.yaml` and builds the Docker image.
4. Wait for the first build and model initialization.
5. Test with several image types and check output dimensions and print size.

## Current MVP limitations

- Face detection uses a lightweight Haar cascade and may fail on side-facing, low-light or occluded faces. If no face is found, it uses a centre crop.
- There is no manual crop editor yet; always inspect the output.
- Background removal can create hair-edge artefacts. This MVP does not guarantee official acceptance.
- Uploaded photos are processed in memory and not intentionally written to disk. For production, add rate limiting, request-size limits at the proxy, HTTPS, monitoring, a clear privacy policy and automatic cleanup if temporary storage is introduced.
- The first U²-Net model load is memory-intensive; deploy on a service with sufficient RAM (at least 2 GB recommended).

## Next production upgrades

1. Replace Haar detection with MediaPipe Face Detection or a robust landmark model.
2. Add manual crop/zoom/position controls and a before/after view.
3. Add print-sheet generation (4x6 inch and A4 PDF).
4. Add configurable authority-specific presets backed by official documentation and a review date.
5. Add optional local-browser processing for stronger privacy.
6. Add automated tests for output dimensions, EXIF orientation, invalid files and large uploads.
