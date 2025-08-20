# Identity Document Detector

Production-grade Python project for detecting and classifying identity documents (Passport, ID Card) in images using YOLOv8. Includes API deployment (FastAPI), automated tests (pytest), and modular code.

## Features
- Detect and classify Passport vs. ID Card
- Bounding box localization
- Real-time inference
- FastAPI deployment
- Automated tests

## Setup
1. Install dependencies: `pip install -r src/requirements.txt`
2. Prepare dataset in YOLO format under `data/`
3. Train model: `python src/train.py`
4. Run inference: `python src/infer.py`
5. Start API: `uvicorn src.api:app --reload`

## Testing
Run tests with: `pytest src/tests/`

## Directory Structure
- `src/` - Source code
- `data/` - Dataset
- `models/` - Saved weights
- `.github/` - Copilot instructions
- `.vscode/` - VS Code tasks

## License
MIT
