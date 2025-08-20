import cv2
from src.infer import run_inference

def test_run_inference():
    # Use a sample image and model path
    try:
        run_inference('test_image.jpg', 'models/identity_doc_yolov8.pt')
    except Exception as e:
        assert False, f"Inference failed: {e}"
