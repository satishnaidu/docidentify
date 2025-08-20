import cv2
import time
from sklearn.metrics import precision_score, recall_score, f1_score, accuracy_score
import numpy as np
import os
import cv2
import numpy as np


def preprocess_image(img):
    if img is None:
        return None
    img = cv2.fastNlMeansDenoisingColored(img, None, 10, 10, 7, 21)
    img = cv2.resize(img, (640, 640))
    return img

def measure_inference_time(model, img, runs=10):
    """
    Measures average inference time for the given model and image.
    Args:
        model: YOLO model instance
        img: Preprocessed image (numpy array)
        runs: Number of runs to average
    Returns:
        avg_time: Average inference time in seconds
    """
    times = []
    for _ in range(runs):
        start = time.time()
        _ = model(img)
        times.append(time.time() - start)
    avg_time = sum(times) / len(times)
    return avg_time

def evaluate_model_performance(model, image_paths, labels, preprocess_fn, iou_threshold=0.5):
    """
    Evaluates model performance on a dataset.
    Args:
        model: YOLO model instance
        image_paths: List of image file paths
        labels: List of ground truth labels (dicts with 'class' and 'bbox')
        preprocess_fn: Function to preprocess images
        iou_threshold: IOU threshold for correct detection
    Returns:
        metrics: dict with accuracy, precision, recall, f1
    """
    y_true = []
    y_pred = []
    for img_path, gt in zip(image_paths, labels):
        img = preprocess_fn(cv2.imread(img_path))
        results = model(img)
        detected = False
        for r in results:
            for box in r.boxes:
                pred_cls = int(box.cls[0])
                pred_bbox = list(map(int, box.xyxy[0]))
                # Compare class
                y_pred.append(pred_cls)
                y_true.append(gt['class'])
                # Optionally, compare bbox IOU
                # iou = compute_iou(pred_bbox, gt['bbox'])
                # detected = iou >= iou_threshold and pred_cls == gt['class']
    metrics = {
        'accuracy': accuracy_score(y_true, y_pred),
        'precision': precision_score(y_true, y_pred, average='weighted', zero_division=0),
        'recall': recall_score(y_true, y_pred, average='weighted', zero_division=0),
        'f1': f1_score(y_true, y_pred, average='weighted', zero_division=0)
    }
    return metrics

# Optional: IOU calculation for bounding boxes

def compute_iou(boxA, boxB):
    """
    Computes Intersection over Union (IOU) between two bounding boxes.
    Args:
        boxA, boxB: [x1, y1, x2, y2]
    Returns:
        iou: float
    """
    xA = max(boxA[0], boxB[0])
    yA = max(boxA[1], boxB[1])
    xB = min(boxA[2], boxB[2])
    yB = min(boxA[3], boxB[3])
    interArea = max(0, xB - xA + 1) * max(0, yB - yA + 1)
    boxAArea = (boxA[2] - boxA[0] + 1) * (boxA[3] - boxA[1] + 1)
    boxBArea = (boxB[2] - boxB[0] + 1) * (boxB[3] - boxB[1] + 1)
    iou = interArea / float(boxAArea + boxBArea - interArea)
    return iou


def create_synthetic_doc_images(output_dir, class_id, label, num_images=10):
    os.makedirs(output_dir, exist_ok=True)
    label_dir = output_dir.replace('images', 'labels')
    os.makedirs(label_dir, exist_ok=True)
    for i in range(num_images):
        img = np.ones((640, 640, 3), dtype=np.uint8) * 255
        x1, y1 = np.random.randint(50, 200), np.random.randint(50, 200)
        x2, y2 = np.random.randint(400, 600), np.random.randint(400, 600)
        color = (0, 128, 255) if class_id == 0 else (0, 255, 128)
        cv2.rectangle(img, (x1, y1), (x2, y2), color, -1)
        cv2.putText(img, label, (x1+10, y1+60), cv2.FONT_HERSHEY_SIMPLEX, 2, (0,0,0), 4)
        img_path = os.path.join(output_dir, f"{label.lower()}_{i}.jpg")
        cv2.imwrite(img_path, img)
        xc = (x1 + x2) / 2 / 640
        yc = (y1 + y2) / 2 / 640
        w = (x2 - x1) / 640
        h = (y2 - y1) / 640
        label_path = os.path.join(label_dir, f"{label.lower()}_{i}.txt")
        with open(label_path, "w") as f:
            f.write(f"{class_id} {xc:.6f} {yc:.6f} {w:.6f} {h:.6f}\n")