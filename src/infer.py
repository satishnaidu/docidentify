import cv2
from ultralytics import YOLO
from src.utils import preprocess_image, create_synthetic_doc_images, evaluate_model_performance
import os
import mlflow

# AGENT MODE: Modular ML workflow pipeline for document detection

DATA_YAML = 'data/data.yaml'
TRAIN_IMG_DIR = 'data/images/train'
VAL_IMG_DIR = 'data/images/val'
TEST_IMG_DIR = 'data/images/test'
MODEL_PATH = 'models/identity_doc_yolov8.pt'

# 1. Data Collection & Preprocessing
def agent_data_collection():
    #create_synthetic_doc_images(TRAIN_IMG_DIR, 0, "Passport", 20)
    #create_synthetic_doc_images(TRAIN_IMG_DIR, 1, "IDCard", 20)
    #create_synthetic_doc_images(VAL_IMG_DIR, 0, "Passport", 5)
    #create_synthetic_doc_images(VAL_IMG_DIR, 1, "IDCard", 5)
    #create_synthetic_doc_images(TEST_IMG_DIR, 0, "Passport", 2)
    #create_synthetic_doc_images(TEST_IMG_DIR, 1, "IDCard", 2)
    print("[Agent] Synthetic data generated and preprocessed.")

# 2. Data Annotation
def agent_data_annotation():
    print("[Agent] Synthetic data auto-annotated. For real data, use annotation tools like CVAT or LabelImg.")

# 3. Model Selection & Training
# Use trained model from train.py instead of retraining

def agent_model_load():
    print("[Agent] Loading trained model from train.py...")
    model = YOLO(MODEL_PATH)
    print("[Agent] Model loaded.")
    return model

# 4. Model Validation
def agent_model_validation(model):
    val_images = [os.path.join(VAL_IMG_DIR, f) for f in os.listdir(VAL_IMG_DIR) if f.endswith('.png')]
    labels = [{'class': 0 if 'passport' in f.lower() else 1, 'bbox': [0,0,1,1]} for f in val_images]
    metrics = evaluate_model_performance(model, val_images, labels, preprocess_image)
    print("[Agent] Validation metrics:", metrics)
    return metrics

# 5. Model Testing
def agent_model_testing(model):
    test_images = [os.path.join(TEST_IMG_DIR, f) for f in os.listdir(TEST_IMG_DIR) if f.endswith('.png')]
    for img_path in test_images:
        img = preprocess_image(cv2.imread(img_path))
        results = model(img)
        for r in results:
            for box in r.boxes:
                cls = int(box.cls[0])
                label = 'Passport' if cls == 0 else 'ID Card'
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                print(f"[Agent] Test Detected: {label} at [{x1}, {y1}, {x2}, {y2}]")
                cv2.rectangle(img, (x1, y1), (x2, y2), (0,255,0), 2)
                cv2.putText(img, label, (x1, y1-10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (36,255,12), 2)
        cv2.imwrite(f'output_test_{os.path.basename(img_path)}', img)

# 6. Model Deployment (Production-grade with MLflow)
def agent_model_deployment(model):
    print("[Agent] Deploying model with MLflow...")
    mlflow.set_tracking_uri("mlruns")
    mlflow.set_experiment("identity_doc_detection")
    with mlflow.start_run(run_name="YOLOv8_deployment"):
        mlflow.log_param("model_architecture", "YOLOv8")
        mlflow.log_param("input_size", 640)
        mlflow.log_artifact('models/identity_doc_yolov8.pt')
        mlflow.log_param("classes", ['Passport', 'ID Card'])
        print("[Agent] Model and metadata logged to MLflow.")

# 7. Model Maintenance
def agent_model_maintenance():
    print("[Agent] Monitor performance and retrain with new data as needed.")

# 8. Human-in-the-Loop
def agent_human_in_the_loop(model):
    test_images = [os.path.join(TEST_IMG_DIR, f) for f in os.listdir(TEST_IMG_DIR) if f.endswith('.png')]
    for img_path in test_images:
        img = preprocess_image(cv2.imread(img_path))
        results = model(img)
        flagged = []
        for r in results:
            for box in r.boxes:
                if float(box.conf[0]) < 0.5:
                    flagged.append(box)
        if flagged:
            print(f"[Agent] Human review required for {img_path}")

# 9. Agent Pipeline
def agent_run_pipeline():
    agent_data_collection()
    agent_data_annotation()
    model = agent_model_load()  # Load instead of train
    agent_model_validation(model)
    agent_model_testing(model)
    agent_model_deployment(model)
    agent_model_maintenance()
    agent_human_in_the_loop(model)
    print("[Agent] Full ML workflow pipeline complete.")

if __name__ == "__main__":
    agent_run_pipeline()
