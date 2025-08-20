from ultralytics import YOLO
from utils import create_synthetic_doc_images

def train_yolo(data_yaml, epochs=50, imgsz=640, weights=None):
    model = YOLO('yolov8n.pt' if weights is None else weights)
    model.train(data=data_yaml, epochs=epochs, imgsz=imgsz)
    model.save('models/identity_doc_yolov8.pt')

if __name__ == "__main__":
    train_yolo('data/data.yaml')
