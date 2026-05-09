"""
CLI tool for training YOLOv8 on the VisDrone dataset.
"""
import argparse
import logging
from ultralytics import YOLO

def main():
    logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
    
    parser = argparse.ArgumentParser(description="Train YOLOv8 on VisDrone dataset.")
    parser.add_argument("--model", type=str, default="yolov8n.pt", help="Base model to use (default: yolov8n.pt)")
    parser.add_argument("--data", type=str, default="configs/visdrone_finetune.yaml", help="Path to data config file")
    parser.add_argument("--epochs", type=int, default=100, help="Number of training epochs")
    parser.add_argument("--imgsz", type=int, default=640, help="Image size for training")
    parser.add_argument("--batch", type=int, default=16, help="Batch size")
    parser.add_argument("--lr0", type=float, default=0.001, help="Initial learning rate")
    parser.add_argument("--mosaic", type=float, default=1.0, help="Mosaic augmentation probability")
    parser.add_argument("--device", type=int, default=0, help="CUDA device index to use")
    
    args = parser.parse_args()
    
    try:
        logging.info(f"Loading base model: {args.model}")
        model = YOLO(args.model)
        
        logging.info("Starting training process...")
        model.train(**vars(args))
        logging.info("Training completed successfully.")
    except Exception as e:
        logging.error(f"Training failed: {e}", exc_info=True)

if __name__ == "__main__":
    main()
