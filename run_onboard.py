"""
Main execution script for running inference and telemetry onboard a Raspberry Pi.
"""
import argparse
import cv2
import time
import logging
from queue import Queue
from threading import Thread

from detector import OnnxDetector
from mavlink_emitter import MAVLinkEmitter

# Global queue for streaming if enabled
ground_station_stream = Queue(maxsize=10)

def stream_worker():
    """
    Background worker to handle streaming annotated frames.
    """
    while True:
        frame = ground_station_stream.get()
        if frame is None:
            break
        # Mock streaming implementation - in a real scenario, this could be RTMP/WebRTC
        pass

def main():
    logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
    
    parser = argparse.ArgumentParser(description="Run YOLOv8 inference onboard Pi with MAVLink.")
    parser.add_argument("--model", type=str, required=True, help="Path to ONNX model")
    parser.add_argument("--source", type=str, default="0", help="Camera index (0) or video file path")
    parser.add_argument("--mavlink", type=str, default=None, help="MAVLink connection string (e.g. /dev/ttyAMA0,57600)")
    parser.add_argument("--stream", action="store_true", help="Enable pushing annotated frames to ground station stream")
    parser.add_argument("--conf", type=float, default=0.25, help="Confidence threshold")
    
    args = parser.parse_args()

    # Initialize Detector
    detector = OnnxDetector(model_path=args.model, conf_thresh=args.conf)
    
    # Initialize MAVLink
    emitter = None
    if args.mavlink:
        emitter = MAVLinkEmitter(connection_string=args.mavlink)
        
    # Start stream worker if needed
    if args.stream:
        Thread(target=stream_worker, daemon=True).start()

    # Open Video Capture
    if args.source.isdigit():
        cap = cv2.VideoCapture(int(args.source))
    else:
        cap = cv2.VideoCapture(args.source)
        
    if not cap.isOpened():
        logging.error(f"Could not open video source {args.source}")
        return

    logging.info("Starting inference loop...")
    frame_id = 0
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                logging.warning("Video stream ended or frame drop.")
                break
            
        start_time = time.time()
        
        # 1. Inference
        detections = detector.detect(frame)
        
        # 2. Get Telemetry & Emit
        if emitter:
            lat, lon, alt = emitter.get_gps()
            emitter.emit(detections, lat, lon, frame_id)
            
        # Compute latency
        latency_ms = (time.time() - start_time) * 1000
        if frame_id % 30 == 0:  # Log periodically to avoid log flooding
            logging.info(f"Frame {frame_id} | Detections: {len(detections)} | Latency: {latency_ms:.2f} ms")
        
        # 3. Stream Annotation
        if args.stream and not ground_station_stream.full():
            # Annotate frame
            annotated_frame = frame.copy()
            for det in detections:
                cv2.rectangle(annotated_frame, (det.x1, det.y1), (det.x2, det.y2), (0, 255, 0), 2)
                cv2.putText(annotated_frame, f"{det.class_name} {det.confidence:.2f}", 
                            (det.x1, det.y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
            ground_station_stream.put(annotated_frame)
            
        frame_id += 1

    except KeyboardInterrupt:
        logging.info("Inference stopped by user (Ctrl+C).")
    except Exception as e:
        logging.error(f"Fatal error during inference: {e}", exc_info=True)
    finally:
        logging.info("Releasing video capture and shutting down.")
        cap.release()

if __name__ == "__main__":
    main()
