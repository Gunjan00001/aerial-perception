"""
ONNX runtime based object detector for YOLOv8 models, optimized for edge inference.
"""
import cv2
import numpy as np
import onnxruntime as ort
from collections import namedtuple
from typing import List, Tuple

Detection = namedtuple('Detection', ['x1', 'y1', 'x2', 'y2', 'class_id', 'class_name', 'confidence'])

class OnnxDetector:
    """
    Detector class for running YOLOv8 ONNX models using ONNXRuntime.
    """
    
    # VisDrone class mapping
    CLASSES = {
        0: 'pedestrian', 1: 'people', 2: 'bicycle', 3: 'car', 4: 'van',
        5: 'truck', 6: 'tricycle', 7: 'awning-tricycle', 8: 'bus', 9: 'motor'
    }

    def __init__(self, model_path: str, conf_thresh: float = 0.25, iou_thresh: float = 0.45, input_size: int = 640):
        """
        Initialize the OnnxDetector.

        Args:
            model_path (str): Path to the .onnx model file.
            conf_thresh (float): Confidence threshold for detections.
            iou_thresh (float): IoU threshold for Non-Maximum Suppression.
            input_size (int): Image size the model expects (assumes square input).
        """
        self.model_path = model_path
        self.conf_thresh = conf_thresh
        self.iou_thresh = iou_thresh
        self.input_size = input_size
        
        # Initialize ONNX session
        sess_options = ort.SessionOptions()
        sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        
        self.session = ort.InferenceSession(model_path, sess_options=sess_options, providers=['CPUExecutionProvider'])
        self.input_name = self.session.get_inputs()[0].name
        self.output_name = self.session.get_outputs()[0].name
        
        # Warmup run to initialize computation graph
        try:
            dummy_input = np.zeros((1, 3, self.input_size, self.input_size), dtype=np.float32)
            self.session.run([self.output_name], {self.input_name: dummy_input})
        except Exception as e:
            import logging
            logging.warning(f"Warmup inference failed: {e}")

    def _letterbox(self, img: np.ndarray, new_shape: Tuple[int, int], color: Tuple[int, int, int] = (114, 114, 114)) -> Tuple[np.ndarray, float, Tuple[float, float]]:
        """
        Resize and pad image while meeting stride-multiple constraints.
        """
        shape = img.shape[:2]  # current shape [height, width]
        
        # Scale ratio (new / old)
        r = min(new_shape[0] / shape[0], new_shape[1] / shape[1])
        
        # Compute padding
        new_unpad = int(round(shape[1] * r)), int(round(shape[0] * r))
        dw, dh = new_shape[1] - new_unpad[0], new_shape[0] - new_unpad[1]  # wh padding
        
        dw /= 2  # divide padding into 2 sides
        dh /= 2
        
        if shape[::-1] != new_unpad:  # resize
            img = cv2.resize(img, new_unpad, interpolation=cv2.INTER_LINEAR)
            
        top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
        left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
        
        img = cv2.copyMakeBorder(img, top, bottom, left, right, cv2.BORDER_CONSTANT, value=color)  # add border
        return img, r, (dw, dh)

    def _nms(self, boxes: np.ndarray, scores: np.ndarray, iou_threshold: float) -> List[int]:
        """
        Pure NumPy implementation of Non-Maximum Suppression.
        """
        if len(boxes) == 0:
            return []
            
        x1 = boxes[:, 0]
        y1 = boxes[:, 1]
        x2 = boxes[:, 2]
        y2 = boxes[:, 3]
        
        areas = (x2 - x1) * (y2 - y1)
        order = scores.argsort()[::-1]
        
        keep = []
        while order.size > 0:
            i = order[0]
            keep.append(i)
            
            if order.size == 1:
                break
                
            xx1 = np.maximum(x1[i], x1[order[1:]])
            yy1 = np.maximum(y1[i], y1[order[1:]])
            xx2 = np.minimum(x2[i], x2[order[1:]])
            yy2 = np.minimum(y2[i], y2[order[1:]])
            
            w = np.maximum(0.0, xx2 - xx1)
            h = np.maximum(0.0, yy2 - yy1)
            inter = w * h
            
            iou = inter / (areas[i] + areas[order[1:]] - inter)
            
            inds = np.where(iou <= iou_threshold)[0]
            order = order[inds + 1]
            
        return keep

    def detect(self, frame: np.ndarray) -> List[Detection]:
        """
        Run inference on a single frame and return detections.

        Args:
            frame (np.ndarray): Input BGR image (from cv2).

        Returns:
            List[Detection]: List of parsed and filtered detections.
        """
        # Preprocessing
        img, ratio, (dw, dh) = self._letterbox(frame, (self.input_size, self.input_size))
        
        # Convert to RGB, HWC to CHW, normalize to [0, 1]
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = img.transpose((2, 0, 1))
        img = np.ascontiguousarray(img).astype(np.float32) / 255.0
        
        # Add batch dimension
        img = np.expand_dims(img, axis=0)
        
        # Inference
        outputs = self.session.run([self.output_name], {self.input_name: img})
        preds = outputs[0]  # Shape [1, 4+num_classes, num_anchors]
        
        # Postprocessing
        preds = np.squeeze(preds)
        preds = preds.transpose()
        
        boxes = preds[:, :4]
        scores_matrix = preds[:, 4:]
        
        class_ids = np.argmax(scores_matrix, axis=1)
        confidences = np.max(scores_matrix, axis=1)
        
        # Filter by confidence
        mask = confidences > self.conf_thresh
        boxes = boxes[mask]
        class_ids = class_ids[mask]
        confidences = confidences[mask]
        
        if len(boxes) == 0:
            return []
            
        # Convert cx, cy, w, h to x1, y1, x2, y2
        x1 = boxes[:, 0] - boxes[:, 2] / 2
        y1 = boxes[:, 1] - boxes[:, 3] / 2
        x2 = boxes[:, 0] + boxes[:, 2] / 2
        y2 = boxes[:, 1] + boxes[:, 3] / 2
        
        boxes_xyxy = np.stack([x1, y1, x2, y2], axis=1)
        
        # Apply NMS per class
        detections = []
        unique_classes = np.unique(class_ids)
        for cls in unique_classes:
            cls_mask = class_ids == cls
            cls_boxes = boxes_xyxy[cls_mask]
            cls_confs = confidences[cls_mask]
            
            keep_idx = self._nms(cls_boxes, cls_confs, self.iou_thresh)
            
            for idx in keep_idx:
                # Scale boxes back to original image shape
                bx1 = (cls_boxes[idx][0] - dw) / ratio
                by1 = (cls_boxes[idx][1] - dh) / ratio
                bx2 = (cls_boxes[idx][2] - dw) / ratio
                by2 = (cls_boxes[idx][3] - dh) / ratio
                
                det = Detection(
                    x1=int(round(bx1)),
                    y1=int(round(by1)),
                    x2=int(round(bx2)),
                    y2=int(round(by2)),
                    class_id=int(cls),
                    class_name=self.CLASSES.get(int(cls), 'unknown'),
                    confidence=float(cls_confs[idx])
                )
                detections.append(det)
                
        return detections
