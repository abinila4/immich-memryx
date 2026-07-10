from typing import Any

import cv2
import numpy as np
from numpy.typing import NDArray
from PIL import Image
from rapidocr.ch_ppocr_det.utils import DBPostProcess
from rapidocr.inference_engine.base import FileInfo, InferSession
from rapidocr.utils.download_file import DownloadFile, DownloadFileInput
from rapidocr.utils.typings import EngineType, LangDet, OCRVersion, TaskType
from rapidocr.utils.typings import ModelType as RapidModelType

from immich_ml.config import log
from immich_ml.models.base import InferenceModel
from immich_ml.schemas import ModelFormat, ModelSession, ModelTask, ModelType
from immich_ml.sessions.ort import OrtSession

from .schemas import TextDetectionOutput


class TextDetector(InferenceModel):
    depends = []
    identity = (ModelType.DETECTION, ModelTask.OCR)

    def __init__(self, model_name: str, **model_kwargs: Any) -> None:
        super().__init__(model_name.split("__")[-1], **model_kwargs)
        self.max_resolution = 736
        self.mean = np.array([0.5, 0.5, 0.5], dtype=np.float32)
        self.std_inv = np.float32(1.0) / (np.array([0.5, 0.5, 0.5], dtype=np.float32) * 255.0)
        self._empty: TextDetectionOutput = {
            "boxes": np.empty(0, dtype=np.float32),
            "scores": np.empty(0, dtype=np.float32),
        }
        self.postprocess = DBPostProcess(
            thresh=0.3,
            box_thresh=model_kwargs.get("minScore", 0.5),
            max_candidates=1000,
            unclip_ratio=1.6,
            use_dilation=True,
            score_mode="fast",
        )
        # Letterbox metadata for MemryX coordinate adjustment
        self.letterbox_scale = 1.0
        self.letterbox_h = 0
        self.letterbox_w = 0

    def _download(self) -> None:
        model_info = InferSession.get_model_url(
            FileInfo(
                engine_type=EngineType.ONNXRUNTIME,
                ocr_version=OCRVersion.PPOCRV5,
                task_type=TaskType.DET,
                lang_type=LangDet.CH,
                model_type=RapidModelType.MOBILE if "mobile" in self.model_name else RapidModelType.SERVER,
            )
        )
        # Download to ONNX format path, not DFP
        onnx_path = self.model_path_for_format(ModelFormat.ONNX)
        download_params = DownloadFileInput(
            file_url=model_info["model_dir"],
            sha256=model_info["SHA256"],
            save_path=onnx_path,
            logger=log,
        )
        DownloadFile.run(download_params)

    def _load(self) -> ModelSession:
        return super()._load()

    # partly adapted from RapidOCR
    def _predict(self, inputs: Image.Image) -> TextDetectionOutput:
        w, h = inputs.size
        if w < 32 or h < 32:
            return self._empty
        
        # Check if using MemryX by checking session type
        from immich_ml.sessions.memryx import MemryxSession
        is_memryx = isinstance(self.session, MemryxSession)
        
        # Use MemryX-specific transform or standard RapidOCR transform
        if is_memryx:
            transformed_input = self._transform_memryx(inputs)
        else:
            transformed_input = self._transform(inputs)
            
        out = self.session.run(None, {"x": transformed_input})[0]
        
        # Check if MemryX letterbox padding was applied
        if self.letterbox_h > 0:  # Letterbox padding was applied in _transform_memryx
            # MemryX padded to 416x416 - use full padded size for postprocessing
            boxes, scores = self.postprocess(out, (416, 416))
            
            # Adjust boxes from padded space back to original image space
            if len(boxes) > 0:
                # Calculate padding offsets
                pad_h = (416 - self.letterbox_h) // 2
                pad_w = (416 - self.letterbox_w) // 2
                
                # Remove padding offset and scale back to original image coordinates
                boxes[:, :, 0] = (boxes[:, :, 0] - pad_w) / self.letterbox_scale  # x coords
                boxes[:, :, 1] = (boxes[:, :, 1] - pad_h) / self.letterbox_scale  # y coords
        else:
            # Regular ONNX session or no padding needed, use original dimensions
            boxes, scores = self.postprocess(out, (h, w))
            
        if len(boxes) == 0:
            return self._empty
        return {
            "boxes": self.sorted_boxes(boxes),
            "scores": np.array(scores, dtype=np.float32),
        }

    # adapted from RapidOCR
    def _transform(self, img: Image.Image) -> NDArray[np.float32]:
        if img.height < img.width:
            ratio = float(self.max_resolution) / img.height
        else:
            ratio = float(self.max_resolution) / img.width
        ratio = min(ratio, 1.0)

        resize_h = int(img.height * ratio)
        resize_w = int(img.width * ratio)

        resize_h = int(round(resize_h / 32) * 32)
        resize_w = int(round(resize_w / 32) * 32)
        resized_img = img.resize((int(resize_w), int(resize_h)), resample=Image.Resampling.LANCZOS)

        img_np: NDArray[np.float32] = cv2.cvtColor(np.array(resized_img, dtype=np.float32), cv2.COLOR_RGB2BGR)  # type: ignore
        img_np -= self.mean
        img_np *= self.std_inv
        img_np = np.transpose(img_np, (2, 0, 1))
        return np.expand_dims(img_np, axis=0)

    def _transform_memryx(self, img: Image.Image) -> NDArray[np.float32]:
        """
        MemryX-optimized preprocessing with letterbox padding.
        Single transform from original image directly to 416x416 with no intermediate scaling.
        This avoids double downscaling for better accuracy.
        
        Key difference from ONNX: Pads BEFORE normalizing for correct background color.
        """
        orig_w, orig_h = img.size
        target_size = 416
        
        # Calculate scale to fit within target_size x target_size
        scale = min(target_size / orig_w, target_size / orig_h)
        scale = min(scale, 1.0)  # Don't upscale
        
        # Calculate new dimensions (multiples of 32)
        new_w = int(orig_w * scale)
        new_h = int(orig_h * scale)
        new_w = int(round(new_w / 32) * 32)
        new_h = int(round(new_h / 32) * 32)
        new_w = min(new_w, target_size)
        new_h = min(new_h, target_size)
        
        # Resize (same as original - LANCZOS is best quality)
        resized_img = img.resize((new_w, new_h), resample=Image.Resampling.LANCZOS)
        
        # Convert to numpy BGR (same as original)
        img_np: NDArray[np.float32] = cv2.cvtColor(
            np.array(resized_img, dtype=np.float32), cv2.COLOR_RGB2BGR
        )  # type: ignore
        
        # Create padded canvas BEFORE normalization
        # Use gray (127.5) for padding - matches typical document backgrounds better than black
        pad_value = 127.5  # Mid-gray in 0-255 range
        padded = np.full((target_size, target_size, 3), pad_value, dtype=np.float32)
        
        # Calculate padding offsets (center the image)
        pad_h = (target_size - new_h) // 2
        pad_w = (target_size - new_w) // 2
        
        # Place resized image in center (BEFORE normalization)
        padded[pad_h:pad_h + new_h, pad_w:pad_w + new_w] = img_np
        
        # NOW normalize the entire padded image (same as original transform)
        # This ensures padding has correct normalized value
        padded -= self.mean
        padded *= self.std_inv
        
        # Store metadata for coordinate adjustment in _predict()
        self.letterbox_scale = scale
        self.letterbox_h = new_h
        self.letterbox_w = new_w
        
        # Transpose and add batch dimension (HWC -> NCHW)
        padded = np.transpose(padded, (2, 0, 1))
        return np.expand_dims(padded, axis=0)

    def sorted_boxes(self, dt_boxes: NDArray[np.float32]) -> NDArray[np.float32]:
        if len(dt_boxes) == 0:
            return dt_boxes

        # Sort by y, then identify lines, then sort by (line, x)
        y_order = np.argsort(dt_boxes[:, 0, 1], kind="stable")
        sorted_y = dt_boxes[y_order, 0, 1]

        line_ids = np.empty(len(dt_boxes), dtype=np.int32)
        line_ids[0] = 0
        np.cumsum(np.abs(np.diff(sorted_y)) >= 10, out=line_ids[1:])

        # Create composite sort key for final ordering
        # Shift line_ids by large factor, add x for tie-breaking
        sort_key = line_ids[y_order] * 1e6 + dt_boxes[y_order, 0, 0]
        final_order = np.argsort(sort_key, kind="stable")
        sorted_boxes: NDArray[np.float32] = dt_boxes[y_order[final_order]]
        return sorted_boxes

    def configure(self, **kwargs: Any) -> None:
        if (max_resolution := kwargs.get("maxResolution")) is not None:
            self.max_resolution = max_resolution
        if (min_score := kwargs.get("minScore")) is not None:
            self.postprocess.box_thresh = min_score
        if (score_mode := kwargs.get("scoreMode")) is not None:
            self.postprocess.score_mode = score_mode
