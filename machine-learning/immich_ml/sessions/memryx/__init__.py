from __future__ import annotations

from pathlib import Path
from typing import Any, NamedTuple
from queue import Queue, Empty
from threading import Event, Thread, Lock

import numpy as np
from numpy.typing import NDArray

from immich_ml.config import log, settings
from immich_ml.schemas import SessionNode

try:
    from memryx import AsyncAccl
    is_available = True
except ImportError:
    log.debug("MemryX is not available")
    is_available = False

is_available = is_available and settings.memryx


MODEL_CONFIGS = {
    "facial-recognition": {
        "detection": {
            "input_shape": (1, 3, 640, 640),
            "output_shapes": [
                (12800, 1), (12800, 4), (12800, 10),
                (3200, 1), (3200, 4), (3200, 10),
                (800, 1), (800, 4), (800, 10),
            ],
            "needs_reorder": True,
        },
        "recognition": {
            "input_shape": (1, 3, 112, 112),
            "output_shapes": [(1, 512)],
            "needs_reorder": False,
            "transpose_models": ["buffalo_l"],
        },
    },
    "ocr": {
        "detection": {
            "input_shape": (1, 3, 512, 512),
            "output_shapes": [],
            "needs_reorder": False,
        },
        "recognition": {
            "input_shape": (1, 3, 48, 320),
            "output_shapes": [],
            "needs_reorder": False,
        },
    },
    "clip": {
        "visual": {
            "input_shape": (1, 3, 224, 224),
            "output_shapes": [(1, 1024)],
            "needs_reorder": False,
        },
    },
}


class MemryxSession:
    """MemryX AsyncAccl session for hardware-accelerated inference."""

    def __init__(self, model_path: Path) -> None:
        if not is_available:
            raise RuntimeError("MemryX is not available!")

        self.model_path = model_path
        self.accl = AsyncAccl(dfp=str(model_path))
        self._lock = Lock()
        
        post_model_path = model_path.with_name("model_post.onnx")
        if post_model_path.exists():
            self.accl.set_postprocessing_model(str(post_model_path))

    def __del__(self) -> None:
        try:
            if hasattr(self, 'accl') and self.accl is not None:
                self.accl = None
        except Exception:
            pass

    def get_inputs(self) -> list[SessionNode]:
        task, model_type = self._get_model_info()
        
        if task not in MODEL_CONFIGS or model_type not in MODEL_CONFIGS[task]:
            return []
            
        input_shape = MODEL_CONFIGS[task][model_type]["input_shape"]
        if input_shape is None:
            return []
            
        return [MemryxNode(name="input", shape=input_shape)]

    def get_outputs(self) -> list[SessionNode]:
        task, model_type = self._get_model_info()
        
        if task not in MODEL_CONFIGS or model_type not in MODEL_CONFIGS[task]:
            return []
            
        output_shapes = MODEL_CONFIGS[task][model_type]["output_shapes"]
        if not output_shapes:
            return []
            
        return [
            MemryxNode(name=f"output_{i}", shape=shape)
            for i, shape in enumerate(output_shapes)
        ]
    
    def _get_model_info(self) -> tuple[str, str]:
        return self._get_model_info_from_path(self.model_path)
    
    @staticmethod
    def _get_model_info_from_path(model_path: Path) -> tuple[str, str]:
        path_str = str(model_path)
        
        if "facial-recognition" in path_str:
            task = "facial-recognition"
        elif "ocr" in path_str:
            task = "ocr"
        elif "clip" in path_str:
            task = "clip"
        else:
            task = "unknown"
        
        if "detection" in path_str:
            model_type = "detection"
        elif "recognition" in path_str:
            model_type = "recognition"
        elif "visual" in path_str:
            model_type = "visual"
        elif "textual" in path_str:
            model_type = "textual"
        else:
            model_type = "unknown"
            
        return task, model_type

    def run(
        self,
        output_names: list[str] | None,
        input_feed: dict[str, NDArray[np.float32]] | dict[str, NDArray[np.int32]],
        run_options: Any = None,
    ) -> list[NDArray[np.float32]]:
        with self._lock:
            input_array = next(iter(input_feed.values()))
            task, model_type = self._get_model_info()
            
            if task == "facial-recognition" and model_type == "recognition":
                config = MODEL_CONFIGS[task][model_type]
                transpose_models = config.get("transpose_models", [])
                needs_transpose = any(model in str(self.model_path) for model in transpose_models)
                
                if needs_transpose and input_array.shape == (1, 3, 112, 112):
                    input_array = np.transpose(input_array, (2, 3, 0, 1))
            
            try:
                result = []
                frame_sent = [False]
                
                def input_callback():
                    if not frame_sent[0]:
                        frame_sent[0] = True
                        return input_array
                    else:
                        return None
                
                def output_callback(*outputs):
                    result.append(outputs)
                
                self.accl.connect_input(input_callback)
                self.accl.connect_output(output_callback)
                self.accl.wait()
                
                try:
                    self.accl.stop()
                except RuntimeError as e:
                    if "cannot join thread" not in str(e):
                        raise
                
                if result:
                    outputs = result[0]
                    output_list = [np.array(out) if not isinstance(out, np.ndarray) else out for out in outputs]
                    
                    if task in MODEL_CONFIGS and model_type in MODEL_CONFIGS[task]:
                        config = MODEL_CONFIGS[task][model_type]
                        if config.get("needs_reorder") and len(output_list) == 9:
                            output_list = [
                                output_list[0], output_list[3], output_list[6],
                                output_list[1], output_list[4], output_list[7],
                                output_list[2], output_list[5], output_list[8],
                            ]
                    
                    return output_list
                else:
                    raise RuntimeError("No output received from MemryX accelerator")
                    
            except Exception as e:
                log.error("MemryX inference failed: %s", e)
                raise RuntimeError(f"MemryX inference failed: {e}")


class MemryxNode(NamedTuple):
    name: str | None
    shape: tuple[int, ...]


model_prefix = None

__all__ = ["MemryxSession", "MemryxNode", "is_available", "model_prefix"]