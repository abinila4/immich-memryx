from __future__ import annotations

from pathlib import Path
from queue import Empty, Queue
from threading import Event, Thread
from typing import Any, NamedTuple
import uuid

import numpy as np
from numpy.typing import NDArray

from immich_ml.config import log, settings
from immich_ml.schemas import SessionNode

try:
    from memryx import mxapi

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
                (12800, 1),
                (12800, 4),
                (12800, 10),
                (3200, 1),
                (3200, 4),
                (3200, 10),
                (800, 1),
                (800, 4),
                (800, 10),
            ],
            "needs_reorder": True,
        },
        "recognition": {
            "input_shape": (1, 3, 112, 112),
            "output_shapes": [(1, 512)],
            "needs_reorder": False,
        },
    },
    "ocr": {
        "detection": {
            "input_shape": (1, 3, 416, 416),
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


class InferenceRequest(NamedTuple):
    """Single inference request."""

    request_id: str
    input_array: NDArray[np.float32]
    task: str
    model_type: str
    result_event: Event
    result: list[Any]


class MemryxSession:
    """MemryX MxAccl session."""

    def __init__(self, model_path: Path) -> None:
        if not is_available:
            raise RuntimeError("MemryX is not available!")

        self.model_path = model_path

        self.input_queue: Queue[InferenceRequest | None] = Queue()
        self.pending_queue: Queue[InferenceRequest] = Queue()

        self.active = True
        self.accl_error: Exception | None = None

        self.accl = mxapi.MxAccl(
            dfp_path=str(model_path),
        )

        post_model_path = model_path.with_name("model_post.onnx")

        if post_model_path.exists():
            self.accl.connect_post_model(
                str(post_model_path),
            )

        self.accl.connect_stream(
            self._input_callback,
            self._output_callback,
            stream_id=0,
            model_id=0,
        )

        self.worker_thread = Thread(
            target=self._accelerator_loop,
            name=(
                f"memryx-"
                f"{model_path.parent.name}-"
                f"{model_path.stem}"
            ),
            daemon=True,
        )
        self.worker_thread.start()

    def _input_callback(self, stream_id: int = 0):
        """Block until next request arrives."""

        request = self.input_queue.get()

        if request is None or not self.active:
            return None

        self.pending_queue.put(request)

        log.debug(
            "Sending %s/%s request %s to stream %s (shape: %s)",
            request.task,
            request.model_type,
            request.request_id,
            stream_id,
            request.input_array.shape,
        )

        return [request.input_array]

    def _output_callback(
        self,
        ofmaps,
        stream_id: int = 0,
    ) -> None:
        """Match outputs to their request."""

        try:
            request = self.pending_queue.get_nowait()
        except Empty:
            log.error(
                "Got output on stream %s but no pending request",
                stream_id,
            )
            return

        try:
            output_list = [
                output
                if isinstance(output, np.ndarray)
                else np.asarray(output)
                for output in ofmaps
            ]

            log.debug(
                "Got %d outputs for %s/%s request %s: %s",
                len(output_list),
                request.task,
                request.model_type,
                request.request_id,
                [output.shape for output in output_list],
            )

            config = MODEL_CONFIGS.get(
                request.task,
                {},
            ).get(request.model_type)

            if (
                config is not None
                and config.get("needs_reorder", False)
                and len(output_list) == 9
            ):
                # MemryX order:
                #
                # score8, box8, landmark8,
                # score16, box16, landmark16,
                # score32, box32, landmark32
                #
                # InsightFace expects:
                #
                # score8, score16, score32,
                # box8, box16, box32,
                # landmark8, landmark16, landmark32
                output_list = [
                    output_list[0],
                    output_list[3],
                    output_list[6],
                    output_list[1],
                    output_list[4],
                    output_list[7],
                    output_list[2],
                    output_list[5],
                    output_list[8],
                ]

                log.debug(
                    "Reordered face detection outputs for %s: %s",
                    request.request_id,
                    [output.shape for output in output_list],
                )

            request.result.append(output_list)

        except Exception as error:
            log.exception(
                "Failed to process output for request %s: %s",
                request.request_id,
                error,
            )

            request.result.append(None)

        finally:
            request.result_event.set()

    def _accelerator_loop(self) -> None:
        """Run accelerator in background."""

        try:
            self.accl.start()

            log.debug(
                "Started MemryX session: %s",
                self.model_path,
            )

            self.accl.wait()

        except Exception as error:
            self.accl_error = error

            if self.active:
                log.exception(
                    "MemryX accelerator failed for %s: %s",
                    self.model_path,
                    error,
                )

            self._fail_all_requests()

    def _fail_all_requests(self) -> None:
        """Fail all pending requests."""

        while True:
            try:
                request = self.pending_queue.get_nowait()
            except Empty:
                break

            if not request.result:
                request.result.append(None)

            request.result_event.set()

        while True:
            try:
                request = self.input_queue.get_nowait()
            except Empty:
                break

            if request is None:
                continue

            if not request.result:
                request.result.append(None)

            request.result_event.set()

    def close(self) -> None:
        """Stop accelerator and clean up."""

        if not getattr(self, "active", False):
            return

        self.active = False

        self.input_queue.put(None)

        accl = getattr(self, "accl", None)

        if accl is not None:
            try:
                accl.stop()
            except Exception:
                pass

        worker_thread = getattr(
            self,
            "worker_thread",
            None,
        )

        if (
            worker_thread is not None
            and worker_thread.is_alive()
        ):
            worker_thread.join(timeout=2.0)

        self._fail_all_requests()
        self.accl = None

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass

    def get_inputs(self) -> list[SessionNode]:
        task, model_type = self._get_model_info()

        config = MODEL_CONFIGS.get(
            task,
            {},
        ).get(model_type)

        if config is None:
            return []

        input_shape = config.get("input_shape")

        if input_shape is None:
            return []

        return [
            MemryxNode(
                name="input",
                shape=input_shape,
            )
        ]

    def get_outputs(self) -> list[SessionNode]:
        task, model_type = self._get_model_info()

        config = MODEL_CONFIGS.get(
            task,
            {},
        ).get(model_type)

        if config is None:
            return []

        output_shapes = config.get(
            "output_shapes",
            [],
        )

        return [
            MemryxNode(
                name=f"output_{index}",
                shape=shape,
            )
            for index, shape in enumerate(output_shapes)
        ]

    def _get_model_info(self) -> tuple[str, str]:
        return self._get_model_info_from_path(
            self.model_path,
        )

    @staticmethod
    def _get_model_info_from_path(
        model_path: Path,
    ) -> tuple[str, str]:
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

    def _prepare_input(
        self,
        input_array: NDArray[np.float32] | NDArray[np.int32],
        task: str,
        model_type: str,
    ) -> NDArray[np.float32]:
        """Convert to float32 and validate shape."""

        prepared_input = np.asarray(
            input_array,
            dtype=np.float32,
        )

        config = MODEL_CONFIGS.get(
            task,
            {},
        ).get(model_type)

        if config is None:
            log.warning(
                "No config for %s/%s, submitting as-is (shape: %s)",
                task,
                model_type,
                prepared_input.shape,
            )

            return prepared_input

        expected_shape = config.get("input_shape")

        if (
            expected_shape is not None
            and prepared_input.shape != expected_shape
        ):
            raise ValueError(
                "Invalid MemryX input shape for "
                f"{task}/{model_type}: "
                f"expected {expected_shape}, "
                f"got {prepared_input.shape}"
            )

        return prepared_input

    def run(
        self,
        output_names: list[str] | None,
        input_feed: (
            dict[str, NDArray[np.float32]]
            | dict[str, NDArray[np.int32]]
        ),
        run_options: Any = None,
    ) -> list[NDArray[np.float32]]:
        del output_names, run_options

        if not self.active:
            raise RuntimeError("MemryX session is closed")

        if self.accl_error is not None:
            raise RuntimeError(
                "MemryX accelerator previously failed: "
                f"{self.accl_error}"
            )

        if not input_feed:
            raise ValueError("input_feed cannot be empty")

        input_array = next(iter(input_feed.values()))
        task, model_type = self._get_model_info()

        prepared_input = self._prepare_input(
            input_array,
            task,
            model_type,
        )

        request = InferenceRequest(
            request_id=str(uuid.uuid4()),
            input_array=prepared_input,
            task=task,
            model_type=model_type,
            result_event=Event(),
            result=[],
        )

        log.debug(
            "Queued %s/%s request %s (shape: %s)",
            task,
            model_type,
            request.request_id,
            prepared_input.shape,
        )

        self.input_queue.put(request)

        if not request.result_event.wait(timeout=30.0):
            raise RuntimeError(
                "MemryX inference timed out after 30 seconds "
                f"for request {request.request_id} "
                f"using {task}/{model_type}"
            )

        if not request.result or request.result[0] is None:
            if self.accl_error is not None:
                raise RuntimeError(
                    "MemryX accelerator failed: "
                    f"{self.accl_error}"
                )

            raise RuntimeError(
                "No output was received from the MemryX accelerator "
                f"for {task}/{model_type}"
            )

        return request.result[0]


class MemryxNode(NamedTuple):
    name: str | None
    shape: tuple[int, ...]


model_prefix = None

__all__ = [
    "MemryxSession",
    "MemryxNode",
    "is_available",
    "model_prefix",
]