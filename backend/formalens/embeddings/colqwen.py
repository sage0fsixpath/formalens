"""ColQwen2 multi-vector embedder (colpali-engine). Lazy-loaded, unloadable, one model in GPU memory at a time.

Padding tokens are removed using the attention mask before vectors are stored, so stored embeddings match
what MaxSim should see. The model id and adapter revision are part of the cache key, so changing the
model invalidates cached embeddings.
"""

from __future__ import annotations

import gc
import logging
from collections.abc import Sequence
from typing import Any

import numpy as np
from PIL import Image

log = logging.getLogger(__name__)

DEFAULT_MODEL = "vidore/colqwen2-v1.0"


class ColQwen2Embedder:
    def __init__(
        self,
        model_id: str = DEFAULT_MODEL,
        device: str | None = None,
        max_image_tokens: int | None = None,
        processor_id: str | None = None,
    ):
        """``model_id`` may be a Hub id or a local PEFT adapter directory; the processor defaults to ``model_id``
        and should point to the released checkpoint when loading a locally fine-tuned adapter."""
        self.model_id = model_id
        self.processor_id = processor_id or model_id
        self.device = device
        self.max_image_tokens = max_image_tokens
        self._model: Any = None
        self._processor: Any = None

    @property
    def loaded(self) -> bool:
        return self._model is not None

    def load(self) -> None:
        if self._model is not None:
            return
        import torch
        from colpali_engine.models import ColQwen2, ColQwen2Processor

        device = self.device or ("cuda:0" if torch.cuda.is_available() else "cpu")
        bf16 = device.startswith("cuda") and torch.cuda.get_device_capability(0)[0] >= 8
        dtype = torch.bfloat16 if bf16 else (torch.float16 if device.startswith("cuda") else torch.float32)
        log.info("loading %s on %s (%s)", self.model_id, device, dtype)
        self._model = ColQwen2.from_pretrained(
            self.model_id, torch_dtype=dtype, device_map=device, low_cpu_mem_usage=True
        ).eval()
        kwargs = {"max_num_visual_tokens": self.max_image_tokens} if self.max_image_tokens else {}
        self._processor = ColQwen2Processor.from_pretrained(self.processor_id, **kwargs)

    def unload(self) -> None:
        self._model = None
        self._processor = None
        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except ImportError:
            pass

    def _run(self, batch: Any) -> list[np.ndarray]:
        import torch

        batch = batch.to(self._model.device)
        with torch.no_grad():
            emb = self._model(**batch)
        mask = batch["attention_mask"].bool()
        return [emb[i][mask[i]].float().cpu().numpy().astype(np.float16) for i in range(emb.shape[0])]

    def embed_images(self, images: Sequence[Image.Image], batch_size: int = 1) -> list[np.ndarray]:
        self.load()
        out: list[np.ndarray] = []
        for i in range(0, len(images), batch_size):
            out.extend(
                self._run(self._processor.process_images([im.convert("RGB") for im in images[i : i + batch_size]]))
            )
        return out

    def embed_queries(self, queries: Sequence[str], batch_size: int = 8) -> list[np.ndarray]:
        self.load()
        out: list[np.ndarray] = []
        for i in range(0, len(queries), batch_size):
            out.extend(self._run(self._processor.process_queries(list(queries[i : i + batch_size]))))
        return out
