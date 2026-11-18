"""Pass-through converter for the car model classifier head.

Used by the ``mm_model`` nvinfer@attribute_model element. A converter makes Savant set
DeepStream ``network-type=100`` (custom) and ``output-tensor-meta=1``, so the raw model
head output is available to Python instead of being reduced to an argmax label by
DeepStream's built-in classifier parser.

The converter just forwards the raw logits as an attribute value; all smoothing and
classification happen in :class:`traffic_analizer.model_logit_smoothing.ModelLogitSmoothing`.
"""

from typing import Any, List, Optional, Tuple

import numpy as np

from savant.base.converter import BaseAttributeModelOutputConverter
from savant.base.model import AttributeModel


class ModelLogitsConverter(BaseAttributeModelOutputConverter):
    """Emits the model-head logits verbatim as an attribute (no softmax/argmax)."""

    def __init__(self, attr_name: str = 'car_model_logits', **kwargs):
        super().__init__(**kwargs)
        self.attr_name = attr_name

    def __call__(
        self,
        *output_layers: np.ndarray,
        model: AttributeModel,
        roi: Tuple[float, float, float, float],
    ) -> Optional[List[Tuple[str, Any, Optional[float]]]]:
        logits = np.asarray(output_layers[0]).reshape(-1)
        return [(self.attr_name, logits.tolist(), None)]
