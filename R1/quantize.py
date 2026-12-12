"""Post-training quantization of the thesis model: R1's three settings.

fp32      the model as trained (32-bit floats)
int8      every nn.Linear stores 8-bit weights; activations are converted to 8-bit per input
int8-emb  int8, plus the 3 embedding tables stored as 8-bit with one scale per row

"""

import warnings

import torch
from torch.ao.quantization import quantize_dynamic

# the two settings are defined (and exported) in the qconfig submodule
from torch.ao.quantization.qconfig import (
    QConfig,
    default_dynamic_qconfig,
    float_qparams_weight_only_qconfig,
)

from data_and_model_repos import QUANT_ENGINE, QUANT_METHODS


def quantize(model, method):
    """Return the model at the chosen precision. fp32 returns the model unchanged."""
    assert (
        method in QUANT_METHODS
    ), f"unknown method {method!r}; choose from {QUANT_METHODS}"
    if method == "fp32":
        return model
    torch.backends.quantized.engine = QUANT_ENGINE
    spec: dict[type[torch.nn.Module], QConfig] = {
        torch.nn.Linear: default_dynamic_qconfig  # 8-bit weights, activations per input
    }
    if method == "int8-emb":
        spec[torch.nn.Embedding] = (
            float_qparams_weight_only_qconfig  # one scale per row
        )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        # returns a quantized copy; the fp32 model passed in is left unchanged
        return quantize_dynamic(  # pyright: ignore[reportDeprecated]
            model, qconfig_spec=spec, dtype=torch.qint8
        )
