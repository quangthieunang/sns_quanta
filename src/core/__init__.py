"""Core mathematical and architectural components of SNS-QuanTA."""

from .covariance import CovarianceCollector, FisherCovarianceCollector, SharedCovarianceRegistry
from .injector import (
    DecomposedMultiheadAttention,
    LoRALinear,
    compute_total_tensor_anchor_loss,
    count_parameters,
    decompose_openai_clip_attention,
    get_adapter_layers,
    get_sns_quanta_layers,
    infer_shared_input_group,
    inject_adapters,
)
from .quanta_einsum import (
    QuantaEinsumEngine,
    build_axis_pairs,
    build_einsum_equations,
    compute_quanta_param_count,
)
from .sns_quanta_layer import SNSQuanTALinear

__all__ = [
    "QuantaEinsumEngine",
    "build_axis_pairs",
    "build_einsum_equations",
    "compute_quanta_param_count",
    "SNSQuanTALinear",
    "SharedCovarianceRegistry",
    "CovarianceCollector",
    "FisherCovarianceCollector",
    "DecomposedMultiheadAttention",
    "LoRALinear",
    "decompose_openai_clip_attention",
    "inject_adapters",
    "get_sns_quanta_layers",
    "get_adapter_layers",
    "compute_total_tensor_anchor_loss",
    "count_parameters",
    "infer_shared_input_group",
]
