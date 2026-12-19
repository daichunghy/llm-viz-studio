# Vendored & modified from llmviz by Hesham Haroon (Apache-2.0, https://github.com/h9-tec/llmviz).
# Licensed under Apache-2.0; see NOTICE and LICENSE. Modifications: renamed to Skemora engine (app.engine), branding/scope ids updated.
"""Normalize a HuggingFace config.json into an ArchSpec and estimate parameter counts."""

from __future__ import annotations

from enum import StrEnum
from math import isqrt
from typing import Any

from pydantic import BaseModel, Field

from .domains import (
    DomainClassification,
    PerLayerSchedule,
    QuantizationInfo,
    classify_domain_architecture,
    unwrap_composite_config,
)

QWEN_HYBRID_TYPES = (
    "qwen3_5", "qwen3_5_moe", "qwen4_moe",
    "qwen3_5_vision", "qwen3_5_moe_vision", "qwen4_moe_vision",
)
QWEN_VL_TYPES = ("qwen2_vl", "qwen2_5_vl", "qwen3_vl", "qwen3_vl_moe", *QWEN_HYBRID_TYPES)

# model_types that apply RMSNorm to Q/K heads (note: qwen2 / qwen2.5 do NOT use QK-norm)
QK_NORM_MODEL_TYPES = {
    "qwen3",
    "qwen3_moe",
    "qwen4_moe",
    "qwen4_moe_text",
    "qwen3_next",
    "qwen3_5", "qwen3_5_text", "qwen3_5_moe", "qwen3_5_moe_text", "qwen3.5",
    "qwen3_vl",
    "qwen3_vl_moe",
    "qwen3_vl_text",
    "qwen3_vl_moe_text",
    "olmo2",
    "olmo3",
    "gemma3",
    "gemma3_text",
}
POST_NORM_MODEL_TYPES = {"olmo2", "olmo3"}  # norm applied to sublayer output, before the residual add
SANDWICH_NORM_MODEL_TYPES = {"gemma2", "gemma3", "gemma3_text"}
ENCODER_ONLY_MODEL_TYPES = {
    "bert",
    "roberta",
    "xlm-roberta",
    "xlm_roberta",
    "mpnet",
    "modernbert",
    "nomic_bert",
    "gte",
    "deberta",
    "deberta-v2",
    "deberta_v2",
    "distilbert",
    "camembert",
    "albert",
    "electra",
    "ernie",
}
_ENCODER_ONLY_ARCH_PREFIXES = (
    "Bert",
    "Roberta",
    "XLMRoberta",
    "MPNet",
    "ModernBert",
    "NomicBert",
    "Gte",
    "DistilBert",
    "Deberta",
    "Camembert",
    "Albert",
    "Electra",
    "Ernie",
)
_ENCODER_ONLY_ARCH_SUFFIXES = (
    "Model",
    "ForMaskedLM",
    "ForSequenceClassification",
    "ForTokenClassification",
    "ForQuestionAnswering",
    "ForMultipleChoice",
    "ForNextSentencePrediction",
)

VISION_MODEL_TYPES = {
    "vit",
    "clip_vision_model",
    "siglip_vision_model",
    "siglip2_vision_model",
    "dinov2",
    "dinov2_with_registers",
    "pixtral",
    "intern_vit_6b",
    "internvl_vision",
}

VISION_ARCHS = {
    "ViTModel",
    "ViTForImageClassification",
    "CLIPVisionModel",
    "CLIPVisionModelWithProjection",
    "SiglipVisionModel",
    "Siglip2VisionModel",
    "Dinov2Model",
    "Dinov2ForImageClassification",
    "Dinov2WithRegistersModel",
    "PixtralVisionModel",
    "InternVisionModel",
}
DUAL_ENCODER_ARCHS = {"CLIPModel", "SiglipModel", "Siglip2Model"}


def _hybrid_note(cfg: dict, layers: int) -> str | None:
    """Summarize non-standard token mixers (linear attention, SSM/Mamba, conv) from
    whichever encoding the config uses — new architectures keep inventing new ones."""
    lt = cfg.get("layer_types")
    if lt and isinstance(lt, list):
        counts: dict[str, int] = {}
        for v in lt:
            counts[v] = counts.get(v, 0) + 1
        exotic = {
            k: n
            for k, n in counts.items()
            if k not in ("full_attention", "sliding_attention", "attention")
        }
        if exotic:
            attn = layers - sum(exotic.values())
            parts = " + ".join(f"{n} {k.replace('_', ' ')}" for k, n in exotic.items())
            return f"{parts} : {attn} attention layers"
    la = cfg.get("linear_attn_config")
    if isinstance(la, dict) and la.get("kda_layers"):
        return f"{len(la['kda_layers'])} linear-attention (KDA) : {len(la.get('full_attn_layers', []))} full attention layers"
    if cfg.get("full_attn_idxs") is not None:
        full = len(cfg["full_attn_idxs"])
        return f"{layers - full} conv-mixer : {full} full attention layers"
    if cfg.get("attn_type_list"):
        al = cfg["attn_type_list"]
        return f"{al.count(0)} lightning (linear) : {al.count(1)} softmax attention layers"
    if any(k.startswith("linear_") for k in cfg):
        return "hybrid: linear-attention mixer on most layers"
    if any(k.startswith(("mamba_", "ssm_")) for k in cfg):
        return "hybrid: Mamba/SSM mixer layers"
    return None


class ModelModality(StrEnum):
    LLM = "llm"
    ENCODER_ONLY = "encoder_only"
    ENCODER_DECODER = "encoder_decoder"
    VISION = "vision"
    VLM = "vlm"


class EncoderDecoderSpec(BaseModel):
    encoder_layers: int
    decoder_layers: int
    encoder_hidden_size: int
    decoder_hidden_size: int
    encoder_heads: int
    decoder_heads: int
    encoder_kv_heads: int
    decoder_kv_heads: int
    encoder_intermediate_size: int
    decoder_intermediate_size: int
    relative_attention_num_buckets: int | None = None
    chronos: dict[str, Any] | None = None


class ParamSource(StrEnum):
    SAFETENSORS = "safetensors"
    CONFIG_ESTIMATE = "config_estimate"
    PARTIAL = "partial"
    UNKNOWN = "unknown"


class AttentionKind(StrEnum):
    MHA = "MHA"
    GQA = "GQA"
    MQA = "MQA"
    MLA = "MLA"


class MLAConfig(BaseModel):
    q_lora_rank: int | None
    kv_lora_rank: int
    qk_nope_head_dim: int
    qk_rope_head_dim: int
    v_head_dim: int


class Attention(BaseModel):
    kind: AttentionKind
    num_heads: int
    num_kv_heads: int
    head_dim: int
    sliding_window: int | None = None
    sliding_pattern: str | None = None  # e.g. "5:1 local:global", "alternating"
    qk_norm: bool = False
    qk_norm_per_head: bool = True  # False for OLMo2 (full num_heads*head_dim)
    attention_bias: bool = False
    qkv_bias: bool | None = None
    o_proj_bias: bool | None = None
    mla: MLAConfig | None = None


class MoE(BaseModel):
    num_experts: int
    experts_per_tok: int
    shared_experts: int = 0
    moe_intermediate_size: int
    dense_layers: int = 0  # leading layers that use a dense FFN instead
    decoder_sparse_step: int = 1
    mlp_only_layers: list[int] = Field(default_factory=list)
    shared_expert_intermediate_size: int | None = None


class VisionAttention(BaseModel):
    kind: AttentionKind = AttentionKind.MHA
    num_heads: int
    num_kv_heads: int
    head_dim: int
    is_causal: bool = False  # INVARIANT: Vision encoders are NEVER causal
    attention_mode: str = "bidirectional"  # bidirectional | windowed_plus_full | block_diagonal
    window_size: int | None = None
    fullatt_block_indexes: list[int] | None = None
    qk_norm: bool = False
    qkv_fused: bool = False
    bias: bool = True


class VisionSpec(BaseModel):
    model_type: str
    hidden_size: int
    num_layers: int
    num_global_layers: int = 0
    intermediate_size: int
    mlp_type: str = "mlp"  # mlp | swiglu
    activation: str = "gelu"
    patch_embed_kind: str = "conv2d"  # conv2d | conv3d | linear
    patch_size: int | None = None
    temporal_patch_size: int | None = None
    image_size: int | list[int] | None = None
    num_channels: int = 3
    num_patches: int | None = None
    has_cls_token: bool = False
    num_register_tokens: int = 0
    num_vision_tokens: int | None = None
    positional: str = "learned_abs"  # learned_abs | rope_2d | gated_tile_learned | none
    rope_theta: float | None = None
    norm_type: str = "layernorm"  # layernorm | rmsnorm
    pre_norm: bool = False
    post_norm: bool = True
    layerscale: bool = False
    attention: VisionAttention
    intermediate_layers_indices: list[int] | None = None
    vision_output_dim: int | None = None
    max_num_tiles: int | None = None
    head_type: str = "none"  # none | classifier | projection | map_head | pooler
    num_labels: int | None = None
    projection_dim: int | None = None
    stages: list[dict[str, int]] | None = None
    estimated_params: int = 0


class ProjectorSpec(BaseModel):
    kind: str = "none"
    in_dim: int
    hidden_dim: int | None = None
    out_dim: int
    spatial_merge_size: int = 1
    downsample_ratio: float | None = None
    vision_feature_layer: int | list[int] | None = None
    vision_feature_select_strategy: str | None = None
    tokens_per_image: int | None = None
    activation: str | None = None
    has_norm: bool = False
    estimated_params: int = 0


class FusionSpec(BaseModel):
    strategy: str = "token_concat"  # token_concat | cross_attention
    cross_attention_layers: list[int] = Field(default_factory=list)
    image_token_bidirectional: bool = False
    mrope_section: list[int] | None = None
    image_token_index: int | None = None


class NgramTable(BaseModel):
    layer: int
    order: int
    headsPerOrder: int
    rows: int
    width: int
    shards: int
    kernel: int


def _ngram_tables(cfg: dict) -> list[NgramTable]:
    ids = cfg.get("ple_layer_ids")
    if not isinstance(ids, list) or not ids or len(ids) > 256:
        return []
    layers = cfg.get("num_hidden_layers")
    if type(layers) is not int or not all(type(i) is int and 0 < i <= layers for i in ids):
        return []
    order, per = cfg.get("ngram_size"), cfg.get("heads_per_ngram")
    base, pad = cfg.get("ngram_vocab_size_base"), cfg.get("make_ngram_vocab_size_divisible_by")
    dim, shards, kernel = cfg.get("ple_embed_dim"), cfg.get("split_ngram_parts", 1), cfg.get("ple_conv_kernel_size")
    if not all(type(n) is int and 0 < n <= 2**31 for n in (order, per, base, pad, dim, shards, kernel)):
        return []
    heads = (order - 1) * per
    if not heads or heads * len(ids) > 1024 or dim % heads:
        return []

    # Prime-sized hash buckets continue across layers. Only the table is padded.
    bucket = base - 1
    tables = []
    for layer in ids:
        total = 0
        for _ in range(heads):
            bucket += 1
            while bucket < 2 or any(bucket % i == 0 for i in range(2, isqrt(bucket) + 1)):
                bucket += 1
            total += bucket
        tables.append(NgramTable(layer=layer - 1, order=order, headsPerOrder=per,
                                 rows=((total + pad - 1) // pad) * pad, width=dim // heads,
                                 shards=shards, kernel=kernel))
    return tables


class DeltaSpec(BaseModel):
    keyHeads: int
    valueHeads: int
    keyDim: int
    valueDim: int
    kernel: int
    streams: int | None = None
    indexBudget: int | None = None
    tables: list[NgramTable] = Field(default_factory=list)

    def params(self, h: int) -> int:
        v = self.valueHeads * self.valueDim
        qkv = 2 * self.keyHeads * self.keyDim + v
        return h * (qkv + 2 * v + 2 * self.valueHeads) + self.kernel * qkv + 2 * self.valueHeads + self.valueDim


def _delta_spec(cfg: dict, model_type: str) -> DeltaSpec | None:
    if model_type.removesuffix("_text") not in ("qwen4_moe", "qwen3_5", "qwen3_5_moe"):
        return None
    dims = [cfg.get("linear_" + key) for key in ("num_key_heads", "num_value_heads", "key_head_dim", "value_head_dim", "conv_kernel_dim")]
    if not all(type(x) is int and x > 0 for x in dims):
        return None
    return DeltaSpec(keyHeads=dims[0], valueHeads=dims[1], keyDim=dims[2], valueDim=dims[3], kernel=dims[4],
                     streams=cfg.get("hc_count"), indexBudget=cfg.get("indexer_budget"), tables=_ngram_tables(cfg))


class ArchSpec(BaseModel):
    delta: DeltaSpec | None = None
    name: str
    model_type: str
    architecture: str
    modality: str = "llm"  # llm | encoder_only | vision | vlm
    encoder_head_type: str | None = None
    num_labels: int | None = None
    param_source: str = "config_estimate"  # safetensors | config_estimate | partial | unknown
    hidden_size: int
    num_layers: int
    vocab_size: int | None = None
    context_length: int = 0
    intermediate_size: int
    activation: str
    attention: Attention
    moe: MoE | None = None
    norm_type: str  # rmsnorm | layernorm
    norm_mode: str = "pre"  # pre | post (olmo2) | sandwich (gemma)
    layer_types: list[str] | None = None
    rope_layers: list[bool] | None = None
    positional: str  # rope | learned | alibi | nope | learned_abs | rope_2d | gated_tile_learned
    rope_theta: float | None = None
    hybrid_note: str | None = None  # linear-attention / SSM / conv mixer summary
    parallel_block: bool = False  # falcon-style parallel attention + FFN
    tied_embeddings: bool = False
    mlp_bias: bool | None = None
    total_params: int = 0
    active_params: int = 0
    embed_params: int = 0
    kv_cache_per_token_bytes: int = 0
    vision: VisionSpec | None = None
    projector: ProjectorSpec | None = None
    fusion: FusionSpec | None = None
    encoder_decoder: EncoderDecoderSpec | None = None
    domain_classification: DomainClassification | None = None
    per_layer_schedule: PerLayerSchedule | None = None
    quantization: QuantizationInfo | None = None
    requires_trust_remote_code: bool = False
    metadata_note: str | None = None

    @property
    def is_moe(self) -> bool:
        return self.moe is not None


def _get(cfg: dict, *keys: str, default: Any = None) -> Any:
    for k in keys:
        if cfg.get(k) is not None:
            return cfg[k]
    return default


def _is_dual_encoder_contrastive(cfg: dict, outer_arch: str, outer_mt: str) -> bool:
    if any(tag in outer_arch for tag in ("ConditionalGeneration", "Chat", "Vision2Seq")):
        return False
    if "llm_config" in cfg:
        return False
    if outer_arch.endswith(("CLIPModel", "SiglipModel", "Siglip2Model")):
        return True
    return outer_mt in ("clip", "siglip", "siglip2") and "vision_config" in cfg


def _classify_modality(cfg: dict, outer_arch: str, outer_mt: str) -> str:
    text_sub = cfg.get("text_config") if isinstance(cfg.get("text_config"), dict) else {}
    if cfg.get("is_encoder_decoder") is True or text_sub.get("is_encoder_decoder") is True or outer_mt == "florence2":
        return ModelModality.ENCODER_DECODER.value

    if _is_dual_encoder_contrastive(cfg, outer_arch, outer_mt):
        return ModelModality.VISION.value

    has_vision = isinstance(cfg.get("vision_config"), dict)
    has_text_sub = isinstance(cfg.get("text_config"), dict) or isinstance(cfg.get("llm_config"), dict)
    has_top_lm = cfg.get("vocab_size") is not None and (
        cfg.get("num_hidden_layers") is not None or cfg.get("n_layer") is not None
    )
    if has_vision and (has_text_sub or has_top_lm):
        return ModelModality.VLM.value

    if (
        outer_mt in VISION_MODEL_TYPES
        or outer_arch in VISION_ARCHS
        or outer_arch == "NomicVisionModel"
        or (has_vision and not has_text_sub and cfg.get("vocab_size") is None)
        or (
            (cfg.get("image_size") is not None or cfg.get("img_size") is not None)
            and cfg.get("patch_size") is not None
            and not cfg.get("vocab_size")
            and not has_text_sub
        )
    ):
        return ModelModality.VISION.value

    if outer_arch in ("Chronos2Model", "T5EncoderModel"):
        return ModelModality.ENCODER_ONLY.value

    if (
        cfg.get("is_decoder") is not True
        and cfg.get("is_encoder_decoder") is not True
        and (
            outer_mt in ENCODER_ONLY_MODEL_TYPES
            or (
                outer_arch.startswith(_ENCODER_ONLY_ARCH_PREFIXES)
                and outer_arch.endswith(_ENCODER_ONLY_ARCH_SUFFIXES)
            )
        )
    ):
        return ModelModality.ENCODER_ONLY.value

    return ModelModality.LLM.value


def _resolve_scalar_or_last_int(val: Any) -> int | None:
    if isinstance(val, list):
        nums = [int(v) for v in val if isinstance(v, (int, float)) and not isinstance(v, bool) and v > 0]
        return nums[-1] if nums else None
    if isinstance(val, (int, float)) and not isinstance(val, bool):
        return int(val)
    return None


def _compute_num_patches(
    image_size: int | list[int] | None, patch_size: int | list[int] | None
) -> int | None:
    if image_size is None or not patch_size:
        return None
    if isinstance(patch_size, list):
        ph = int(patch_size[0]) if len(patch_size) >= 1 and patch_size[0] else 0
        pw = int(patch_size[1]) if len(patch_size) >= 2 and patch_size[1] else ph
    elif isinstance(patch_size, (int, float)):
        ph = pw = int(patch_size)
    else:
        return None
    if ph <= 0 or pw <= 0:
        return None
    if isinstance(image_size, list) and len(image_size) >= 2:
        return (int(image_size[0]) // ph) * (int(image_size[1]) // pw)
    if isinstance(image_size, (int, float)):
        return (int(image_size) // ph) * (int(image_size) // pw)
    return None


def _estimate_vision_params(v: VisionSpec) -> int:
    d = v.hidden_size
    p = v.patch_size or 0
    tp = v.temporal_patch_size or 1
    patch_embed = d * v.num_channels * tp * p * p if p else 0
    if v.patch_embed_kind == "conv2d" and p and v.model_type != "pixtral":
        patch_embed += d  # conv2d bias

    special = (1 if v.has_cls_token else 0) * d + v.num_register_tokens * d
    pos_embed = 0
    if v.positional == "learned_abs" and v.num_vision_tokens is not None:
        pos_embed = v.num_vision_tokens * d
    elif v.positional == "gated_tile_learned" and v.num_vision_tokens is not None:
        tiles = v.max_num_tiles or 1
        pos_embed = v.num_vision_tokens * d + tiles * tiles * d * 2

    a = v.attention
    q_dim = a.num_heads * a.head_dim
    kv_dim = a.num_kv_heads * a.head_dim
    attn_per_layer = d * q_dim + 2 * d * kv_dim + q_dim * d
    if a.bias:
        attn_per_layer += q_dim + 2 * kv_dim + d
    if a.qk_norm:
        attn_per_layer += 2 * a.head_dim

    if v.mlp_type == "swiglu":
        mlp_per_layer = 3 * d * v.intermediate_size
    else:
        mlp_per_layer = 2 * d * v.intermediate_size + v.intermediate_size + d

    norm_mult = 2 if v.norm_type == "layernorm" else 1
    norms_per_layer = 2 * norm_mult * d
    ls_per_layer = 2 * d if v.layerscale else 0

    total_layers = v.num_layers + v.num_global_layers
    if v.stages:
        blocks = 0
        for st in v.stages:
            s_d = int(st["hidden"])
            s_i = s_d * 4
            s_attn = 4 * s_d * s_d + (4 * s_d if a.bias else 0)
            s_mlp = 2 * s_d * s_i + ((s_i + s_d) if a.bias else 0)
            blocks += int(st["layers"]) * (2 * norm_mult * s_d + s_attn + s_mlp)
    else:
        blocks = total_layers * (attn_per_layer + mlp_per_layer + norms_per_layer + ls_per_layer)

    pre = norm_mult * d if v.pre_norm else 0
    post = norm_mult * d if v.post_norm else 0

    head = 0
    if v.head_type == "classifier" and v.num_labels:
        head = d * v.num_labels + v.num_labels
    elif v.head_type == "projection" and v.projection_dim:
        head = d * v.projection_dim
    elif v.head_type == "pooler":
        head = d * d + d
    elif v.head_type == "map_head":
        head = d + 4 * d * d + 2 * d * v.intermediate_size + d

    return patch_embed + special + pos_embed + blocks + pre + post + head


def _parse_vision_spec(raw_cfg: dict, outer_mt: str, outer_arch: str, is_vlm: bool, name: str) -> tuple[VisionSpec, str | None]:
    vcfg = raw_cfg.get("vision_config") if isinstance(raw_cfg.get("vision_config"), dict) else raw_cfg
    v_mt = str(vcfg.get("model_type") or outer_mt or "vit").lower()
    is_siglip_diff = v_mt in ("siglip_vision_model", "siglip2_vision_model", "siglip", "siglip2")
    diff_defaults_applied = False
    davit_stages: list[dict[str, int]] | None = None

    if v_mt == "davit":
        dims = [int(x) for x in (vcfg.get("dim_embed") or [128, 256, 512, 1024]) if isinstance(x, (int, float))]
        depths = [int(x) for x in (vcfg.get("depths") or [1, 1, 9, 1]) if isinstance(x, (int, float))]
        dheads = [int(x) for x in (vcfg.get("num_heads") or [4, 8, 16, 32]) if isinstance(x, (int, float))]
        hidden = dims[-1] if dims else 1024
        layers = sum(depths) if depths else 12
        davit_stages = [
            {"hidden": dims[i], "layers": depths[i] if i < len(depths) else 1, "heads": dheads[i] if i < len(dheads) else 8}
            for i in range(len(dims))
        ]
    else:
        raw_hidden = _get(vcfg, "hidden_size", "embed_dim", "d_model", "dim", "width", "decoder_dmodel", "n_embd")
        if raw_hidden is None and isinstance(vcfg.get("hidden_sizes"), list):
            hs = [int(x) for x in vcfg["hidden_sizes"] if isinstance(x, (int, float))]
            raw_hidden = hs[-1] if hs else None
        hidden = int(raw_hidden) if isinstance(raw_hidden, (int, float)) else None

        raw_layers = _get(vcfg, "num_hidden_layers", "depth", "num_layers", "n_layer", "layers", "n_layers")
        if raw_layers is None and isinstance(vcfg.get("depths"), list):
            ds = [int(x) for x in vcfg["depths"] if isinstance(x, (int, float))]
            raw_layers = sum(ds) if ds else None
        layers = int(raw_layers) if isinstance(raw_layers, (int, float)) else None

    is_moon_vit = v_mt.startswith("kimi_")
    if is_siglip_diff or is_moon_vit or v_mt in ("smolvlm_vision", "idefics3_vision", "idefics2"):
        # HF PretrainedConfig.to_diff_dict() omits fields matching SigLIP / MoonViT defaults
        if hidden is None:
            hidden = 1152 if (is_moon_vit or v_mt == "idefics3_vision") else 768
            diff_defaults_applied = True
        if layers is None:
            layers = 27 if (is_moon_vit or v_mt == "idefics3_vision") else 12
            diff_defaults_applied = True
    if hidden is None or layers is None:
        raise SystemExit(
            f"vision config for '{name}' has no recognizable hidden_size/num_hidden_layers "
            f"(model_type={v_mt!r})."
        )
    global_layers = int(_get(vcfg, "num_global_layers", default=0) or 0)
    heads = _resolve_scalar_or_last_int(_get(vcfg, "num_attention_heads", "num_heads", "n_head", "heads", "attention_heads"))
    if heads is None and (is_siglip_diff or is_moon_vit):
        heads = 16 if is_moon_vit else 12
        diff_defaults_applied = True
    if heads is None:
        heads = max(hidden // 64, 1)
    kv_heads = _resolve_scalar_or_last_int(_get(vcfg, "num_key_value_heads", "num_kv_heads")) or heads
    head_dim = _get(vcfg, "head_dim", default=hidden // heads)

    inter = _get(vcfg, "intermediate_size", "ffn_dim", "n_inner")
    if inter is None:
        mlp_ratio = vcfg.get("mlp_ratio")
        if isinstance(mlp_ratio, (int, float)) and mlp_ratio:
            inter = round(hidden * float(mlp_ratio))
    if inter is None and (is_siglip_diff or is_moon_vit):
        inter = 4304 if is_moon_vit else 3072
        diff_defaults_applied = True
    if inter is None:
        inter = 4 * hidden

    raw_patch_size = vcfg.get("patch_size")
    patch_size = raw_patch_size[0] if isinstance(raw_patch_size, list) and raw_patch_size else raw_patch_size
    if patch_size is None and (is_siglip_diff or is_moon_vit):
        patch_size = 14 if is_moon_vit else 16
        diff_defaults_applied = True
    if not isinstance(patch_size, int):
        patch_size = int(patch_size) if isinstance(patch_size, float) else None
    temporal_patch_size = vcfg.get("temporal_patch_size")
    patch_embed_kind = "conv3d" if temporal_patch_size is not None else "conv2d"

    raw_image_size = _get(vcfg, "image_size", "img_size")
    explicit_null_image_size = "image_size" in vcfg and raw_image_size is None
    raw_num_patches = vcfg.get("num_patches")
    has_explicit_num_patches = isinstance(raw_num_patches, int) and not isinstance(raw_num_patches, bool) and raw_num_patches > 0
    image_size = (
        raw_image_size
        if isinstance(raw_image_size, (int, list)) and not isinstance(raw_image_size, bool)
        else None
    )
    if image_size is None and is_siglip_diff and not explicit_null_image_size and not has_explicit_num_patches:
        image_size = 224
        diff_defaults_applied = True

    num_channels = int(_get(vcfg, "num_channels", "in_chans", "in_channels", default=3))
    num_patches = _compute_num_patches(image_size, raw_patch_size if isinstance(raw_patch_size, list) else patch_size)
    if num_patches is None and has_explicit_num_patches:
        num_patches = int(raw_num_patches)

    if vcfg.get("class_token") is not None:
        has_cls = bool(vcfg["class_token"])
    elif vcfg.get("use_cls_token") is not None:
        has_cls = bool(vcfg["use_cls_token"])
    elif (
        v_mt in ("siglip_vision_model", "siglip2_vision_model", "siglip", "siglip2", *QWEN_VL_TYPES, "pixtral")
        or outer_mt in ("siglip", "siglip2", "paligemma", "gemma3", *QWEN_VL_TYPES, "pixtral", "mistral3")
    ):
        has_cls = False
    else:
        has_cls = True

    reg_tokens = int(vcfg.get("num_register_tokens") or 0)
    num_vision_tokens = (
        (1 if has_cls else 0) + reg_tokens + num_patches if num_patches is not None else None
    )

    if v_mt in (*QWEN_VL_TYPES, "pixtral") or outer_mt in (
        *QWEN_VL_TYPES,
        "pixtral",
        "mistral3",
    ):
        positional = "rope_2d"
    elif v_mt == "mllama" or outer_mt == "mllama" or vcfg.get("max_num_tiles") is not None:
        positional = "gated_tile_learned"
    else:
        positional = "learned_abs"

    mlp_type = (
        "swiglu"
        if (
            vcfg.get("use_swiglu_ffn") is True
            or v_mt == "pixtral"
            or (v_mt in ("qwen2_5_vl", "qwen3_vl", "qwen3_vl_moe", *QWEN_HYBRID_TYPES) and vcfg.get("hidden_act") == "silu")
        )
        else "mlp"
    )
    act = str(
        _get(
            vcfg,
            "hidden_act",
            "hidden_activation",
            "activation_function",
            default="silu" if mlp_type == "swiglu" else ("gelu_pytorch_tanh" if is_siglip_diff else "gelu"),
        )
    )

    hybrid = outer_mt in QWEN_HYBRID_TYPES or v_mt in QWEN_HYBRID_TYPES
    if hybrid:
        norm_type = "layernorm"
    elif vcfg.get("norm_type") == "rmsnorm" or (
        v_mt in (*QWEN_VL_TYPES, "pixtral")
        or outer_mt in (*QWEN_VL_TYPES, "pixtral", "mistral3")
        or ("rms_norm_eps" in vcfg and "layer_norm_eps" not in vcfg and "layer_norm_epsilon" not in vcfg)
    ):
        norm_type = "rmsnorm"
    else:
        norm_type = "layernorm"

    pre_norm = v_mt in ("clip_vision_model", "clip", "pixtral") or outer_mt in ("clip", "pixtral", "mistral3")
    post_norm = not hybrid and v_mt not in (
        "pixtral",
        "qwen3_vl",
        "qwen3_vl_moe",
        "qwen3_vl_vision",
        "qwen3_vl_moe_vision",
    )
    layerscale = bool(
        vcfg.get("layerscale_value") is not None
        or vcfg.get("layer_scale_init_value") is not None
        or v_mt in ("dinov2", "dinov2_with_registers", "intern_vit_6b", "internvl_vision")
    )

    window_size = vcfg.get("window_size")
    fullatt_indexes = vcfg.get("fullatt_block_indexes")
    if window_size is not None:
        attn_mode = "windowed_plus_full"
    elif v_mt == "pixtral" or outer_mt in ("pixtral", "mistral3"):
        attn_mode = "block_diagonal"
    else:
        attn_mode = "bidirectional"

    qkv_fused = bool(
        v_mt in (*QWEN_VL_TYPES, "intern_vit_6b", "internvl_vision")
        or outer_mt in (*QWEN_VL_TYPES, "internvl_chat", "internvl")
    )
    qk_norm = bool(vcfg.get("qk_normalization") or vcfg.get("qk_norm"))
    attn_bias = bool(vcfg.get("qkv_bias", vcfg.get("attention_bias", v_mt != "pixtral")))

    id2label = raw_cfg.get("id2label") or vcfg.get("id2label")
    num_labels = raw_cfg.get("num_labels") or vcfg.get("num_labels")
    if num_labels is None and isinstance(id2label, dict):
        num_labels = len(id2label)
    proj_dim = raw_cfg.get("projection_dim") or vcfg.get("projection_dim")

    if is_vlm:
        head_type = "none"
    elif "ForImageClassification" in outer_arch or isinstance(id2label, dict):
        head_type = "classifier"
    elif ("siglip" in v_mt or outer_mt in ("siglip", "siglip2")) and vcfg.get("vision_use_head", True) is not False:
        head_type = "map_head"
    elif (
        "WithProjection" in outer_arch
        or outer_arch.endswith(("CLIPModel", "SiglipModel", "Siglip2Model"))
        or proj_dim is not None
    ):
        head_type = "projection"
    elif v_mt == "vit":
        head_type = "pooler"
    else:
        head_type = "none"

    raw_v_theta = _get(vcfg, "rope_theta", "rotary_emb_base")
    v_theta = (
        float(raw_v_theta[0])
        if isinstance(raw_v_theta, list) and raw_v_theta and isinstance(raw_v_theta[0], (int, float))
        else (float(raw_v_theta) if isinstance(raw_v_theta, (int, float)) else None)
    )
    v_spec = VisionSpec(
        model_type=v_mt,
        hidden_size=hidden,
        num_layers=layers,
        num_global_layers=global_layers,
        intermediate_size=inter,
        mlp_type=mlp_type,
        activation=act,
        patch_embed_kind=patch_embed_kind,
        patch_size=patch_size,
        temporal_patch_size=temporal_patch_size,
        image_size=image_size,
        num_channels=num_channels,
        num_patches=num_patches,
        has_cls_token=has_cls,
        num_register_tokens=reg_tokens,
        num_vision_tokens=num_vision_tokens,
        positional=positional,
        rope_theta=v_theta,
        norm_type=norm_type,
        pre_norm=pre_norm,
        post_norm=post_norm,
        layerscale=layerscale,
        attention=VisionAttention(
            kind=AttentionKind.GQA if kv_heads < heads else AttentionKind.MHA,
            num_heads=heads,
            num_kv_heads=kv_heads,
            head_dim=head_dim,
            is_causal=False,
            attention_mode=attn_mode,
            window_size=window_size,
            fullatt_block_indexes=fullatt_indexes,
            qk_norm=qk_norm,
            qkv_fused=qkv_fused,
            bias=attn_bias,
        ),
        intermediate_layers_indices=vcfg.get("intermediate_layers_indices"),
        vision_output_dim=vcfg.get("vision_output_dim"),
        max_num_tiles=vcfg.get("max_num_tiles"),
        head_type=head_type,
        num_labels=num_labels,
        projection_dim=proj_dim,
        stages=davit_stages,
    )
    v_spec.estimated_params = _estimate_vision_params(v_spec)
    diff_note = "Base SiglipVisionConfig defaults applied for omitted HF diff_dict fields" if diff_defaults_applied else None
    return v_spec, diff_note


def _parse_projector_spec(raw_cfg: dict, vision: VisionSpec, text_hidden: int, outer_mt: str) -> ProjectorSpec:
    vcfg = raw_cfg.get("vision_config") if isinstance(raw_cfg.get("vision_config"), dict) else {}

    if outer_mt == "florence2":
        out_dim = int(raw_cfg.get("projection_dim") or text_hidden)
        in_dim = vision.hidden_size
        return ProjectorSpec(
            kind="linear",
            in_dim=in_dim,
            out_dim=out_dim,
            spatial_merge_size=1,
            tokens_per_image=vision.num_vision_tokens or 577,
            has_norm=True,
            estimated_params=in_dim * out_dim + 2 * out_dim,
        )

    if outer_mt in QWEN_VL_TYPES:
        merge = int(_get(vcfg, "spatial_merge_size", default=_get(raw_cfg, "spatial_merge_size", default=2)))
        in_dim = vision.hidden_size * (merge ** 2)
        out_dim = int(_get(vcfg, "out_hidden_size", default=text_hidden))
        tokens = vision.num_patches // (merge ** 2) if vision.num_patches is not None else None
        est = vision.hidden_size + (in_dim * in_dim + in_dim) + (in_dim * out_dim + out_dim)
        return ProjectorSpec(
            kind="qwen_spatial_merger",
            in_dim=in_dim,
            hidden_dim=in_dim,
            out_dim=out_dim,
            spatial_merge_size=merge,
            tokens_per_image=tokens,
            activation="gelu",
            has_norm=True,
            estimated_params=est,
        )

    if outer_mt == "gemma3":
        tokens = raw_cfg.get("mm_tokens_per_image")
        if tokens is None:
            tokens = 256
        merge = (
            max(1, round((vision.num_patches / tokens) ** 0.5))
            if vision.num_patches is not None and tokens
            else 4
        )
        in_dim = vision.hidden_size
        out_dim = text_hidden
        est = in_dim + in_dim * out_dim
        return ProjectorSpec(
            kind="gemma3_avg_pool_proj",
            in_dim=in_dim,
            out_dim=out_dim,
            spatial_merge_size=merge,
            tokens_per_image=tokens,
            has_norm=True,
            estimated_params=est,
        )

    if outer_mt == "paligemma":
        out_dim = int(raw_cfg.get("projection_dim") or text_hidden)
        in_dim = vision.hidden_size
        return ProjectorSpec(
            kind="linear",
            in_dim=in_dim,
            out_dim=out_dim,
            spatial_merge_size=1,
            tokens_per_image=vision.num_patches,
            has_norm=False,
            estimated_params=in_dim * out_dim + out_dim,
        )

    if outer_mt == "mllama":
        inter_idx = vision.intermediate_layers_indices or []
        in_dim = vision.vision_output_dim or (vision.hidden_size * (1 + len(inter_idx)))
        out_dim = text_hidden
        return ProjectorSpec(
            kind="linear",
            in_dim=in_dim,
            out_dim=out_dim,
            spatial_merge_size=1,
            tokens_per_image=vision.num_vision_tokens,
            has_norm=False,
            estimated_params=in_dim * out_dim + out_dim,
        )

    if outer_mt in ("internvl_chat", "internvl") or "downsample_ratio" in raw_cfg:
        ds = float(raw_cfg.get("downsample_ratio") or 0.5)
        merge = max(1, round(1.0 / ds))
        in_dim = vision.hidden_size * (merge ** 2)
        out_dim = text_hidden
        tokens = vision.num_patches // (merge ** 2) if vision.num_patches is not None else None
        est = (2 * in_dim) + (in_dim * out_dim + out_dim) + (out_dim * out_dim + out_dim)
        return ProjectorSpec(
            kind="pixel_unshuffle_mlp",
            in_dim=in_dim,
            hidden_dim=out_dim,
            out_dim=out_dim,
            spatial_merge_size=merge,
            downsample_ratio=ds,
            tokens_per_image=tokens,
            activation="gelu",
            has_norm=True,
            estimated_params=est,
        )

    if outer_mt == "mistral3" or (outer_mt == "pixtral" and "spatial_merge_size" in raw_cfg):
        merge = int(raw_cfg.get("spatial_merge_size") or 2)
        in_dim = vision.hidden_size * (merge ** 2)
        out_dim = text_hidden
        tokens = vision.num_patches // (merge ** 2) if vision.num_patches is not None else None
        est = vision.hidden_size + (in_dim * vision.hidden_size) + (vision.hidden_size * out_dim + out_dim) + (out_dim * out_dim + out_dim)
        return ProjectorSpec(
            kind="pixtral_patch_merger",
            in_dim=in_dim,
            hidden_dim=out_dim,
            out_dim=out_dim,
            spatial_merge_size=merge,
            tokens_per_image=tokens,
            activation="gelu",
            has_norm=True,
            estimated_params=est,
        )

    # Default LLaVA / LLaVA-NeXT / LLaVA-OneVision / LlavaForConditionalGeneration
    proj_type = raw_cfg.get("mm_projector_type", "")
    kind = "linear" if proj_type == "linear" else "mlp2x_gelu"
    feat_layer = raw_cfg.get("vision_feature_layer", -2)
    select_strategy = raw_cfg.get("vision_feature_select_strategy", "default")
    tokens = None
    if vision.num_patches is not None:
        tokens = vision.num_vision_tokens if select_strategy == "full" else vision.num_patches
    in_dim = vision.hidden_size
    out_dim = text_hidden
    if kind == "linear":
        est = in_dim * out_dim + out_dim
        hidden_dim = None
        act = None
    else:
        hidden_dim = out_dim
        act = "gelu"
        est = (in_dim * hidden_dim + hidden_dim) + (hidden_dim * out_dim + out_dim)
    return ProjectorSpec(
        kind=kind,
        in_dim=in_dim,
        hidden_dim=hidden_dim,
        out_dim=out_dim,
        spatial_merge_size=1,
        vision_feature_layer=feat_layer,
        vision_feature_select_strategy=select_strategy,
        tokens_per_image=tokens,
        activation=act,
        has_norm=False,
        estimated_params=est,
    )


def _parse_fusion_spec(raw_cfg: dict, text_raw: dict, outer_mt: str) -> FusionSpec:
    if outer_mt == "mllama":
        cross_layers = list(text_raw.get("cross_attention_layers") or raw_cfg.get("cross_attention_layers") or [])
        return FusionSpec(
            strategy="cross_attention",
            cross_attention_layers=cross_layers,
            image_token_bidirectional=False,
            image_token_index=_get(raw_cfg, "image_token_index", "image_token_id"),
        )
    rope_scaling = text_raw.get("rope_parameters") or text_raw.get("rope_scaling") or {}
    return FusionSpec(
        strategy="token_concat",
        cross_attention_layers=[],
        image_token_bidirectional=(outer_mt == "gemma3"),
        mrope_section=rope_scaling.get("mrope_section") if isinstance(rope_scaling, dict) else None,
        image_token_index=_get(raw_cfg, "image_token_index", "image_token_id"),
    )


def _smol_rope_layers(cfg: dict, layers: int) -> list[bool] | None:
    flags = cfg.get("no_rope_layers")
    if flags is not None:
        if isinstance(flags, list) and len(flags) == layers and all(x in (0, 1) for x in flags):
            return list(map(bool, flags))
        return None
    interval = cfg.get("no_rope_layer_interval")
    if type(interval) is int and interval > 0:
        return [(i + 1) % interval != 0 for i in range(layers)]
    return None


def _get_layer_types(cfg: dict, model_type: str, layers: int) -> list[str] | None:
    layer_types = cfg.get("layer_types")
    if isinstance(layer_types, list):
        return layer_types
    if model_type == "jamba":
        raw_schedule = cfg.get("layers_block_type")
        period, offset = cfg.get("attn_layer_period"), cfg.get("attn_layer_offset")
        if isinstance(raw_schedule, list):
            return raw_schedule
        if type(period) is int and type(offset) is int and period > 0 and 0 <= offset < period:
            return ["attention" if i % period == offset else "mamba" for i in range(layers)]
    return None


def _growing_kv_attention_layers(model_type: str, layers: int, layer_types: list[str], *, has_delta: bool = False) -> int:
    if model_type in ("mamba", "mamba2", "falcon_mamba"):
        return 0
    # Unknown layers retain the existing estimate; only documented recurrent blocks are excluded.
    recurrent = sum(
        t in ("ssm", "mamba", "mamba2")
        or (t == "linear_attention" and (has_delta or model_type == "jamba"))
        for t in layer_types[:layers]
    )
    return layers - recurrent


def _parse_text_spec(
    cfg: dict,
    outer_cfg: dict,
    name: str,
    outer_arch: str,
    outer_mt: str,
    modality: str,
) -> ArchSpec:
    model_type = str(cfg.get("model_type") or outer_mt or "unknown").lower()
    is_t5_like = model_type in ("t5", "mt5", "umt5", "longt5") or outer_mt in ("t5", "mt5", "umt5", "longt5") or "Chronos" in outer_arch
    bart_seq2seq_types = (
        "florence2", "bart", "mbart", "marian", "pegasus", "pegasus_x", "bigbird_pegasus",
        "led", "prophetnet", "plbart", "mvp", "blenderbot", "blenderbot-small", "m2m_100", "fsmt",
    )
    is_florence_or_bart = model_type in bart_seq2seq_types or outer_mt in bart_seq2seq_types or any(k in outer_arch for k in ("Bart", "Marian", "Pegasus", "Florence2"))

    hidden = _get(cfg, "hidden_size", "n_embd", "n_embed", "d_model", "dim", "hidden_dim")
    layers = _get(cfg, "num_decoder_layers", "decoder_layers", "num_hidden_layers", "n_layer", "num_layers", "n_layers")
    heads = _get(cfg, "decoder_attention_heads", "encoder_attention_heads", "num_attention_heads", "n_head", "num_heads", "n_heads")
    if (hidden is None or layers is None) and model_type in ("llama", "mistral") and (cfg.get("_name_or_path") or outer_mt in ("llava", "llava_next", "idefics2", "video_llava")):
        hidden = hidden or 4096
        layers = layers or 32
        heads = heads or 32
    if hidden is None or layers is None:
        raise SystemExit(
            f"config for '{name}' has no recognizable hidden-size/layer fields "
            f"(model_type={model_type!r}) — not a decoder LM config this engine understands yet."
        )
    if heads is None:
        heads = max(hidden // 128, 1)  # last-resort guess; only affects the heads callout
    kv_heads = _get(cfg, "num_key_value_heads", "num_kv_heads", "n_kv_heads", default=heads)
    if cfg.get("multi_query"):
        kv_heads = 1
    head_dim = _get(cfg, "head_dim", "d_kv", default=hidden // heads)
    vocab = _get(cfg, "vocab_size", "padded_vocab_size")
    if vocab is None:
        vocab = _get(outer_cfg, "vocab_size", "padded_vocab_size")
    chronos_ctx = (cfg.get("chronos_config") or {}).get("context_length") if isinstance(cfg.get("chronos_config"), dict) else None
    ctx = (
        int(chronos_ctx)
        if isinstance(chronos_ctx, int) and not isinstance(chronos_ctx, bool) and chronos_ctx > 0
        else _get(
            cfg,
            "max_position_embeddings",
            "n_positions",
            "n_ctx",
            "max_seq_len",
            "max_sequence_length",
            "seq_length",
            "model_max_length",
            default=0,
        )
    )
    inter_keys = ("intermediate_size", "n_inner", "ffn_hidden_size", "ffn_dim", "decoder_ffn_dim", "encoder_ffn_dim", "d_ff", "block_ff_dim")
    if model_type == "distilbert":
        inter_keys = (*inter_keys, "hidden_dim")
    inter = _get(cfg, *inter_keys, default=4 * hidden)
    if is_t5_like:
        ffn_proj = str(cfg.get("feed_forward_proj") or cfg.get("dense_act_fn") or "relu").lower()
        t5_gated = bool(cfg.get("is_gated_act")) or ffn_proj.startswith("gated-")
        act = ffn_proj.removeprefix("gated-")
        if t5_gated and act in ("gelu", "gelu_new"):
            act = "geglu"
        elif t5_gated and act == "silu":
            act = "swiglu"
        elif not t5_gated and act == "relu":
            act = "relu"
    else:
        act = _get(
            cfg,
            "hidden_act",
            "hidden_activation",
            "activation_function",
            default="silu" if cfg.get("block_use_swiglu") else "gelu",
        )
    if model_type in ("gte", "modernbert") and act in ("gelu", "gelu_new"):
        act = "geglu"
    elif model_type == "nomic_bert" and str(cfg.get("activation_function") or "").lower() == "swiglu":
        act = "swiglu"

    # --- attention variant ---
    mla = None
    mla_keys = ("kv_lora_rank", "qk_nope_head_dim", "qk_rope_head_dim", "v_head_dim")
    if all(cfg.get(k) for k in mla_keys):
        kind = AttentionKind.MLA
        mla = MLAConfig(
            q_lora_rank=cfg.get("q_lora_rank"),
            kv_lora_rank=cfg["kv_lora_rank"],
            qk_nope_head_dim=cfg["qk_nope_head_dim"],
            qk_rope_head_dim=cfg["qk_rope_head_dim"],
            v_head_dim=cfg["v_head_dim"],
        )
    elif kv_heads == 1:
        kind = AttentionKind.MQA
    elif kv_heads < heads:
        kind = AttentionKind.GQA
    else:
        kind = AttentionKind.MHA

    sliding = (
        _get(cfg, "sliding_window", "local_attention") if model_type == "modernbert" else cfg.get("sliding_window")
    ) if cfg.get("use_sliding_window", True) else None
    pattern = None
    if sliding:
        swp = cfg.get("sliding_window_pattern") or cfg.get("sliding_window_period")
        if isinstance(swp, int) and swp > 1:
            pattern = f"{swp - 1} local : 1 global"
        elif isinstance(swp, str) and swp.strip():
            pattern = swp.strip()
        elif model_type == "modernbert" and isinstance(cfg.get("global_attn_every_n_layers"), int) and cfg["global_attn_every_n_layers"] > 1:
            pattern = f"{cfg['global_attn_every_n_layers'] - 1} local : 1 global"
        elif cfg.get("layer_types"):
            lt = cfg["layer_types"]
            pattern = f"{lt.count('sliding_attention')} local / {lt.count('full_attention')} global"
        else:
            pattern = "all layers"

    qk_norm = bool(
        cfg.get("qk_norm")
        or cfg.get("use_qk_norm")
        or model_type in QK_NORM_MODEL_TYPES
        or outer_mt in QK_NORM_MODEL_TYPES
    )
    qk_norm_per_head = model_type not in POST_NORM_MODEL_TYPES

    encoder_bias_default = (modality == ModelModality.ENCODER_ONLY.value and model_type not in ("modernbert", "nomic_bert") and not is_t5_like) or is_florence_or_bart
    # Qwen2 / Qwen2.5 / Qwen2-VL / Qwen2.5-VL have bias on Q/K/V projections only (not O_proj)
    if model_type in ("qwen2", "qwen2_vl", "qwen2_5_vl") or outer_mt in ("qwen2", "qwen2_vl", "qwen2_5_vl"):
        qkv_bias = bool(cfg.get("attention_bias", True))
        o_proj_bias = False
        att_bias = qkv_bias
    elif is_t5_like:
        att_bias = bool(cfg.get("attention_bias", False))
        qkv_bias = att_bias
        o_proj_bias = bool(cfg.get("o_proj_bias", att_bias))
    else:
        att_bias = bool(
            cfg.get("attention_bias", cfg.get("qkv_bias", model_type in ("gpt2", "bloom") or encoder_bias_default))
        )
        qkv_bias = att_bias
        o_proj_bias = bool(cfg.get("o_proj_bias", att_bias))

    attention = Attention(
        kind=kind,
        num_heads=heads,
        num_kv_heads=kv_heads,
        head_dim=head_dim,
        sliding_window=sliding,
        sliding_pattern=pattern,
        qk_norm=qk_norm,
        qk_norm_per_head=qk_norm_per_head,
        attention_bias=att_bias,
        qkv_bias=qkv_bias,
        o_proj_bias=o_proj_bias,
        mla=mla,
    )

    # --- MoE ---
    moe = None
    n_experts = _resolve_scalar_or_last_int(_get(cfg, "num_experts", "n_routed_experts", "num_local_experts", "moe_num_experts"))
    raw_moe_inter = _get(cfg, "moe_intermediate_size", default=inter)
    moe_inter_val = _resolve_scalar_or_last_int(raw_moe_inter) or inter
    raw_epk = _get(
        cfg,
        "num_experts_per_tok",
        "experts_per_token",
        "num_experts_per_token",
        "moe_topk",
        "moe_top_k",
        "experts_top_k",
        "num_selected_experts",
        default=1,
    )
    epk_val = int(raw_epk[0]) if isinstance(raw_epk, list) and raw_epk else (int(raw_epk) if isinstance(raw_epk, (int, float)) else 1)
    if n_experts and n_experts > 1:
        shared = _resolve_scalar_or_last_int(_get(cfg, "n_shared_experts", "num_shared_experts", "num_shared_expert", default=0)) or 0
        shared_inter = _resolve_scalar_or_last_int(_get(cfg, "shared_expert_intermediate_size", "shared_intermediate_size"))
        if not shared and shared_inter:
            shared = 1
        moe = MoE(
            num_experts=n_experts,
            experts_per_tok=epk_val,
            shared_experts=shared,
            moe_intermediate_size=moe_inter_val,
            dense_layers=int(cfg.get("first_k_dense_replace") or cfg.get("n_dense_first_layers") or 0),
            decoder_sparse_step=int(cfg.get("decoder_sparse_step") or 1),
            mlp_only_layers=list(cfg.get("mlp_only_layers") or []),
            shared_expert_intermediate_size=shared_inter,
        )

    theta_keys = ("rope_theta", "rotary_emb_base", "rope_embedding_base")
    if model_type == "modernbert":
        theta_keys = (*theta_keys, "global_rope_theta", "local_rope_theta")
    raw_theta = _get(cfg, *theta_keys)
    if raw_theta is None and isinstance(cfg.get("rope_parameters"), dict):
        raw_theta = cfg["rope_parameters"].get("rope_theta")
    theta = (
        float(raw_theta[0])
        if isinstance(raw_theta, list) and raw_theta and isinstance(raw_theta[0], (int, float))
        else (float(raw_theta) if isinstance(raw_theta, (int, float)) else None)
    )
    if cfg.get("alibi") or model_type == "bloom":
        positional = "alibi"
    elif theta is not None:
        positional = "rope"
    elif is_florence_or_bart:
        positional = "learned"
    elif is_t5_like:
        positional = "relative_bias"
    elif "alibi" in cfg or cfg.get("rotary"):
        positional = "rope"  # falcon-style: rotary unless alibi
        theta = 10000.0
    elif model_type == "gpt2" or (
        modality == ModelModality.ENCODER_ONLY.value and ctx > 0 and not model_type.startswith("deberta")
    ):
        positional = "learned"
    else:
        positional = "nope"

    is_ln = (
        is_florence_or_bart
        or (
            not is_t5_like
            and (
                "layer_norm_epsilon" in cfg
                or "layer_norm_eps" in cfg
                or model_type in ("gpt2", "opt", "bloom")
                or modality == ModelModality.ENCODER_ONLY.value
            )
            and "rms_norm_eps" not in cfg
        )
    )
    norm_type = "layernorm" if is_ln else "rmsnorm"

    norm_mode_mt = model_type if model_type in (POST_NORM_MODEL_TYPES | SANDWICH_NORM_MODEL_TYPES) else outer_mt
    encoder_post_norm = modality == ModelModality.ENCODER_ONLY.value and model_type != "modernbert" and not is_t5_like and not cfg.get("pre_layernorm")
    florence_post_norm = is_florence_or_bart and cfg.get("normalize_before") is not True
    parallel_types = {"falcon", "gpt_neox", "gptj", "codegen", "phi", "cohere"}
    parallel_block = (
        bool(cfg.get("parallel_attn"))
        or (model_type == "gpt_neox" and cfg.get("use_parallel_residual") is not False)
        or (model_type in parallel_types and model_type not in ("gpt_neox", "falcon"))
    )
    norm_mode = (
        "parallel"
        if parallel_block
        else (
            "post"
            if norm_mode_mt in POST_NORM_MODEL_TYPES or encoder_post_norm or florence_post_norm
            else "sandwich" if norm_mode_mt in SANDWICH_NORM_MODEL_TYPES else "pre"
        )
    )

    gated = act in ("silu", "swiglu", "geglu", "reglu") or "gelu_pytorch_tanh" in act
    raw_mlp_bias = cfg.get("mlp_bias")
    mlp_bias = False if is_t5_like else (bool(raw_mlp_bias) if raw_mlp_bias is not None else (not gated))

    encoder_head_type = None
    num_labels = None
    if modality == ModelModality.ENCODER_ONLY.value:
        if outer_arch == "Chronos2Model":
            encoder_head_type = "pooler"
        elif any(tag in outer_arch for tag in ("MaskedLM", "LMHead", "ForPreTraining")):
            encoder_head_type = "masked_lm"
        elif any(
            tag in outer_arch
            for tag in ("ForSequenceClassification", "ForTokenClassification", "ForMultipleChoice", "ForQuestionAnswering")
        ) or (isinstance(cfg.get("id2label"), dict) and outer_arch != "?" and not outer_arch.endswith("Model")):
            encoder_head_type = "classifier"
            num_labels = cfg.get("num_labels") or (len(cfg["id2label"]) if isinstance(cfg.get("id2label"), dict) else 2)
        else:
            encoder_head_type = "pooler"

    enc_dec_spec = None
    if modality == ModelModality.ENCODER_DECODER.value:
        enc_layers = int(_get(cfg, "encoder_layers", "num_hidden_layers", "num_layers", default=layers))
        dec_layers = int(_get(cfg, "num_decoder_layers", "decoder_layers", "num_hidden_layers", "num_layers", default=layers))
        enc_heads = int(_get(cfg, "encoder_attention_heads", "num_heads", "num_attention_heads", default=heads))
        dec_heads = int(_get(cfg, "decoder_attention_heads", "num_heads", "num_attention_heads", default=enc_heads))
        enc_inter = int(_get(cfg, "encoder_ffn_dim", "d_ff", "intermediate_size", default=inter))
        dec_inter = int(_get(cfg, "decoder_ffn_dim", "d_ff", "intermediate_size", default=enc_inter))
        enc_dec_spec = EncoderDecoderSpec(
            encoder_layers=enc_layers,
            decoder_layers=dec_layers,
            encoder_hidden_size=hidden,
            decoder_hidden_size=hidden,
            encoder_heads=enc_heads,
            decoder_heads=dec_heads,
            encoder_kv_heads=int(_get(cfg, "num_key_value_heads", default=enc_heads)),
            decoder_kv_heads=int(_get(cfg, "num_key_value_heads", default=dec_heads)),
            encoder_intermediate_size=enc_inter,
            decoder_intermediate_size=dec_inter,
            relative_attention_num_buckets=cfg.get("relative_attention_num_buckets"),
            chronos=cfg.get("chronos_config") or outer_cfg.get("chronos_config"),
        )

    tied_val = cfg.get("tie_word_embeddings")
    if tied_val is None:
        tied_val = outer_cfg.get("tie_word_embeddings")
    tied_embeddings = (
        False
        if modality == ModelModality.ENCODER_ONLY.value and encoder_head_type != "masked_lm"
        else (True if tied_val is None else bool(tied_val))
    )

    layer_types = _get_layer_types(cfg, model_type, layers)
    if layer_types is None and model_type == "modernbert" and isinstance(cfg.get("global_attn_every_n_layers"), int) and cfg["global_attn_every_n_layers"] > 1:
        n_every = cfg["global_attn_every_n_layers"]
        layer_types = ["full_attention" if i % n_every == 0 else "sliding_attention" for i in range(layers)]

    spec = ArchSpec(
        name=name,
        model_type=outer_mt if modality == ModelModality.VLM.value and outer_mt else model_type,
        architecture=outer_arch,
        modality=modality,
        encoder_head_type=encoder_head_type,
        num_labels=num_labels,
        param_source=ParamSource.CONFIG_ESTIMATE.value,
        hidden_size=hidden,
        num_layers=layers,
        vocab_size=vocab,
        context_length=ctx,
        intermediate_size=inter,
        activation=act,
        attention=attention,
        moe=moe,
        norm_type=norm_type,
        norm_mode=norm_mode,
        positional=positional,
        delta=_delta_spec(cfg, model_type),
        layer_types=layer_types,
        rope_layers=_smol_rope_layers(cfg, layers) if model_type == "smollm3" else None,
        rope_theta=theta,
        hybrid_note=_hybrid_note(cfg, layers),
        parallel_block=parallel_block,
        tied_embeddings=tied_embeddings,
        mlp_bias=mlp_bias,
        encoder_decoder=enc_dec_spec,
    )
    extra_attn = 1 if outer_arch == "Chronos2Model" else 0
    try:
        _estimate_params(spec, extra_attn_sublayers=extra_attn)
    except (TypeError, ZeroDivisionError):  # exotic config beyond the estimator; render anyway
        spec.total_params = spec.active_params = 0
    return spec


def _attach_domain_metadata(spec: ArchSpec, raw_cfg: dict, name: str) -> ArchSpec:
    cls, _entry, sched = classify_domain_architecture(raw_cfg, name)
    spec.domain_classification = cls
    spec.per_layer_schedule = sched
    spec.quantization = cls.quantization
    spec.requires_trust_remote_code = cls.requiresTrustRemoteCode
    return spec


def _build_domain_arch_spec(raw_cfg: dict, name: str, entry: dict, cls: DomainClassification, sched: PerLayerSchedule) -> ArchSpec:
    vc = raw_cfg.get("vision_config") if isinstance(raw_cfg.get("vision_config"), dict) else {}
    tc = raw_cfg.get("text_config") if isinstance(raw_cfg.get("text_config"), dict) else {}
    hidden = _resolve_scalar_or_last_int(_get(raw_cfg, "hidden_size", "d_model", "n_embd", "embed_dim", "dim", "embedding_dim", "model_dim", "cross_attention_dim", "joint_attention_dim", "hidden_sizes", default=vc.get("hidden_size") or tc.get("hidden_size") or 768)) or 768
    stages = entry.get("stages") or []
    max_rep = 1
    for st in stages:
        rk = st.get("repeatCountKey")
        rv = raw_cfg.get(rk) if rk else None
        max_rep = max(max_rep, int(rv) if isinstance(rv, int) and rv > 0 else int(st.get("defaultRepeatCount") or 1))
    layers_raw = _get(raw_cfg, "num_hidden_layers", "num_layers", "n_layer", "encoder_layers", "depth", "n_estimators", default=vc.get("num_hidden_layers") or tc.get("num_hidden_layers") or max_rep)
    if isinstance(raw_cfg.get("depths"), list) and not isinstance(layers_raw, int):
        ds = [int(x) for x in raw_cfg["depths"] if isinstance(x, (int, float))]
        layers = sum(ds) if ds else max_rep
    else:
        layers = _resolve_scalar_or_last_int(layers_raw) or max_rep
    heads = _resolve_scalar_or_last_int(_get(raw_cfg, "num_attention_heads", "encoder_attention_heads", "num_heads", "n_head", default=vc.get("num_attention_heads") or tc.get("num_attention_heads") or max(1, round(hidden / 64)))) or 8
    head_dim = max(1, round(hidden / max(1, heads)))
    inter = _resolve_scalar_or_last_int(_get(raw_cfg, "intermediate_size", "encoder_ffn_dim", "d_ff", "ffn_dim", default=hidden * 4)) or (hidden * 4)
    vocab_raw = _get(raw_cfg, "vocab_size", "num_classes", "num_labels")
    vocab = int(vocab_raw) if isinstance(vocab_raw, int) and vocab_raw > 0 else None
    est = max(1, layers * (4 * hidden * hidden + 2 * hidden * inter) + (vocab or 0) * hidden)
    modality = "vlm" if entry["domainFamily"] == "multimodal" else ("vision" if entry["domainFamily"] == "vision" else "encoder_only")
    model_type = str(raw_cfg.get("model_type") or entry["id"])
    kv_heads = int(_get(raw_cfg, "num_key_value_heads", default=heads) or heads)
    kv_bytes = 0
    # The composable Jamba route still has attention; keep its rendering modality unchanged.
    if model_type.lower() == "jamba":
        layer_types = _get_layer_types(raw_cfg, "jamba", layers) or []
        kv_head_dim = _resolve_scalar_or_last_int(raw_cfg.get("head_dim")) or hidden // heads
        kv_bytes = 4 * kv_heads * kv_head_dim * _growing_kv_attention_layers("jamba", layers, layer_types)
    return ArchSpec(
        name=name,
        model_type=model_type,
        architecture=str((raw_cfg.get("architectures") or [raw_cfg.get("_class_name") or entry["title"]])[0]),
        modality=modality,
        param_source=ParamSource.CONFIG_ESTIMATE.value,
        hidden_size=hidden,
        num_layers=layers,
        vocab_size=vocab,
        context_length=int(_get(raw_cfg, "max_position_embeddings", "max_source_positions", "context_length", default=0) or 0),
        intermediate_size=inter,
        activation=str(_get(raw_cfg, "hidden_act", "activation_function", default="gelu") or "gelu"),
        attention=Attention(
            kind="MHA",
            num_heads=heads,
            num_kv_heads=kv_heads,
            head_dim=head_dim,
            qk_norm=bool(raw_cfg.get("qk_norm")),
            attention_bias=True,
        ),
        norm_type="layernorm",
        norm_mode="pre",
        positional="learned",
        total_params=est,
        active_params=est,
        embed_params=(vocab * hidden) if vocab else 0,
        kv_cache_per_token_bytes=kv_bytes,
        domain_classification=cls,
        per_layer_schedule=sched,
        quantization=cls.quantization,
        requires_trust_remote_code=cls.requiresTrustRemoteCode,
        metadata_note=f"{cls.domainLabel} · {cls.subfamilyLabel}",
    )


def parse_config(
    cfg_in: dict,
    name: str = "model",
    *,
    pipeline_tag: str | None = None,
    library_name: str | None = None,
    model_index: dict | None = None,
) -> ArchSpec:
    cfg = cfg_in
    if cfg.get("model_type") == "moondream1" and isinstance(cfg.get("config"), dict):
        cfg = {**cfg, **cfg["config"]}
    elif isinstance(cfg.get("llm_cfg"), dict) and not isinstance(cfg.get("llm_config"), dict):
        cfg = {**cfg, "llm_config": cfg["llm_cfg"]}
    _is_wrap, _col, effective_cfg, outer_mt, archs = unwrap_composite_config(cfg)
    outer_arch = archs[0] if archs else "?"
    domain_cls, domain_entry, domain_sched = classify_domain_architecture(
        cfg,
        name,
        model_index=model_index,
        pipeline_tag=pipeline_tag,
        library_name=library_name,
    )
    is_native_dual_vision = outer_arch in DUAL_ENCODER_ARCHS and isinstance(cfg.get("vision_config"), dict)
    if (
        not is_native_dual_vision
        and domain_entry is not None
        and not domain_entry.get("usesNativeTransformerRenderer")
        and domain_entry.get("stages")
    ):
        return _build_domain_arch_spec(effective_cfg, name, domain_entry, domain_cls, domain_sched)

    try:
        return _parse_native_spec(cfg, effective_cfg, outer_mt, outer_arch, _is_wrap, name)
    except SystemExit:
        if domain_entry is not None:
            return _build_domain_arch_spec(effective_cfg, name, domain_entry, domain_cls, domain_sched)
        raise


def _parse_native_spec(cfg: dict, effective_cfg: dict, outer_mt: str, outer_arch: str, _is_wrap: bool, name: str) -> ArchSpec:

    if not isinstance(cfg.get("vision_config"), dict) and isinstance(cfg.get("img_processor"), dict):
        ip = cfg["img_processor"]
        if (
            ip.get("image_dim_out") is not None
            or ip.get("hidden_size") is not None
            or ip.get("model_type") is not None
            or "clip" in str(ip.get("model_name") or ip.get("_name_or_path") or "").lower()
        ):
            cfg = {
                **cfg,
                "vision_config": {
                    "model_type": "clip_vision_model",
                    "hidden_size": ip.get("hidden_size") or ip.get("image_dim_out") or 1024,
                    "num_hidden_layers": ip.get("num_hidden_layers") or 24,
                    "num_attention_heads": ip.get("num_attention_heads") or 16,
                    "intermediate_size": ip.get("intermediate_size") or 4096,
                    "patch_size": ip.get("patch_size") or 14,
                    "image_size": ip.get("image_size") or 336,
                    **ip,
                },
            }

    modality = _classify_modality(cfg, outer_arch, outer_mt)

    if modality == ModelModality.VISION.value:
        is_contrastive = _is_dual_encoder_contrastive(cfg, outer_arch, outer_mt)
        vision, vision_diff_note = _parse_vision_spec(cfg, outer_mt, outer_arch, is_vlm=False, name=name)
        patch_embed_est = (
            vision.hidden_size * vision.num_channels * (vision.temporal_patch_size or 1) * ((vision.patch_size or 0) ** 2)
        )
        notes = [
            "Dual-encoder contrastive model; showing Vision Encoder" if is_contrastive else None,
            vision_diff_note,
        ]
        note_parts = [n for n in notes if n]
        spec = ArchSpec(
            name=name,
            model_type=vision.model_type if not outer_mt else outer_mt,
            architecture=outer_arch,
            modality=ModelModality.VISION.value,
            param_source=ParamSource.CONFIG_ESTIMATE.value,
            hidden_size=vision.hidden_size,
            num_layers=vision.num_layers + vision.num_global_layers,
            vocab_size=None,
            context_length=0,
            intermediate_size=vision.intermediate_size,
            activation=vision.activation,
            attention=Attention(
                kind=vision.attention.kind,
                num_heads=vision.attention.num_heads,
                num_kv_heads=vision.attention.num_kv_heads,
                head_dim=vision.attention.head_dim,
                qk_norm=vision.attention.qk_norm,
                attention_bias=vision.attention.bias,
                qkv_bias=vision.attention.bias,
                o_proj_bias=vision.attention.bias,
            ),
            norm_type=vision.norm_type,
            norm_mode="pre",
            positional=vision.positional,
            rope_theta=vision.rope_theta,
            tied_embeddings=False,
            mlp_bias=vision.mlp_type != "swiglu",
            total_params=vision.estimated_params,
            active_params=vision.estimated_params,
            embed_params=patch_embed_est,
            kv_cache_per_token_bytes=0,
            vision=vision,
            metadata_note=" · ".join(note_parts) if note_parts else None,
        )
        return _attach_domain_metadata(spec, cfg, name)

    if modality in (ModelModality.VLM.value, ModelModality.ENCODER_DECODER.value) and isinstance(cfg.get("vision_config"), dict):
        if isinstance(cfg.get("text_config"), dict):
            text_raw = {**cfg["text_config"]}
        elif isinstance(cfg.get("llm_config"), dict):
            text_raw = {**cfg["llm_config"]}
        else:
            text_raw = {**cfg}
        if "architectures" not in text_raw and "architectures" in cfg:
            text_raw["architectures"] = cfg["architectures"]

        text_spec = _parse_text_spec(text_raw, cfg, name, outer_arch, outer_mt, modality)
        vision, vision_diff_note = _parse_vision_spec(cfg, outer_mt, outer_arch, is_vlm=True, name=name)
        projector = _parse_projector_spec(cfg, vision, text_spec.hidden_size, outer_mt)
        fusion = _parse_fusion_spec(cfg, text_raw, outer_mt)

        text_spec.vision = vision
        text_spec.projector = projector
        text_spec.fusion = fusion
        cross_params = 0 if modality == ModelModality.ENCODER_DECODER.value else _estimate_cross_attn_params(text_spec, fusion)
        text_spec.total_params += vision.estimated_params + projector.estimated_params + cross_params
        text_spec.active_params += vision.estimated_params + projector.estimated_params + cross_params
        if vision_diff_note:
            text_spec.metadata_note = f"{text_spec.metadata_note} · {vision_diff_note}" if text_spec.metadata_note else vision_diff_note
        return _attach_domain_metadata(text_spec, cfg, name)

    # Encoder-only or LLM (preserve text_config fallback if a wrapper has only text_config)
    text_raw = cfg
    if isinstance(cfg.get("text_config"), dict):
        text_raw = {**cfg["text_config"], "architectures": cfg.get("architectures")}
    elif _is_wrap:
        text_raw = effective_cfg
    return _attach_domain_metadata(_parse_text_spec(text_raw, cfg, name, outer_arch, outer_mt, modality), cfg, name)


# --- parameter estimation ---


def _estimate_cross_attn_params(s: ArchSpec, fusion: FusionSpec | None) -> int:
    if not fusion or fusion.strategy != "cross_attention" or not fusion.cross_attention_layers:
        return 0
    h = s.hidden_size
    a = s.attention
    q_dim = a.num_heads * a.head_dim
    kv_dim = a.num_kv_heads * a.head_dim
    per_cross_layer = h * q_dim + 2 * h * kv_dim + q_dim * h + 2 * a.head_dim + 2
    return len(fusion.cross_attention_layers) * per_cross_layer


def _attn_params(s: ArchSpec) -> int:
    a = s.attention
    h = s.hidden_size
    if a.mla is not None:
        m = a.mla
        qk_dim = m.qk_nope_head_dim + m.qk_rope_head_dim
        q = (
            h * m.q_lora_rank + m.q_lora_rank + m.q_lora_rank * a.num_heads * qk_dim
            if m.q_lora_rank
            else h * a.num_heads * qk_dim
        )
        kv = (
            h * (m.kv_lora_rank + m.qk_rope_head_dim)
            + m.kv_lora_rank
            + m.kv_lora_rank * a.num_heads * (m.qk_nope_head_dim + m.v_head_dim)
        )
        o = a.num_heads * m.v_head_dim * h
        return q + kv + o
    q_dim, kv_dim = a.num_heads * a.head_dim, a.num_kv_heads * a.head_dim
    p = h * q_dim + 2 * h * kv_dim + q_dim * h
    has_qkv_bias = a.qkv_bias if a.qkv_bias is not None else a.attention_bias
    has_o_bias = a.o_proj_bias if a.o_proj_bias is not None else a.attention_bias
    if has_qkv_bias:
        p += q_dim + 2 * kv_dim
    if has_o_bias:
        p += h
    if a.qk_norm:
        p += (2 * a.head_dim) if a.qk_norm_per_head else (q_dim + kv_dim)
    return p


def _ffn_params(s: ArchSpec, intermediate: int) -> int:
    h = s.hidden_size
    gated = s.activation in ("silu", "swiglu", "geglu", "reglu") or "gelu_pytorch_tanh" in s.activation
    has_bias = s.mlp_bias if s.mlp_bias is not None else (not gated)
    if gated:
        n = 3 * h * intermediate
        if has_bias:
            n += 2 * intermediate + h
    else:
        n = 2 * h * intermediate
        if has_bias:
            n += intermediate + h
    return n


def _is_moe_layer(m: MoE, layer_idx: int) -> bool:
    if layer_idx < m.dense_layers:
        return False
    if layer_idx in m.mlp_only_layers:
        return False
    return not (m.decoder_sparse_step > 1 and (layer_idx + 1) % m.decoder_sparse_step != 0)


def _estimate_params(s: ArchSpec, extra_attn_sublayers: int = 0) -> None:
    h = s.hidden_size
    vocab = s.vocab_size or 0
    embed = vocab * h + (s.context_length * h if s.positional == "learned" else 0)
    if s.modality == ModelModality.ENCODER_ONLY.value:
        if s.encoder_head_type == "masked_lm":
            head = 0 if s.tied_embeddings else vocab * h
        elif s.encoder_head_type == "classifier":
            head = (s.num_labels or 2) * h
        else:
            head = 0
    else:
        head = 0 if s.tied_embeddings else vocab * h
    norms_per_block = 4 if s.norm_mode == "sandwich" else (1 if s.norm_mode == "parallel" else 2)
    norm_mult = 2 if s.norm_type == "layernorm" else 1
    norms_per_layer = norms_per_block * norm_mult * h
    final_norm = norm_mult * h

    if s.modality == ModelModality.ENCODER_DECODER.value and s.encoder_decoder is not None:
        ed = s.encoder_decoder
        dh = s.attention.head_dim
        enc_h, dec_h = ed.encoder_hidden_size, ed.decoder_hidden_size
        enc_attn = enc_h * (ed.encoder_heads * dh) + 2 * enc_h * (ed.encoder_kv_heads * dh) + (ed.encoder_heads * dh) * enc_h
        dec_attn = dec_h * (ed.decoder_heads * dh) + 2 * dec_h * (ed.decoder_kv_heads * dh) + (ed.decoder_heads * dh) * dec_h
        enc_block = enc_attn + norms_per_block * norm_mult * enc_h + _ffn_params(s, ed.encoder_intermediate_size)
        dec_block = 2 * dec_attn + 3 * norm_mult * dec_h + _ffn_params(s, ed.decoder_intermediate_size)
        total = embed + head + ed.encoder_layers * enc_block + ed.decoder_layers * dec_block + norm_mult * enc_h + norm_mult * dec_h
        s.embed_params = embed
        s.total_params = s.active_params = total
        s.kv_cache_per_token_bytes = 2 * ed.decoder_layers * 2 * ed.decoder_kv_heads * dh
        return

    full = _attn_params(s) * (1 + extra_attn_sublayers) + (h * s.attention.num_heads * s.attention.head_dim if s.delta else 0)
    types = s.layer_types or []
    total = active = 0
    extra_norm_params = extra_attn_sublayers * norm_mult * h
    for layer in range(s.num_layers):
        attn = s.delta.params(h) if s.delta and layer < len(types) and types[layer] == "linear_attention" else full
        total += attn + norms_per_layer + extra_norm_params
        active += attn + norms_per_layer + extra_norm_params
        if s.moe and _is_moe_layer(s.moe, layer):
            m = s.moe
            router = h * m.num_experts
            expert = _ffn_params(s, m.moe_intermediate_size)
            if m.shared_expert_intermediate_size:
                shared = _ffn_params(s, m.shared_expert_intermediate_size)
            elif m.shared_experts:
                shared = _ffn_params(s, m.moe_intermediate_size * m.shared_experts)
            else:
                shared = 0
            total += router + m.num_experts * expert + shared
            active += router + m.experts_per_tok * expert + shared
        else:
            dense = _ffn_params(s, s.intermediate_size)
            total += dense
            active += dense

    s.embed_params = embed
    s.total_params = embed + head + total + final_norm
    s.active_params = embed + head + active + final_norm

    # KV cache per token (fp16 = 2 bytes)
    if s.modality in (ModelModality.VISION.value, ModelModality.ENCODER_ONLY.value):
        s.kv_cache_per_token_bytes = 0
        return
    a = s.attention
    if a.mla is not None:
        per_layer = a.mla.kv_lora_rank + a.mla.qk_rope_head_dim
    else:
        per_layer = 2 * a.num_kv_heads * a.head_dim
    attn_layers = _growing_kv_attention_layers(s.model_type.lower(), s.num_layers, types, has_delta=s.delta is not None)
    s.kv_cache_per_token_bytes = 2 * attn_layers * per_layer
