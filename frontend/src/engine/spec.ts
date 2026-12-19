import type { MetadataCoverage, TensorInfo } from '../graph/types'
import type {
  DomainClassification,
  PerLayerSchedule,
  QuantizationInfo,
  SubfamilyCatalogEntry,
  SubfamilyEngineIR,
} from './domains/types'
import {
  buildSubfamilyEngineIR,
  classifyDomainArchitecture,
  unwrapCompositeConfig,
} from '../modular/evidence/domainClassifier'
import { resolveShowcaseSpecSync, type CustomArchitectureSpec } from '../modular/custom/registry'
import type { DeclarativeBranchSpec } from '../modular/grammar/types'
import {
  DUAL_ENCODER_ARCHITECTURES,
  ENCODER_ONLY_ARCH_RE,
  ENCODER_ONLY_MODEL_TYPES,
  MOE_MODEL_TYPES,
  POST_NORM_MODEL_TYPES,
  QK_NORM_MODEL_TYPES,
  SANDWICH_NORM_MODEL_TYPES,
  VISION_ARCHITECTURES,
  VISION_MODEL_TYPES,
  completeTable,
  deltaAt,
  deltaParams,
  resolveFusionByFamily,
  resolveProjectorByFamily,
  resolveTextFamilyOverrides,
  resolveVisionFamilyOverrides,
  tableAt,
} from './families'

export {
  DUAL_ENCODER_ARCHITECTURES,
  ENCODER_ONLY_MODEL_TYPES,
  MOE_MODEL_TYPES,
  POST_NORM_MODEL_TYPES,
  QK_NORM_MODEL_TYPES,
  SANDWICH_NORM_MODEL_TYPES,
  VISION_ARCHITECTURES,
  VISION_MODEL_TYPES,
  completeTable,
  deltaAt,
  deltaParams,
  tableAt,
}

const LOCAL_DTYPE_BYTES: Record<string, number> = {
  BF16: 2,
  F16: 2,
  F32: 4,
  F64: 8,
  I8: 1,
  U8: 1,
  I16: 2,
  U16: 2,
  I32: 4,
  U32: 4,
  I64: 8,
  U64: 8,
  BOOL: 1,
  F8_E4M3: 1,
  F8_E5M2: 1,
}

export type AttentionKind = 'MHA' | 'GQA' | 'MQA' | 'MLA'
export type ModelModality = 'llm' | 'encoder_only' | 'encoder_decoder' | 'vision' | 'vlm' | 'structural'
export type EncoderHeadType = 'pooler' | 'masked_lm' | 'classifier' | 'none'
export type ParamSource = 'safetensors' | 'config_estimate' | 'partial' | 'unknown'

export interface EncoderDecoderSpec {
  encoder_layers: number
  decoder_layers: number
  encoder_hidden_size: number
  decoder_hidden_size: number
  encoder_heads: number
  decoder_heads: number
  encoder_kv_heads: number
  decoder_kv_heads: number
  encoder_intermediate_size: number
  decoder_intermediate_size: number
  relative_attention_num_buckets?: number | null
  chronos?: {
    context_length?: number
    input_patch_size?: number
    prediction_length?: number
    num_quantiles?: number
  } | null
}

export class UnsupportedConfigError extends Error {
  constructor(message: string) {
    super(message)
    this.name = 'UnsupportedConfigError'
  }
}

export type StructuralOpKind =
  | 'container'
  | 'repeat_group'
  | 'conv2d'
  | 'conv3d'
  | 'conv1d'
  | 'linear'
  | 'embedding'
  | 'norm'
  | 'attention'
  | 'mlp'
  | 'moe'
  | 'tensor'

export interface StructuralModuleNode {
  id: string
  name: string
  path: string
  opKind: StructuralOpKind
  params: number
  verifiedParams: number
  shapeSummary?: string | null
  dtype?: string | null
  tensorCount: number
  children: StructuralModuleNode[]
  tensors: Array<{
    name: string
    shape: number[] | null
    dtype: string | null
    numel: number | null
    bytes: number | null
    shard: string
  }>
  repeatCount?: number
  repeatIndices?: number[]
}

export interface StructuralSpec {
  sourceKind: 'hf_safetensors' | 'hf_diffusers' | 'local_safetensors'
  pipelineClass?: string | null
  componentNames: string[]
  totalVerifiedParams: number
  tensorCount: number
  root: StructuralModuleNode
  notes: string[]
}

export type VisionPositionalKind =
  | 'learned_abs'
  | 'rope_2d'
  | 'gated_tile_learned'
  | 'none'

export type VisionPatchEmbedKind = 'conv2d' | 'conv3d' | 'linear'

export type ProjectorKind =
  | 'none'
  | 'linear'
  | 'mlp2x_gelu'
  | 'qwen_spatial_merger'
  | 'pixel_unshuffle_mlp'
  | 'gemma3_avg_pool_proj'
  | 'pixtral_patch_merger'

export interface MLAConfig {
  q_lora_rank: number | null
  kv_lora_rank: number
  qk_nope_head_dim: number
  qk_rope_head_dim: number
  v_head_dim: number
}

export interface Attention {
  kind: AttentionKind
  num_heads: number
  num_kv_heads: number
  head_dim: number
  sliding_window: number | null
  sliding_pattern: string | null
  qk_norm: boolean
  qk_norm_per_head?: boolean
  attention_bias: boolean
  o_proj_bias?: boolean
  qkv_fused?: boolean
  attn_logit_softcapping?: number | null
  mla: MLAConfig | null
}

export interface MoE {
  num_experts: number
  experts_per_tok: number
  shared_experts: number
  moe_intermediate_size: number
  shared_expert_intermediate_size?: number | null
  dense_layers: number
  decoder_sparse_step?: number
  mlp_only_layers?: number[]
}

export interface VisionSpec {
  model_type: string
  hidden_size: number
  num_layers: number
  num_global_layers: number
  intermediate_size: number
  mlp_type: 'mlp' | 'swiglu'
  activation: string
  patch_embed_kind: VisionPatchEmbedKind
  patch_size: number | null
  temporal_patch_size: number | null
  image_size: number | [number, number] | null
  num_channels: number
  num_patches: number | null
  has_cls_token: boolean
  num_register_tokens: number
  num_vision_tokens: number | null
  positional: VisionPositionalKind
  rope_theta: number | null
  norm_type: 'layernorm' | 'rmsnorm'
  pre_norm: boolean
  post_norm: boolean
  layerscale: boolean
  attention: {
    kind: 'MHA' | 'GQA'
    num_heads: number
    num_kv_heads: number
    head_dim: number
    is_causal: false
    attention_mode: 'bidirectional' | 'windowed_plus_full' | 'block_diagonal'
    window_size: number | null
    fullatt_block_indexes: number[] | null
    qk_norm: boolean
    qkv_fused: boolean
    bias: boolean
  }
  intermediate_layers_indices: number[] | null
  vision_output_dim: number | null
  max_num_tiles: number | null
  head_type: 'none' | 'classifier' | 'projection' | 'map_head' | 'pooler'
  num_labels: number | null
  projection_dim: number | null
  stages?: Array<{ hidden: number; layers: number; heads: number }>
  estimated_params: number
}

export interface ProjectorSpec {
  kind: ProjectorKind
  in_dim: number
  hidden_dim: number | null
  out_dim: number
  spatial_merge_size: number
  downsample_ratio: number | null
  vision_feature_layer: number | number[] | null
  vision_feature_select_strategy: 'default' | 'full' | 'patch' | null
  tokens_per_image: number | null
  activation: string | null
  has_norm: boolean
  estimated_params: number
}

export interface FusionSpec {
  strategy: 'token_concat' | 'cross_attention'
  cross_attention_layers: number[]
  image_token_bidirectional: boolean
  mrope_section: number[] | null
  image_token_index: number | null
}

export interface SpecVerificationIssue {
  code: string
  severity: 'warning' | 'mismatch'
  message: string
  tensorName?: string
}

export interface SpecVerificationResult {
  status: 'verified' | 'partial' | 'mismatch' | 'unverified'
  verified_params: number | null
  issues: SpecVerificationIssue[]
}

export interface ArchSpec {
  name: string
  model_type: string
  architecture: string
  modality: ModelModality
  param_source: ParamSource
  hidden_size: number
  num_layers: number
  vocab_size: number | null
  context_length: number
  intermediate_size: number
  activation: string
  is_gated_mlp?: boolean
  encoder_head_type?: EncoderHeadType
  num_labels?: number | null
  attention: Attention
  moe: MoE | null
  norm_type: string
  norm_mode: 'pre' | 'post' | 'sandwich' | 'parallel'
  positional: 'rope' | 'learned' | 'alibi' | 'relative_bias' | 'nope'
  rope_theta: number | null
  hybrid_note: string | null
  parallel_block: boolean
  /** Parallel blocks: 1 shared input norm (Falcon-7B, GPT-J, Phi-2) or 2 norms on the same input (GPT-NeoX, Falcon-40B+). */
  parallel_norms?: 1 | 2
  tied_embeddings: boolean
  mlp_bias?: boolean
  final_logit_softcapping?: number | null
  vae_downsample_factor?: number | null
  delta?: DeltaSpec | null
  rope_layers?: boolean[] | null
  layer_types?: string[] | null
  total_params: number
  active_params: number
  embed_params: number
  verified_params?: number | null
  estimated_params?: number | null
  kv_cache_per_token_bytes: number
  kv_cache_dtype?: string | null
  kv_cache_dtype_assumed?: boolean
  kv_cache_note?: string | null
  is_moe?: boolean
  vision: VisionSpec | null
  projector: ProjectorSpec | null
  fusion: FusionSpec | null
  encoder_decoder?: EncoderDecoderSpec | null
  structural?: StructuralSpec | null
  domainClassification?: DomainClassification | null
  subfamilyGraph?: SubfamilyEngineIR | null
  customArch?: CustomArchitectureSpec | null
  side_branches?: DeclarativeBranchSpec[]
  perLayerSchedule?: PerLayerSchedule | null
  quantization?: QuantizationInfo | null
  requires_trust_remote_code?: boolean
  metadata_note?: string | null
  verification?: SpecVerificationResult | null
}

export interface ParseConfigContext {
  modelIndex?: Record<string, any> | null
  modulesJson?: Array<Record<string, any>> | null
  adapterConfig?: Record<string, any> | null
  tensors?: TensorInfo[]
  pipelineTag?: string | null
  libraryName?: string | null
}

function getVal<T>(cfg: Record<string, any>, ...keys: string[]): T | null {
  for (const k of keys) {
    if (cfg[k] !== undefined && cfg[k] !== null) return cfg[k]
  }
  return null
}

function dtypeFromConfig(cfg: Record<string, any>): { bytes: number; dtype: string | null; assumed: boolean } {
  const raw = String(cfg.torch_dtype ?? cfg.dtype ?? '').toLowerCase()
  if (!raw) return { bytes: 2, dtype: null, assumed: true }
  if (raw.includes('float32') || raw === 'f32' || raw === 'fp32') return { bytes: 4, dtype: 'F32', assumed: false }
  if (raw.includes('bfloat16') || raw === 'bf16') return { bytes: 2, dtype: 'BF16', assumed: false }
  if (raw.includes('float16') || raw === 'f16' || raw === 'fp16') return { bytes: 2, dtype: 'F16', assumed: false }
  if (raw.includes('float8') || raw.includes('fp8') || raw.startsWith('f8_')) {
    return { bytes: 1, dtype: raw.includes('e5m2') ? 'F8_E5M2' : 'F8_E4M3', assumed: false }
  }
  return { bytes: 2, dtype: null, assumed: true }
}

export interface NgramTable {
  layer: number
  order: number
  headsPerOrder: number
  rows: number
  width: number
  shards: number
  kernel: number
}



export interface DeltaSpec {
  keyHeads: number
  valueHeads: number
  keyDim: number
  valueDim: number
  kernel: number
  streams: number | null
  indexBudget: number | null
  tables: NgramTable[]
}

export function usesRope(spec: ArchSpec, layer: number): boolean {
  return !deltaAt(spec, layer) && spec.positional === 'rope' && spec.rope_layers?.[layer] !== false
}

export function isLayerMoe(spec: ArchSpec, layerIndex: number): boolean {
  if (!spec.moe) return false
  if (layerIndex < (spec.moe.dense_layers ?? 0)) return false
  if (spec.moe.mlp_only_layers && spec.moe.mlp_only_layers.includes(layerIndex)) return false
  const step = spec.moe.decoder_sparse_step ?? 1
  if (step > 1 && (layerIndex + 1) % step !== 0) return false
  return true
}

function hybridNote(cfg: Record<string, any>, layers: number): string | null {
  const lt = cfg.layer_types
  if (lt && Array.isArray(lt)) {
    const counts: Record<string, number> = {}
    for (const v of lt) counts[v] = (counts[v] || 0) + 1
    const exotic: Record<string, number> = {}
    for (const [k, n] of Object.entries(counts)) {
      if (k !== 'full_attention' && k !== 'sliding_attention' && k !== 'attention') {
        exotic[k] = n
      }
    }
    if (Object.keys(exotic).length > 0) {
      const exoticSum = Object.values(exotic).reduce((a, b) => a + b, 0)
      const attn = layers - exoticSum
      const parts = Object.entries(exotic).map(([k, n]) => `${n} ${k.replace(/_/g, ' ')}`).join(' + ')
      return `${parts} : ${attn} attention layers`
    }
  }
  const la = cfg.linear_attn_config
  if (la && typeof la === 'object' && Array.isArray(la.kda_layers)) {
    return `${la.kda_layers.length} linear-attention (KDA) : ${(la.full_attn_layers || []).length} full attention layers`
  }
  if (Array.isArray(cfg.full_attn_idxs)) {
    const full = cfg.full_attn_idxs.length
    return `${layers - full} conv-mixer : ${full} full attention layers`
  }
  if (Array.isArray(cfg.attn_type_list)) {
    const al = cfg.attn_type_list
    const linear = al.filter((x: any) => x === 0).length
    const softmax = al.filter((x: any) => x === 1).length
    return `${linear} lightning (linear) : ${softmax} softmax attention layers`
  }
  if (Object.keys(cfg).some(k => k.startsWith('linear_'))) {
    return 'hybrid: linear-attention mixer on most layers'
  }
  if (Object.keys(cfg).some(k => k.startsWith('mamba_') || k.startsWith('ssm_'))) {
    return 'hybrid: Mamba/SSM mixer layers'
  }
  return null
}

function isGatedActivation(act: string, gatedOverride?: boolean): boolean {
  if (gatedOverride !== undefined) return gatedOverride
  const a = act.toLowerCase()
  return (
    a === 'silu' ||
    a === 'swiglu' ||
    a === 'geglu' ||
    a === 'reglu' ||
    a.includes('gelu_pytorch_tanh')
  )
}

function attnParams(s: ArchSpec): number {
  const a = s.attention
  const h = s.hidden_size
  if (a.mla) {
    const m = a.mla
    const qkDim = m.qk_nope_head_dim + m.qk_rope_head_dim
    const q = m.q_lora_rank
      ? h * m.q_lora_rank + m.q_lora_rank + m.q_lora_rank * a.num_heads * qkDim
      : h * a.num_heads * qkDim
    const kv =
      h * (m.kv_lora_rank + m.qk_rope_head_dim) +
      m.kv_lora_rank +
      m.kv_lora_rank * a.num_heads * (m.qk_nope_head_dim + m.v_head_dim)
    const o = a.num_heads * m.v_head_dim * h
    return q + kv + o
  }
  const qDim = a.num_heads * a.head_dim
  const kvDim = a.num_kv_heads * a.head_dim
  let p = h * qDim + 2 * h * kvDim + qDim * h
  if (a.attention_bias) {
    p += qDim + 2 * kvDim + (a.o_proj_bias ? h : 0)
  }
  if (a.qk_norm) {
    p += a.qk_norm_per_head === false ? qDim + kvDim : 2 * a.head_dim
  }
  return p
}

function ffnParams(s: ArchSpec, intermediate: number): number {
  const h = s.hidden_size
  const gated = s.is_gated_mlp ?? isGatedActivation(s.activation)
  if (gated) {
    return 3 * h * intermediate + (s.mlp_bias ? 2 * intermediate + h : 0)
  }
  return 2 * h * intermediate + (s.mlp_bias ? intermediate + h : 0)
}

function growingKvAttentionLayers(s: ArchSpec): number {
  const modelType = s.model_type.toLowerCase()
  if (modelType === 'mamba' || modelType === 'mamba2' || modelType === 'falcon_mamba') return 0

  // Only documented recurrent blocks are excluded; undeclared layers keep the existing estimate.
  const recurrent = s.layer_types?.slice(0, s.num_layers).filter(t =>
    t === 'ssm' || t === 'mamba' || t === 'mamba2' ||
    (t === 'linear_attention' && (s.delta != null || modelType === 'jamba'))
  ).length ?? 0
  return s.num_layers - recurrent
}

export function computeKvCachePerTokenBytes(s: ArchSpec, dtypeBytes = 2): number {
  if (s.modality === 'vision' || s.modality === 'encoder_only') return 0
  const a = s.attention
  const perLayer = a.mla
    ? a.mla.kv_lora_rank + a.mla.qk_rope_head_dim
    : 2 * a.num_kv_heads * a.head_dim
  if (s.modality === 'encoder_decoder' && s.encoder_decoder) {
    return s.encoder_decoder.decoder_layers * 2 * s.encoder_decoder.decoder_kv_heads * a.head_dim * dtypeBytes
  }
  return growingKvAttentionLayers(s) * perLayer * dtypeBytes
}

function buildKvCacheNote(
  s: ArchSpec,
  dtypeBytes: number,
  dtypeName: string | null,
  assumed: boolean
): string | null {
  if (s.modality === 'vision' || s.modality === 'encoder_only') return null
  const parts: string[] = [
    assumed ? 'FP16/BF16 (2B/elem) assumed' : `${dtypeName ?? 'Checkpoint'} (${dtypeBytes}B/elem)`,
  ]
  if (s.modality === 'encoder_decoder') {
    parts.push('Decoder self-attention KV (excludes static encoder cross-attention memory)')
  }
  if (s.attention.mla) {
    parts.push(`MLA latent (${s.attention.mla.kv_lora_rank} + ${s.attention.mla.qk_rope_head_dim} dims/layer)`)
  }
  if (s.delta) parts.push('Attention KV only, excludes recurrent and indexer state')
  else if (s.modality !== 'encoder_decoder' && growingKvAttentionLayers(s) < s.num_layers) {
    parts.push('Growing self-attention KV only; excludes fixed recurrent state')
  }
  if (s.attention.sliding_window) {
    parts.push(
      s.attention.sliding_pattern
        ? `Sliding window ${s.attention.sliding_window} tokens (${s.attention.sliding_pattern})`
        : `Sliding window capped at ${s.attention.sliding_window} tokens`
    )
  }
  return parts.join(' · ')
}

function estimateCrossAttnParams(s: ArchSpec, fusion: FusionSpec | null): number {
  if (!fusion || fusion.strategy !== 'cross_attention' || fusion.cross_attention_layers.length === 0) {
    return 0
  }
  const h = s.hidden_size
  const a = s.attention
  const qDim = a.num_heads * a.head_dim
  const kvDim = a.num_kv_heads * a.head_dim
  // Per cross-attention layer: q_proj, k_proj, v_proj, o_proj, q_norm, k_norm, 2 gates
  const perCrossLayer = h * qDim + 2 * h * kvDim + qDim * h + 2 * a.head_dim + 2
  return fusion.cross_attention_layers.length * perCrossLayer
}

function estimateTextParams(
  s: ArchSpec,
  dtypeBytes: number,
  dtypeName: string | null,
  dtypeAssumed: boolean,
  extraAttnSublayers = 0
): void {
  const h = s.hidden_size
  const vocab = s.vocab_size || 0
  const embed = vocab * h + (s.positional === 'learned' ? s.context_length * h : 0)
  const head =
    s.modality === 'encoder_only'
      ? s.encoder_head_type === 'masked_lm'
        ? s.tied_embeddings
          ? 0
          : vocab * h
        : s.encoder_head_type === 'classifier'
          ? (s.num_labels ?? 2) * h
          : 0
      : s.tied_embeddings
        ? 0
        : vocab * h
  const normWeightMultiplier = s.norm_type === 'layernorm' ? 2 : 1
  const singleNormParams = normWeightMultiplier * h
  const normsPerBlock = s.norm_mode === 'sandwich' ? 4 : s.norm_mode === 'parallel' ? 1 : 2
  const normsPerLayer = normsPerBlock * singleNormParams
  const finalNorm = singleNormParams

  if (s.modality === 'encoder_decoder' && s.encoder_decoder) {
    const ed = s.encoder_decoder
    const encH = ed.encoder_hidden_size
    const decH = ed.decoder_hidden_size
    const encAttn =
      encH * (ed.encoder_heads * s.attention.head_dim) +
      2 * encH * (ed.encoder_kv_heads * s.attention.head_dim) +
      (ed.encoder_heads * s.attention.head_dim) * encH
    const decAttn =
      decH * (ed.decoder_heads * s.attention.head_dim) +
      2 * decH * (ed.decoder_kv_heads * s.attention.head_dim) +
      (ed.decoder_heads * s.attention.head_dim) * decH
    const encBlock = encAttn + normsPerBlock * normWeightMultiplier * encH + ffnParams(s, ed.encoder_intermediate_size)
    // Decoder has self-attn + cross-attn + 3 norms + FFN
    const decBlock = 2 * decAttn + 3 * normWeightMultiplier * decH + ffnParams(s, ed.decoder_intermediate_size)
    const encFinalNorm = normWeightMultiplier * encH
    const decFinalNorm = normWeightMultiplier * decH
    const total =
      embed +
      head +
      ed.encoder_layers * encBlock +
      ed.decoder_layers * decBlock +
      encFinalNorm +
      decFinalNorm
    s.embed_params = embed
    s.total_params = total
    s.active_params = total
    s.estimated_params = total
    s.kv_cache_dtype = dtypeName
    s.kv_cache_dtype_assumed = dtypeAssumed
    s.kv_cache_per_token_bytes = computeKvCachePerTokenBytes(s, dtypeBytes)
    s.kv_cache_note = buildKvCacheNote(s, dtypeBytes, dtypeName, dtypeAssumed)
    return
  }

  const full = attnParams(s) * (1 + extraAttnSublayers) + (s.delta ? h * s.attention.num_heads * s.attention.head_dim : 0)
  let total = 0
  let active = 0
  for (let layer = 0; layer < s.num_layers; layer++) {
    const delta = deltaAt(s, layer)
    const attn = delta ? deltaParams(delta, h) : full
    const extraNorms = extraAttnSublayers > 0 ? extraAttnSublayers * singleNormParams : 0
    total += attn + normsPerLayer + extraNorms
    active += attn + normsPerLayer + extraNorms
    if (isLayerMoe(s, layer)) {
      const m = s.moe!
      const router = h * m.num_experts
      const expert = ffnParams(s, m.moe_intermediate_size)
      const sharedInter = m.shared_expert_intermediate_size
        ? m.shared_expert_intermediate_size
        : m.shared_experts
          ? m.moe_intermediate_size * m.shared_experts
          : 0
      const shared = sharedInter > 0 ? ffnParams(s, sharedInter) : 0
      total += router + m.num_experts * expert + shared
      active += router + m.experts_per_tok * expert + shared
    } else {
      const dense = ffnParams(s, s.intermediate_size)
      total += dense
      active += dense
    }
  }

  s.embed_params = embed
  s.total_params = embed + head + total + finalNorm
  s.active_params = embed + head + active + finalNorm
  s.estimated_params = s.total_params
  s.kv_cache_dtype = dtypeName
  s.kv_cache_dtype_assumed = dtypeAssumed
  s.kv_cache_per_token_bytes = computeKvCachePerTokenBytes(s, dtypeBytes)
  s.kv_cache_note = buildKvCacheNote(s, dtypeBytes, dtypeName, dtypeAssumed)
}

function estimateVisionParams(v: VisionSpec): number {
  const D = v.hidden_size
  const I = v.intermediate_size
  const L = v.num_layers + v.num_global_layers
  const P = v.patch_size ?? 0
  const C = v.num_channels
  const normMult = v.norm_type === 'layernorm' ? 2 : 1

  let patchEmbed = 0
  if (P > 0) {
    if (v.patch_embed_kind === 'conv3d') {
      const Tp = v.temporal_patch_size ?? 2
      patchEmbed = D * C * Tp * P * P
    } else {
      patchEmbed = D * C * P * P + (v.model_type === 'vit' || v.model_type.startsWith('siglip') || v.model_type.startsWith('dinov2') ? D : 0)
    }
  }

  const clsParams = v.has_cls_token ? D : 0
  const regParams = v.num_register_tokens * D
  const posParams = v.positional === 'learned_abs' && v.num_vision_tokens != null ? v.num_vision_tokens * D : 0

  const preNormParams = v.pre_norm ? normMult * D : 0
  const postNormParams = v.post_norm ? normMult * D : 0

  const qDim = v.attention.num_heads * v.attention.head_dim
  const kvDim = v.attention.num_kv_heads * v.attention.head_dim
  const attnW = D * qDim + 2 * D * kvDim + qDim * D
  const attnB = v.attention.bias ? qDim + 2 * kvDim + D : 0
  const qkNorm = v.attention.qk_norm ? 2 * D : 0
  const mlpW = v.mlp_type === 'swiglu' ? 3 * D * I : 2 * D * I
  const mlpB = v.mlp_type === 'mlp' && v.attention.bias ? I + D : 0
  const ls = v.layerscale ? 2 * D : 0
  const normsPerLayer = 2 * normMult * D

  const blocksParams = v.stages?.length
    ? v.stages.reduce((acc, st) => {
        const sD = st.hidden
        const sI = sD * 4
        const sAttn = 4 * sD * sD + (v.attention.bias ? 4 * sD : 0)
        const sMlp = 2 * sD * sI + (v.attention.bias ? sI + sD : 0)
        return acc + st.layers * (2 * normMult * sD + sAttn + sMlp)
      }, 0)
    : L * (normsPerLayer + attnW + attnB + qkNorm + mlpW + mlpB + ls)

  let headParams = 0
  if (v.head_type === 'classifier' && v.num_labels) {
    headParams = D * v.num_labels + v.num_labels
  } else if (v.head_type === 'projection' && v.projection_dim) {
    headParams = D * v.projection_dim
  } else if (v.head_type === 'pooler') {
    headParams = D * D + D
  } else if (v.head_type === 'map_head') {
    headParams = D + 4 * D * D + 4 * D + 2 * D + 2 * D * I + I + D
  }

  return patchEmbed + clsParams + regParams + posParams + preNormParams + postNormParams + blocksParams + headParams
}

function estimateProjectorParams(p: ProjectorSpec, visionHidden: number): number {
  switch (p.kind) {
    case 'none':
      return 0
    case 'linear':
      return p.in_dim * p.out_dim + (p.has_norm ? visionHidden : 0)
    case 'mlp2x_gelu': {
      const h = p.hidden_dim ?? p.out_dim
      return p.in_dim * h + h + h * p.out_dim + p.out_dim
    }
    case 'qwen_spatial_merger': {
      const h = p.hidden_dim ?? p.in_dim
      return visionHidden + p.in_dim * h + h + h * p.out_dim + p.out_dim
    }
    case 'pixel_unshuffle_mlp': {
      const h = p.hidden_dim ?? p.out_dim
      return 2 * p.in_dim + p.in_dim * h + h + h * p.out_dim + p.out_dim
    }
    case 'gemma3_avg_pool_proj':
      return visionHidden + p.in_dim * p.out_dim
    case 'pixtral_patch_merger':
      return visionHidden + p.in_dim * p.out_dim
  }
}

function parseVisionConfig(
  vcfg: Record<string, any>,
  outerCfg: Record<string, any>,
  isStandalone: boolean
): { vision: VisionSpec; diffNote: string | null } {
  const vmt = String(vcfg.model_type ?? outerCfg.model_type ?? 'vision').toLowerCase()
  const outerArch = String((outerCfg.architectures && outerCfg.architectures[0]) || '')
  const famOv = resolveVisionFamilyOverrides({ vmt, outerArch, vcfg, outerCfg, isStandalone })

  const depthsSum = Array.isArray(vcfg.depths)
    ? vcfg.depths.reduce((acc: number, d: any) => acc + (typeof d === 'number' && d > 0 ? d : 0), 0)
    : null
  const hidden =
    getVal<number>(vcfg, 'hidden_size', 'embed_dim', 'd_model', 'dim', 'width', 'decoder_dmodel', 'n_embd') ??
    famOv.hidden ??
    null
  const layers =
    getVal<number>(vcfg, 'num_hidden_layers', 'depth', 'num_layers', 'n_layer', 'layers', 'n_layers') ??
    (depthsSum && depthsSum > 0 ? depthsSum : null) ??
    famOv.layers ??
    null
  if (hidden === null || layers === null) {
    throw new UnsupportedConfigError(`vision config has no recognizable hidden_size/num_layers (model_type='${vmt}')`)
  }

  const numGlobalLayers = getVal<number>(vcfg, 'num_global_layers') ?? 0
  let heads = getVal<number | number[]>(vcfg, 'num_attention_heads', 'num_heads', 'n_head', 'heads', 'attention_heads')
  if (Array.isArray(heads)) {
    const nums = heads.filter((n): n is number => typeof n === 'number' && n > 0)
    heads = nums.length > 0 ? nums[nums.length - 1] : null
  }
  heads = heads ?? famOv.heads ?? Math.max(Math.floor(hidden / 64), 1)
  const rawKvHeads = getVal<number | number[]>(vcfg, 'num_key_value_heads', 'num_kv_heads')
  const kvHeads = Array.isArray(rawKvHeads)
    ? (rawKvHeads.filter((n): n is number => typeof n === 'number' && n > 0).slice(-1)[0] ?? heads)
    : (rawKvHeads ?? heads)
  const headDim = getVal<number>(vcfg, 'head_dim') ?? Math.floor(hidden / heads)

  let inter = getVal<number>(vcfg, 'intermediate_size', 'ffn_dim', 'n_inner')
  if (inter === null && typeof vcfg.mlp_ratio === 'number') {
    inter = Math.round(hidden * vcfg.mlp_ratio)
  }
  inter = inter ?? famOv.intermediateSize ?? 4 * hidden

  const rawPatchSize = getVal<number | number[]>(vcfg, 'patch_size')
  const patchSize =
    (Array.isArray(rawPatchSize)
      ? (typeof rawPatchSize[0] === 'number' ? rawPatchSize[0] : null)
      : rawPatchSize) ?? famOv.patchSize ?? null
  const temporalPatchSize = getVal<number>(vcfg, 'temporal_patch_size') ?? famOv.temporalPatchSize ?? null
  const patchEmbedKind: VisionPatchEmbedKind =
    temporalPatchSize !== null ? 'conv3d' : 'conv2d'

  const rawImageSize = getVal<number | [number, number]>(vcfg, 'image_size', 'img_size')
  const imageSize: number | [number, number] | null =
    typeof rawImageSize === 'number' || (Array.isArray(rawImageSize) && rawImageSize.length === 2)
      ? rawImageSize
      : famOv.imageSize ?? null

  const numChannels = getVal<number>(vcfg, 'num_channels', 'in_chans', 'in_channels') ?? 3

  let numPatches: number | null = null
  if (imageSize !== null && patchSize !== null && patchSize > 0) {
    if (typeof imageSize === 'number') {
      numPatches = Math.floor(imageSize / patchSize) * Math.floor(imageSize / patchSize)
    } else {
      numPatches = Math.floor(imageSize[0] / patchSize) * Math.floor(imageSize[1] / patchSize)
    }
  } else if (typeof vcfg.num_patches === 'number' && vcfg.num_patches > 0) {
    numPatches = vcfg.num_patches
  }

  const explicitCls = getVal<boolean>(vcfg, 'class_token', 'use_cls_token')
  const hasCls = explicitCls !== null ? explicitCls : (famOv.hasClsToken ?? true)
  const numReg = getVal<number>(vcfg, 'num_register_tokens') ?? famOv.numRegisterTokens ?? 0
  const numVisionTokens = numPatches !== null ? (hasCls ? 1 : 0) + numReg + numPatches : null

  const ropeTheta = getVal<number>(vcfg, 'rope_theta')
  const positional: VisionPositionalKind =
    famOv.positional ?? (ropeTheta !== null ? 'rope_2d' : 'learned_abs')

  const activation =
    getVal<string>(vcfg, 'hidden_act', 'hidden_activation') ?? famOv.activation ?? 'gelu'
  const mlpType: 'mlp' | 'swiglu' =
    vcfg.use_swiglu_ffn === true ? 'swiglu' : (famOv.mlpType ?? 'mlp')

  const normType: 'layernorm' | 'rmsnorm' =
    famOv.normType ??
    (vcfg.norm_type === 'rmsnorm' || 'rms_norm_eps' in vcfg ? 'rmsnorm' : 'layernorm')

  const layerscale =
    vcfg.layerscale_value != null || vcfg.layer_scale_init_value != null || Boolean(famOv.layerscale)
  const qkvFused = Boolean(famOv.qkvFused)

  const windowSize = getVal<number>(vcfg, 'window_size')
  const fullattBlocks = Array.isArray(vcfg.fullatt_block_indexes) ? vcfg.fullatt_block_indexes : null
  const attentionMode: 'bidirectional' | 'windowed_plus_full' | 'block_diagonal' =
    windowSize !== null && fullattBlocks !== null
      ? 'windowed_plus_full'
      : (famOv.attentionMode ?? 'bidirectional')

  const preNorm = Boolean(famOv.preNorm)
  const postNorm = Boolean(famOv.postNorm)

  const numLabels =
    outerCfg.id2label && typeof outerCfg.id2label === 'object'
      ? Object.keys(outerCfg.id2label).length
      : getVal<number>(outerCfg, 'num_labels')
  const projDim = getVal<number>(vcfg, 'projection_dim') ?? getVal<number>(outerCfg, 'projection_dim')

  let headType: VisionSpec['head_type'] = famOv.headType ?? 'none'
  if (isStandalone && (outerArch.includes('ForImageClassification') || (outerCfg.id2label && Object.keys(outerCfg.id2label).length > 0))) {
    headType = 'classifier'
  }

  const visionSpec: VisionSpec = {
    model_type: vmt,
    hidden_size: hidden,
    num_layers: layers,
    num_global_layers: numGlobalLayers,
    intermediate_size: inter,
    mlp_type: mlpType,
    activation,
    patch_embed_kind: patchEmbedKind,
    patch_size: patchSize,
    temporal_patch_size: temporalPatchSize,
    image_size: imageSize,
    num_channels: numChannels,
    num_patches: numPatches,
    has_cls_token: hasCls,
    num_register_tokens: numReg,
    num_vision_tokens: numVisionTokens,
    positional,
    rope_theta: ropeTheta,
    norm_type: normType,
    pre_norm: preNorm,
    post_norm: postNorm,
    layerscale,
    attention: {
      kind: kvHeads < heads ? 'GQA' : 'MHA',
      num_heads: heads,
      num_kv_heads: kvHeads,
      head_dim: headDim,
      is_causal: false,
      attention_mode: attentionMode,
      window_size: windowSize,
      fullatt_block_indexes: fullattBlocks,
      qk_norm: Boolean(vcfg.qk_normalization ?? vcfg.qk_norm),
      qkv_fused: qkvFused,
      bias: Boolean(vcfg.attention_bias ?? vcfg.qkv_bias ?? famOv.attentionBiasDefault),
    },
    intermediate_layers_indices: Array.isArray(vcfg.intermediate_layers_indices) ? vcfg.intermediate_layers_indices : null,
    vision_output_dim: getVal<number>(vcfg, 'vision_output_dim'),
    max_num_tiles: getVal<number>(vcfg, 'max_num_tiles'),
    head_type: headType,
    num_labels: numLabels,
    projection_dim: projDim,
    ...(famOv.stages ? { stages: famOv.stages } : {}),
    estimated_params: 0,
  }

  visionSpec.estimated_params = estimateVisionParams(visionSpec)
  return { vision: visionSpec, diffNote: famOv.diffNote ?? null }
}

function parseProjectorConfig(
  rawCfg: Record<string, any>,
  vcfg: Record<string, any>,
  vision: VisionSpec,
  textSpec: ArchSpec
): ProjectorSpec {
  const mt = String(rawCfg.model_type || '').toLowerCase()
  const vmt = vision.model_type.toLowerCase()
  const familyProj = resolveProjectorByFamily({
    mt,
    vmt,
    rawCfg,
    vcfg,
    vision,
    textSpec,
    estimateParams: estimateProjectorParams,
  })
  if (familyProj) return familyProj

  const outDim = textSpec.hidden_size
  const kind: ProjectorKind = rawCfg.mm_projector_type === 'linear' ? 'linear' : 'mlp2x_gelu'
  const selectStrategy: ProjectorSpec['vision_feature_select_strategy'] =
    rawCfg.vision_feature_select_strategy ?? 'default'
  const tokensPerImage =
    vision.num_patches != null
      ? selectStrategy === 'full'
        ? vision.num_vision_tokens
        : vision.num_patches
      : null
  const spec: ProjectorSpec = {
    kind,
    in_dim: vision.hidden_size,
    hidden_dim: kind === 'mlp2x_gelu' ? outDim : null,
    out_dim: outDim,
    spatial_merge_size: 1,
    downsample_ratio: null,
    vision_feature_layer: rawCfg.vision_feature_layer ?? -2,
    vision_feature_select_strategy: selectStrategy,
    tokens_per_image: tokensPerImage,
    activation: kind === 'mlp2x_gelu' ? (rawCfg.projector_hidden_act ?? 'gelu') : null,
    has_norm: false,
    estimated_params: 0,
  }
  spec.estimated_params = estimateProjectorParams(spec, vision.hidden_size)
  return spec
}

function parseFusionConfig(rawCfg: Record<string, any>, textRaw: Record<string, any>): FusionSpec {
  const familyFusion = resolveFusionByFamily(rawCfg, textRaw)
  if (familyFusion) return familyFusion
  const rope = textRaw.rope_parameters ?? textRaw.rope_scaling
  return {
    strategy: 'token_concat',
    cross_attention_layers: [],
    image_token_bidirectional: false,
    mrope_section: Array.isArray(rope?.mrope_section) ? rope.mrope_section : null,
    image_token_index: getVal<number>(rawCfg, 'image_token_index', 'image_token_id'),
  }
}

function parseTextSpec(
  rawCfg: Record<string, any>,
  name: string,
  outerModelType?: string,
  modality: ModelModality = 'llm'
): ArchSpec {
  const cfg = rawCfg
  const outerArch = (cfg.architectures && cfg.architectures[0]) || '?'
  const modelType = String(cfg.model_type || outerModelType || 'unknown')
  const mtLower = modelType.toLowerCase()
  const outerMtLower = (outerModelType || mtLower).toLowerCase()

  const preLayers = getVal<number>(cfg, 'num_hidden_layers', 'n_layer', 'num_layers', 'n_layers')
  const fam = resolveTextFamilyOverrides({ mt: mtLower, outerMt: outerMtLower, outerArch, modality, cfg, layers: preLayers })

  const hidden = getVal<number>(cfg, 'hidden_size', 'n_embd', 'n_embed', 'd_model', 'dim', 'hidden_dim') ?? fam.hidden ?? null
  const layers = preLayers ?? fam.layers ?? null
  if (hidden === null || layers === null) {
    throw new UnsupportedConfigError(`config for '${name}' has no recognizable hidden-size/layer fields (model_type='${modelType}')`)
  }
  const heads = getVal<number>(cfg, 'num_attention_heads', 'n_head', 'num_heads', 'n_heads') ?? fam.heads ?? Math.max(Math.floor(hidden / 128), 1)

  let kvHeads = getVal<number>(cfg, 'num_key_value_heads', 'num_kv_heads', 'n_kv_heads') ?? heads
  if (cfg.multi_query) kvHeads = 1
  const headDim = getVal<number>(cfg, 'head_dim', ...(fam.headDimKeys ?? [])) ?? Math.floor(hidden / heads)
  const vocab = getVal<number>(cfg, 'vocab_size', 'padded_vocab_size')
  const chronosCtx =
    typeof cfg.chronos_config?.context_length === 'number' && cfg.chronos_config.context_length > 0
      ? cfg.chronos_config.context_length
      : null
  const ctx =
    chronosCtx ??
    getVal<number>(
      cfg,
      'max_position_embeddings',
      'n_positions',
      'n_ctx',
      'max_seq_len',
      'max_sequence_length',
      'seq_length',
      'model_max_length'
    ) ??
    0
  const inter =
    getVal<number>(
      cfg,
      'intermediate_size',
      'n_inner',
      'ffn_hidden_size',
      'ffn_dim',
      'block_ff_dim',
      ...(fam.intermediateKeys ?? [])
    ) ??
    fam.intermediateSize ??
    4 * hidden
  const act =
    fam.activation ??
    getVal<string>(cfg, 'hidden_act', 'hidden_activation', 'activation_function') ??
    (cfg.block_use_swiglu ? 'silu' : 'gelu')

  let mla: MLAConfig | null = null
  const mlaKeys = ['kv_lora_rank', 'qk_nope_head_dim', 'qk_rope_head_dim', 'v_head_dim']
  let kind: AttentionKind = 'MHA'
  if (mlaKeys.every(k => cfg[k] !== undefined && cfg[k] !== null)) {
    kind = 'MLA'
    mla = {
      q_lora_rank: cfg.q_lora_rank ?? null,
      kv_lora_rank: cfg.kv_lora_rank,
      qk_nope_head_dim: cfg.qk_nope_head_dim,
      qk_rope_head_dim: cfg.qk_rope_head_dim,
      v_head_dim: cfg.v_head_dim,
    }
  } else if (kvHeads === 1) {
    kind = 'MQA'
  } else if (kvHeads < heads) {
    kind = 'GQA'
  }

  const sliding =
    (cfg.use_sliding_window ?? true)
      ? getVal<number>(cfg, 'sliding_window', ...(fam.slidingWindowKeys ?? []))
      : null
  let pattern: string | null = null
  if (sliding) {
    const swp = cfg.sliding_window_pattern ?? cfg.sliding_window_period
    if (typeof swp === 'number' && Number.isFinite(swp) && swp > 1) {
      pattern = `${swp - 1} local : 1 global`
    } else if (typeof swp === 'string' && swp.trim()) {
      pattern = swp.trim()
    } else if (fam.slidingPattern) {
      pattern = fam.slidingPattern
    } else if (Array.isArray(cfg.layer_types)) {
      const lt = cfg.layer_types
      const local = lt.filter((x: any) => x === 'sliding_attention').length
      const global = lt.filter((x: any) => x === 'full_attention').length
      pattern = `${local} local / ${global} global`
    } else {
      pattern = 'all layers'
    }
  }

  const qkNorm =
    Boolean(cfg.qk_norm ?? cfg.use_qk_norm) ||
    Boolean(fam.qkNorm) ||
    QK_NORM_MODEL_TYPES.has(mtLower) ||
    QK_NORM_MODEL_TYPES.has(outerMtLower)

  const attentionBias = Boolean(
    cfg.attention_bias ?? cfg.qkv_bias ?? fam.attentionBiasDefault
  )
  const oProjBias = Boolean(
    cfg.o_proj_bias ?? fam.oProjBiasDefault ?? attentionBias
  )
  const qkvFused = Boolean(cfg.qkv_fused || fam.qkvFusedDefault)
  const attnSoftcap =
    typeof cfg.attn_logit_softcapping === 'number' && Number.isFinite(cfg.attn_logit_softcapping) && cfg.attn_logit_softcapping > 0
      ? cfg.attn_logit_softcapping
      : null
  const finalSoftcap =
    typeof cfg.final_logit_softcapping === 'number' && Number.isFinite(cfg.final_logit_softcapping) && cfg.final_logit_softcapping > 0
      ? cfg.final_logit_softcapping
      : null

  const attention: Attention = {
    kind,
    num_heads: heads,
    num_kv_heads: kvHeads,
    head_dim: headDim,
    sliding_window: sliding,
    sliding_pattern: pattern,
    qk_norm: qkNorm,
    qk_norm_per_head: fam.qkNormPerHead ?? !POST_NORM_MODEL_TYPES.has(mtLower),
    attention_bias: attentionBias,
    o_proj_bias: oProjBias,
    qkv_fused: qkvFused,
    attn_logit_softcapping: attnSoftcap,
    mla,
  }

  let moe: MoE | null = null
  const resolvePositiveInt = (raw: any): number | null => {
    if (Array.isArray(raw)) {
      const nums = raw.filter((v): v is number => typeof v === 'number' && Number.isFinite(v) && v > 0)
      return nums.length > 0 ? Math.round(nums[0]) : null
    }
    return typeof raw === 'number' && Number.isFinite(raw) ? Math.round(raw) : null
  }
  const nExperts = resolvePositiveInt(getVal<number | number[]>(cfg, 'num_experts', 'n_routed_experts', 'num_local_experts', 'moe_num_experts'))
  if (nExperts && nExperts > 1) {
    const sharedInterSize = resolvePositiveInt(getVal<number | number[]>(cfg, 'shared_expert_intermediate_size', 'shared_intermediate_size'))
    let shared = resolvePositiveInt(getVal<number | number[]>(cfg, 'n_shared_experts', 'num_shared_experts', 'num_shared_expert')) ?? 0
    if (!shared && sharedInterSize) {
      shared = 1
    }
    const epk =
      resolvePositiveInt(
        getVal<number | number[]>(
          cfg,
          'num_experts_per_tok',
          'experts_per_token',
          'num_experts_per_token',
          'moe_topk',
          'moe_top_k',
          'experts_top_k',
          'num_selected_experts'
        )
      ) ?? 1
    const moeInterVal = resolvePositiveInt(getVal<number | number[]>(cfg, 'moe_intermediate_size')) ?? inter
    moe = {
      num_experts: nExperts,
      experts_per_tok: epk,
      shared_experts: shared,
      moe_intermediate_size: moeInterVal,
      shared_expert_intermediate_size: sharedInterSize,
      dense_layers: cfg.first_k_dense_replace ?? cfg.n_dense_first_layers ?? 0,
      decoder_sparse_step: getVal<number>(cfg, 'decoder_sparse_step') ?? 1,
      mlp_only_layers: Array.isArray(cfg.mlp_only_layers) ? cfg.mlp_only_layers : [],
    }
  }

  const rawTheta = getVal<number>(
    cfg,
    'rope_theta',
    'rotary_emb_base',
    'rope_embedding_base',
    ...(fam.ropeThetaKeys ?? [])
  )
  const theta = rawTheta ?? cfg.rope_parameters?.rope_theta ?? fam.defaultRopeTheta ?? null
  let positional: ArchSpec['positional'] = fam.positional ?? 'nope'
  if (!fam.positional) {
    if (cfg.alibi) {
      positional = 'alibi'
    } else if (theta !== null) {
      positional = 'rope'
    } else if ('alibi' in cfg || cfg.rotary) {
      positional = 'rope'
    } else if (modality === 'encoder_only' && ctx > 0) {
      positional = 'learned'
    }
  }

  const normType =
    fam.normTypeOverride ??
    ('layer_norm_epsilon' in cfg ||
    'layer_norm_eps' in cfg ||
    String(cfg.norm_type || '').toLowerCase() === 'layernorm' ||
    fam.normTypeDefault === 'layernorm'
      ? 'layernorm'
      : 'rmsnorm')
  const parallelBlock = Boolean(fam.parallelBlock)
  const normMode: ArchSpec['norm_mode'] =
    fam.normMode ??
    (parallelBlock
      ? 'parallel'
      : POST_NORM_MODEL_TYPES.has(mtLower)
        ? 'post'
        : SANDWICH_NORM_MODEL_TYPES.has(mtLower) || SANDWICH_NORM_MODEL_TYPES.has(outerMtLower)
          ? 'sandwich'
          : 'pre')

  const gatedMlp = isGatedActivation(act, fam.isGatedMlp)
  const defaultMlpBias = !gatedMlp && Boolean(fam.mlpBiasDefault || (fam.attentionBiasDefault && modality === 'encoder_only'))
  const mlpBias = Boolean(cfg.mlp_bias ?? defaultMlpBias)
  const encoderHeadType: EncoderHeadType | undefined =
    fam.encoderHeadType ??
    (modality === 'encoder_only'
      ? /MaskedLM|LMHead|ForPreTraining/i.test(outerArch)
        ? 'masked_lm'
        : /For(?:Sequence|Token|MultipleChoice|Question)Classification|ForQuestionAnswering/i.test(outerArch) ||
            (Boolean(cfg.id2label) && outerArch !== '?' && !outerArch.endsWith('Model'))
          ? 'classifier'
          : 'pooler'
      : undefined)
  const numLabels =
    encoderHeadType === 'classifier'
      ? getVal<number>(cfg, 'num_labels') ?? (cfg.id2label && typeof cfg.id2label === 'object' ? Object.keys(cfg.id2label).length : 2)
      : null
  const tiedEmbeddings =
    modality === 'encoder_only' && encoderHeadType !== 'masked_lm'
      ? false
      : cfg.tie_word_embeddings !== undefined && cfg.tie_word_embeddings !== null
        ? Boolean(cfg.tie_word_embeddings)
        : true

  const { bytes: dtypeBytes, dtype: dtypeName, assumed: dtypeAssumed } = dtypeFromConfig(cfg)

  const swStride =
    typeof cfg.sliding_window_pattern === 'number' && cfg.sliding_window_pattern > 1
      ? cfg.sliding_window_pattern
      : typeof cfg.sliding_window_period === 'number' && cfg.sliding_window_period > 1
        ? cfg.sliding_window_period
        : null
  const layerTypes: string[] | null = Array.isArray(cfg.layer_types)
    ? cfg.layer_types
    : fam.layerTypes
      ? fam.layerTypes
      : swStride !== null
        ? Array.from({ length: layers }, (_, i) =>
            (i + 1) % swStride === 0 ? 'full_attention' : 'sliding_attention'
          )
        : null

  const spec: ArchSpec = {
    name,
    model_type: modelType,
    architecture: outerArch,
    modality,
    param_source: 'config_estimate',
    hidden_size: hidden,
    num_layers: layers,
    vocab_size: vocab,
    context_length: ctx,
    intermediate_size: inter,
    activation: act,
    is_gated_mlp: gatedMlp,
    ...(encoderHeadType ? { encoder_head_type: encoderHeadType } : {}),
    ...(numLabels != null ? { num_labels: numLabels } : {}),
    attention,
    moe,
    norm_type: normType,
    norm_mode: normMode,
    positional,
    rope_theta: theta,
    hybrid_note: hybridNote(cfg, layers),
    parallel_block: parallelBlock,
    parallel_norms: parallelBlock ? (fam.parallelNorms ?? 1) : undefined,
    tied_embeddings: tiedEmbeddings,
    mlp_bias: mlpBias,
    final_logit_softcapping: finalSoftcap,
    delta: fam.delta ?? null,
    layer_types: layerTypes,
    rope_layers: fam.ropeLayers ?? null,
    total_params: 0,
    active_params: 0,
    embed_params: 0,
    verified_params: null,
    estimated_params: null,
    kv_cache_per_token_bytes: 0,
    kv_cache_dtype: dtypeName,
    kv_cache_dtype_assumed: dtypeAssumed,
    kv_cache_note: null,
    is_moe: Boolean(moe),
    vision: null,
    projector: null,
    fusion: null,
    ...(fam.encoderDecoder ? { encoder_decoder: fam.encoderDecoder } : {}),
    metadata_note: fam.diffNote ?? null,
    verification: null,
  }

  try {
    estimateTextParams(spec, dtypeBytes, dtypeName, dtypeAssumed, fam.extraAttnSublayers ?? 0)
  } catch {
    spec.total_params = 0
    spec.active_params = 0
  }

  return spec
}

function buildDomainArchSpec(
  rawCfg: Record<string, any>,
  name: string,
  entry: SubfamilyCatalogEntry,
  ir: SubfamilyEngineIR,
  classification: DomainClassification
): ArchSpec {
  const vc = rawCfg.vision_config && typeof rawCfg.vision_config === 'object' ? rawCfg.vision_config : null
  const tc = rawCfg.text_config && typeof rawCfg.text_config === 'object' ? rawCfg.text_config : null
  const hidden =
    Number(
      getVal<number>(
        rawCfg,
        'hidden_size',
        'd_model',
        'n_embd',
        'embed_dim',
        'dim',
        'embedding_dim',
        'model_dim',
        'cross_attention_dim',
        'joint_attention_dim'
      ) ??
        vc?.hidden_size ??
        tc?.hidden_size ??
        768
    ) || 768
  const layers =
    Number(
      getVal<number>(
        rawCfg,
        'num_hidden_layers',
        'num_layers',
        'n_layer',
        'encoder_layers',
        'depth',
        'n_estimators'
      ) ??
        vc?.num_hidden_layers ??
        tc?.num_hidden_layers ??
        ir.nodes.reduce((m, n) => Math.max(m, n.repeatCount), 1)
    ) || 1
  const heads =
    Number(
      getVal<number>(
        rawCfg,
        'num_attention_heads',
        'encoder_attention_heads',
        'num_heads',
        'n_head'
      ) ??
        vc?.num_attention_heads ??
        tc?.num_attention_heads ??
        Math.max(1, Math.round(hidden / 64))
    ) || 8
  const headDim = Math.max(1, Math.round(hidden / Math.max(1, heads)))
  const inter =
    Number(
      getVal<number>(rawCfg, 'intermediate_size', 'encoder_ffn_dim', 'd_ff', 'ffn_dim') ??
        hidden * 4
    ) || hidden * 4
  const vocabRaw = getVal<number>(rawCfg, 'vocab_size', 'num_classes', 'num_labels')
  const vocabSize = typeof vocabRaw === 'number' && vocabRaw > 0 ? vocabRaw : null
  const totalEst = Math.max(
    1,
    layers * (4 * hidden * hidden + 2 * hidden * inter) + (vocabSize ?? 0) * hidden
  )

  const outerArch = String((rawCfg.architectures && rawCfg.architectures[0]) || rawCfg._class_name || entry.title)
  const mtLower = String(rawCfg.model_type || entry.id).toLowerCase()
  const modality: ModelModality =
    entry.domainFamily === 'multimodal' ? 'vlm' : entry.domainFamily === 'vision' ? 'vision' : 'encoder_only'
  const fam = resolveTextFamilyOverrides({
    mt: mtLower,
    outerMt: mtLower,
    outerArch,
    modality,
    cfg: rawCfg,
    layers,
  })
  const kvHeads = Number(getVal<number>(rawCfg, 'num_key_value_heads') ?? heads) || heads
  const attnKind: AttentionKind =
    rawCfg.kv_lora_rank != null ? 'MLA' : kvHeads === 1 ? 'MQA' : kvHeads < heads ? 'GQA' : 'MHA'
  const layerTypes: string[] | null = Array.isArray(rawCfg.layer_types)
    ? rawCfg.layer_types
    : fam.layerTypes ?? null

  return {
    name,
    model_type: String(rawCfg.model_type || entry.id),
    architecture: outerArch,
    modality,
    param_source: 'config_estimate',
    hidden_size: hidden,
    num_layers: layers,
    vocab_size: vocabSize,
    context_length: Number(getVal<number>(rawCfg, 'max_position_embeddings', 'max_source_positions', 'context_length') ?? 0) || 0,
    intermediate_size: inter,
    activation: fam.activation ?? String(getVal<string>(rawCfg, 'hidden_act', 'activation_function') ?? 'gelu'),
    attention: {
      kind: attnKind,
      num_heads: heads,
      num_kv_heads: kvHeads,
      head_dim: headDim,
      sliding_window: getVal<number>(rawCfg, 'sliding_window', ...(fam.slidingWindowKeys ?? [])),
      sliding_pattern: fam.slidingPattern ?? null,
      qk_norm: fam.qkNorm ?? Boolean(rawCfg.qk_norm),
      attention_bias: Boolean(rawCfg.attention_bias ?? fam.attentionBiasDefault ?? true),
      mla: null,
    },
    moe: null,
    norm_type: fam.normTypeDefault ?? 'layernorm',
    norm_mode: fam.normMode ?? 'pre',
    positional: fam.positional ?? 'learned',
    rope_theta: getVal<number>(rawCfg, 'rope_theta'),
    hybrid_note: null,
    parallel_block: Boolean(fam.parallelBlock),
    tied_embeddings: Boolean(rawCfg.tie_word_embeddings),
    layer_types: layerTypes,
    rope_layers: fam.ropeLayers ?? null,
    total_params: totalEst,
    active_params: totalEst,
    embed_params: vocabSize ? vocabSize * hidden : 0,
    verified_params: null,
    estimated_params: totalEst,
    kv_cache_per_token_bytes: 0,
    kv_cache_dtype: null,
    kv_cache_dtype_assumed: false,
    kv_cache_note: null,
    is_moe: MOE_MODEL_TYPES.has(mtLower),
    vision: null,
    projector: null,
    fusion: null,
    domainClassification: classification,
    subfamilyGraph: ir,
    metadata_note: fam.diffNote ?? `${classification.domainLabel} · ${classification.subfamilyLabel}`,
    verification: null,
  }
}

function finalizeDomainSpec(
  spec: ArchSpec,
  rawCfg: Record<string, any>,
  name: string,
  ctx?: ParseConfigContext
): ArchSpec {
  const { classification, matchedEntry, perLayerSchedule } = classifyDomainArchitecture({
    rawConfig: rawCfg,
    modelIndex: ctx?.modelIndex,
    modulesJson: ctx?.modulesJson,
    adapterConfig: ctx?.adapterConfig,
    modelId: name,
    tensors: ctx?.tensors,
    pipelineTag: ctx?.pipelineTag,
    libraryName: ctx?.libraryName,
  })
  const customSpec = resolveShowcaseSpecSync(name)
  spec.domainClassification = classification
  spec.customArch = customSpec
  spec.perLayerSchedule = perLayerSchedule
  spec.quantization = classification.quantization ?? null
  spec.requires_trust_remote_code = classification.requiresTrustRemoteCode ?? false
  if (matchedEntry && !matchedEntry.usesNativeTransformerRenderer && matchedEntry.stages?.length) {
    spec.subfamilyGraph = buildSubfamilyEngineIR({
      entry: matchedEntry,
      cfg: rawCfg,
      tensors: ctx?.tensors,
      customSpec: spec.customArch,
    })
  }
  return spec
}

export function parseConfig(rawCfgInput: Record<string, any>, name = 'model', ctx?: ParseConfigContext): ArchSpec {
  const rawCfg =
    rawCfgInput?.model_type === 'moondream1' && rawCfgInput?.config && typeof rawCfgInput.config === 'object'
      ? { ...rawCfgInput, ...rawCfgInput.config }
      : rawCfgInput?.llm_cfg && typeof rawCfgInput.llm_cfg === 'object'
        ? { ...rawCfgInput, llm_config: rawCfgInput.llm_cfg }
        : rawCfgInput
  const unwrapped = unwrapCompositeConfig(rawCfg)
  const outerArch = String(unwrapped.outerArchitectures[0] || '?')
  const outerMt = unwrapped.outerModelType || 'unknown'

  const domainProbe = classifyDomainArchitecture({
    rawConfig: rawCfg,
    modelIndex: ctx?.modelIndex,
    modulesJson: ctx?.modulesJson,
    adapterConfig: ctx?.adapterConfig,
    modelId: name,
    tensors: ctx?.tensors,
    pipelineTag: ctx?.pipelineTag,
    libraryName: ctx?.libraryName,
  })
  const customSpec = resolveShowcaseSpecSync(name)
  const isNativeDualVision =
    DUAL_ENCODER_ARCHITECTURES.has(outerArch) && Boolean(rawCfg.vision_config)
  if (
    !isNativeDualVision &&
    domainProbe.matchedEntry &&
    !domainProbe.matchedEntry.usesNativeTransformerRenderer &&
    domainProbe.matchedEntry.stages?.length
  ) {
    const ir = buildSubfamilyEngineIR({
      entry: domainProbe.matchedEntry,
      cfg: unwrapped.effectiveConfig,
      tensors: ctx?.tensors,
      customSpec,
    })
    if (ir) {
      const domainSpec = buildDomainArchSpec(
        unwrapped.effectiveConfig,
        name,
        domainProbe.matchedEntry,
        ir,
        domainProbe.classification
      )
      domainSpec.customArch = customSpec
      domainSpec.perLayerSchedule = domainProbe.perLayerSchedule
      domainSpec.quantization = domainProbe.classification.quantization ?? null
      domainSpec.requires_trust_remote_code = domainProbe.classification.requiresTrustRemoteCode ?? false
      return domainSpec
    }
  }

  try {
    return parseNativeSpec(rawCfg, unwrapped, outerArch, outerMt, name, ctx)
  } catch (err) {
    if (err instanceof UnsupportedConfigError && domainProbe.matchedEntry) {
      const ir = buildSubfamilyEngineIR({
        entry: domainProbe.matchedEntry,
        cfg: unwrapped.effectiveConfig,
        tensors: ctx?.tensors,
        allowFallback: true,
        customSpec,
      })
      if (ir) {
        const domainSpec = buildDomainArchSpec(
          unwrapped.effectiveConfig,
          name,
          domainProbe.matchedEntry,
          ir,
          domainProbe.classification
        )
        domainSpec.customArch = customSpec
        domainSpec.perLayerSchedule = domainProbe.perLayerSchedule
        domainSpec.quantization = domainProbe.classification.quantization ?? null
        domainSpec.requires_trust_remote_code = domainProbe.classification.requiresTrustRemoteCode ?? false
        return domainSpec
      }
    }
    throw err
  }
}

function parseNativeSpec(
  rawCfg: Record<string, any>,
  unwrapped: ReturnType<typeof unwrapCompositeConfig>,
  outerArch: string,
  outerMt: string,
  name: string,
  ctx?: ParseConfigContext
): ArchSpec {

  const imgProc = rawCfg.img_processor && typeof rawCfg.img_processor === 'object' ? rawCfg.img_processor : null
  const syntheticPhiVision =
    !rawCfg.vision_config &&
    imgProc &&
    (imgProc.image_dim_out != null ||
      imgProc.hidden_size != null ||
      imgProc.model_type != null ||
      /clip/i.test(String(imgProc.model_name || imgProc._name_or_path || '')))
      ? {
          model_type: 'clip_vision_model',
          hidden_size: imgProc.hidden_size ?? imgProc.image_dim_out ?? 1024,
          num_hidden_layers: imgProc.num_hidden_layers ?? 24,
          num_attention_heads: imgProc.num_attention_heads ?? 16,
          intermediate_size: imgProc.intermediate_size ?? 4096,
          patch_size: imgProc.patch_size ?? 14,
          image_size: imgProc.image_size ?? 336,
          ...imgProc,
        }
      : null
  const visionCfgObj =
    rawCfg.vision_config && typeof rawCfg.vision_config === 'object'
      ? rawCfg.vision_config
      : syntheticPhiVision
  const hasVisionCfg = Boolean(visionCfgObj)
  const effectiveRawCfg =
    hasVisionCfg && !rawCfg.vision_config ? { ...rawCfg, vision_config: visionCfgObj } : rawCfg
  const hasTextSubCfg = Boolean(
    (rawCfg.text_config && typeof rawCfg.text_config === 'object') ||
    (rawCfg.llm_config && typeof rawCfg.llm_config === 'object')
  )
  const hasTopLevelText =
    rawCfg.vocab_size != null &&
    (rawCfg.num_hidden_layers != null || rawCfg.num_layers != null)

  // 1. Dual-Encoder Contrastive (CLIPModel / SiglipModel / Siglip2Model)
  const isDualEncoder =
    DUAL_ENCODER_ARCHITECTURES.has(outerArch) ||
    ((outerMt === 'clip' || outerMt === 'siglip' || outerMt === 'siglip2') &&
      !outerArch.includes('ForConditionalGeneration') &&
      !outerArch.includes('Chat'))

  // 2. Pure Vision
  const isPureVision =
    isDualEncoder ||
    VISION_MODEL_TYPES.has(outerMt) ||
    VISION_ARCHITECTURES.has(outerArch) ||
    outerArch === 'NomicVisionModel' ||
    (('image_size' in rawCfg || 'img_size' in rawCfg) &&
      'patch_size' in rawCfg &&
      (!rawCfg.vocab_size || rawCfg.vocab_size === 0) &&
      !hasTextSubCfg) ||
    (hasVisionCfg && !hasTextSubCfg && rawCfg.vocab_size == null)

  if (isPureVision) {
    const vcfg = hasVisionCfg ? rawCfg.vision_config : rawCfg
    const { vision, diffNote } = parseVisionConfig(vcfg, rawCfg, true)
    const patchSize = vision.patch_size ?? 0
    const embedParams =
      (patchSize > 0
        ? vision.hidden_size * vision.num_channels * (vision.temporal_patch_size ?? 1) * patchSize * patchSize
        : 0) +
      (vision.has_cls_token ? vision.hidden_size : 0) +
      vision.num_register_tokens * vision.hidden_size +
      (vision.positional === 'learned_abs' && vision.num_vision_tokens != null
        ? vision.num_vision_tokens * vision.hidden_size
        : 0)

    const notes = [
      isDualEncoder ? 'Dual-encoder contrastive model; showing Vision Encoder' : null,
      diffNote,
    ].filter(Boolean)

    const spec: ArchSpec = {
      name,
      model_type: vision.model_type || outerMt,
      architecture: outerArch,
      modality: 'vision',
      param_source: 'config_estimate',
      hidden_size: vision.hidden_size,
      num_layers: vision.num_layers,
      vocab_size: null,
      context_length: 0,
      intermediate_size: vision.intermediate_size,
      activation: vision.activation,
      is_gated_mlp: vision.mlp_type === 'swiglu',
      attention: {
        kind: vision.attention.kind,
        num_heads: vision.attention.num_heads,
        num_kv_heads: vision.attention.num_kv_heads,
        head_dim: vision.attention.head_dim,
        sliding_window: vision.attention.window_size,
        sliding_pattern: null,
        qk_norm: vision.attention.qk_norm,
        qk_norm_per_head: true,
        attention_bias: vision.attention.bias,
        o_proj_bias: vision.attention.bias,
        qkv_fused: vision.attention.qkv_fused,
        mla: null,
      },
      moe: null,
      norm_type: vision.norm_type,
      norm_mode: 'pre',
      positional: vision.positional === 'rope_2d' ? 'rope' : vision.positional === 'none' ? 'nope' : 'learned',
      rope_theta: vision.rope_theta,
      hybrid_note: null,
      parallel_block: false,
      tied_embeddings: false,
      mlp_bias: vision.mlp_type === 'mlp' && vision.attention.bias,
      layer_types: null,
      total_params: vision.estimated_params,
      active_params: vision.estimated_params,
      embed_params: embedParams,
      verified_params: null,
      estimated_params: vision.estimated_params,
      kv_cache_per_token_bytes: 0,
      kv_cache_dtype: null,
      kv_cache_dtype_assumed: false,
      kv_cache_note: null,
      is_moe: false,
      vision,
      projector: null,
      fusion: null,
      metadata_note: notes.length > 0 ? notes.join(' · ') : null,
      verification: null,
    }
    return finalizeDomainSpec(spec, rawCfg, name, ctx)
  }

  // 3. VLM or Vision Encoder-Decoder (e.g. Florence-2, VisionEncoderDecoderModel)
  const isEncoderDecoder = Boolean(
    rawCfg.is_encoder_decoder === true ||
    rawCfg.text_config?.is_encoder_decoder === true ||
    outerMt === 'florence2' ||
    unwrapped.isCompositeWrapper
  )

  if (hasVisionCfg && (hasTextSubCfg || hasTopLevelText)) {
    const vcfg = visionCfgObj!
    const { vision, diffNote: visionDiffNote } = parseVisionConfig(vcfg, effectiveRawCfg, false)
    const textRaw = effectiveRawCfg.text_config ?? effectiveRawCfg.llm_config ?? effectiveRawCfg
    const mergedTextCfg: Record<string, any> = {
      ...textRaw,
      architectures: effectiveRawCfg.architectures ?? textRaw.architectures,
      model_type: textRaw.model_type ?? effectiveRawCfg.model_type,
      tie_word_embeddings: textRaw.tie_word_embeddings ?? effectiveRawCfg.tie_word_embeddings,
      vocab_size: textRaw.vocab_size ?? effectiveRawCfg.vocab_size,
      torch_dtype: textRaw.torch_dtype ?? effectiveRawCfg.torch_dtype,
    }
    const textModality: ModelModality = isEncoderDecoder ? 'encoder_decoder' : 'vlm'
    const textSpec = parseTextSpec(mergedTextCfg, name, outerMt, textModality)
    const projector = parseProjectorConfig(effectiveRawCfg, vcfg, vision, textSpec)
    const fusion = parseFusionConfig(effectiveRawCfg, textRaw)
    const crossParams = isEncoderDecoder ? 0 : estimateCrossAttnParams(textSpec, fusion)

    const notes = [textSpec.metadata_note, visionDiffNote].filter(Boolean)
    textSpec.modality = textModality
    textSpec.vision = vision
    textSpec.projector = projector
    textSpec.fusion = fusion
    textSpec.total_params = textSpec.total_params + vision.estimated_params + projector.estimated_params + crossParams
    textSpec.active_params = textSpec.active_params + vision.estimated_params + projector.estimated_params + crossParams
    textSpec.estimated_params = textSpec.total_params
    textSpec.metadata_note = notes.length > 0 ? notes.join(' · ') : null
    return finalizeDomainSpec(textSpec, rawCfg, name, ctx)
  }

  // 4. Encoder-Decoder, Encoder-only, or Causal LLM (with optional text_config / llm_config unwrapping)
  const textRaw = rawCfg.text_config ?? rawCfg.llm_config
  const cfg = textRaw
    ? {
        ...textRaw,
        architectures: rawCfg.architectures ?? textRaw.architectures,
        model_type: textRaw.model_type ?? rawCfg.model_type,
        tie_word_embeddings: textRaw.tie_word_embeddings ?? rawCfg.tie_word_embeddings,
        vocab_size: textRaw.vocab_size ?? rawCfg.vocab_size,
        torch_dtype: textRaw.torch_dtype ?? rawCfg.torch_dtype,
      }
    : unwrapped.isCompositeWrapper
      ? unwrapped.effectiveConfig
      : rawCfg
  const resolvedMt = String(cfg.model_type || outerMt).toLowerCase()
  const resolvedArch = String((cfg.architectures && cfg.architectures[0]) || outerArch)
  if (isEncoderDecoder) {
    return finalizeDomainSpec(parseTextSpec(cfg, name, outerMt, 'encoder_decoder'), rawCfg, name, ctx)
  }
  const isEncoderOnly =
    cfg.is_decoder !== true &&
    (ENCODER_ONLY_MODEL_TYPES.has(resolvedMt) ||
      ENCODER_ONLY_ARCH_RE.test(resolvedArch) ||
      resolvedArch === 'Chronos2Model' ||
      resolvedArch === 'T5EncoderModel')
  return finalizeDomainSpec(parseTextSpec(cfg, name, outerMt, isEncoderOnly ? 'encoder_only' : 'llm'), rawCfg, name, ctx)
}

export function verifySpecAgainstTensors(
  spec: ArchSpec,
  tensors: TensorInfo[],
  coverage?: MetadataCoverage
): SpecVerificationResult {
  if (!tensors || tensors.length === 0) {
    const res: SpecVerificationResult = {
      status: 'unverified',
      verified_params: null,
      issues: [],
    }
    spec.verification = res
    return res
  }

  const issues: SpecVerificationIssue[] = []
  let verifiedParams = 0
  let hasVerifiedTensor = false
  for (const t of tensors) {
    if (t.category === 'quant_scale') continue
    if (t.is_verified_shape && t.numel !== null && t.numel !== undefined) {
      verifiedParams += t.numel
      hasVerifiedTensor = true
    }
  }

  const verifiedTotal = hasVerifiedTensor ? verifiedParams : null
  const completeCheckpoint = coverage ? coverage.shardsNotInspected === 0 : true

  if (spec.modality === 'structural') {
    spec.verified_params = verifiedTotal
    spec.total_params = verifiedTotal ?? spec.total_params
    spec.active_params = verifiedTotal ?? spec.active_params
    spec.param_source = verifiedTotal != null ? (completeCheckpoint ? 'safetensors' : 'partial') : spec.param_source
    spec.verification = {
      status: verifiedTotal != null ? (completeCheckpoint ? 'verified' : 'partial') : 'unverified',
      verified_params: verifiedTotal,
      issues: [],
    }
    return spec.verification
  }

  // 1. Tied embeddings & KV-cache dtype (LLM / VLM / Masked LM Encoder)
  if (spec.modality !== 'vision') {
    if (spec.modality !== 'encoder_only' || spec.encoder_head_type === 'masked_lm') {
      const hasLmHead =
        spec.modality === 'encoder_only'
          ? tensors.some(
              t =>
                t.module === 'lm_head' &&
                t.name.endsWith('.weight') &&
                Array.isArray(t.shape) &&
                t.shape.length === 2 &&
                t.shape[0] === spec.vocab_size
            )
          : tensors.some(
              t =>
                t.module === 'lm_head' ||
                t.name === 'lm_head.weight' ||
                t.name === 'language_model.lm_head.weight'
            )
      if (hasLmHead) {
        spec.tied_embeddings = false
      } else if (completeCheckpoint) {
        spec.tied_embeddings = true
      }
    }

    const kvSample = tensors.find(
      t =>
        t.dtype &&
        (t.module === 'k_proj' ||
          t.module === 'attention_kv_a' ||
          t.module === 'attention_qkv_fused' ||
          t.module === 'q_proj')
    )
    if (kvSample?.dtype && LOCAL_DTYPE_BYTES[kvSample.dtype]) {
      const b = LOCAL_DTYPE_BYTES[kvSample.dtype]
      spec.kv_cache_dtype = kvSample.dtype
      spec.kv_cache_dtype_assumed = false
      spec.kv_cache_per_token_bytes = computeKvCachePerTokenBytes(spec, b)
      spec.kv_cache_note = buildKvCacheNote(spec, b, kvSample.dtype, false)
    }

    // QK-Norm verification
    const qNorm = tensors.find(t => t.module === 'q_norm' && t.shape && t.shape.length > 0)
    if (qNorm && qNorm.shape) {
      spec.attention.qk_norm = true
      spec.attention.qk_norm_per_head = qNorm.shape[0] === spec.attention.head_dim
    }
    const oProjBias = tensors.find(t => t.module === 'o_proj' && t.name.endsWith('.bias'))
    if (oProjBias) {
      spec.attention.o_proj_bias = true
    } else if (completeCheckpoint && tensors.some(t => t.module === 'o_proj')) {
      spec.attention.o_proj_bias = false
    }
  }

  // 2. Vision invariants
  if (spec.vision) {
    const v = spec.vision
    const patchEmbed = tensors.find(
      t => t.module === 'vision_patch_embed' && t.name.endsWith('.weight') && Array.isArray(t.shape)
    )
    if (patchEmbed && patchEmbed.shape) {
      const s = patchEmbed.shape
      if (v.patch_embed_kind === 'conv2d' || v.patch_embed_kind === 'linear') {
        const flatDim = v.patch_size !== null ? v.num_channels * v.patch_size * v.patch_size : null
        const isLinearMatch =
          s.length === 2 &&
          s[0] === v.hidden_size &&
          (flatDim === null || s[1] === flatDim)
        if (isLinearMatch) {
          v.patch_embed_kind = 'linear'
        } else {
          const ok =
            v.patch_embed_kind === 'conv2d' &&
            s.length === 4 &&
            s[0] === v.hidden_size &&
            (v.patch_size === null || (s[2] === v.patch_size && s[3] === v.patch_size))
          if (!ok) {
            issues.push({
              code: 'patch_embed_shape',
              severity: 'mismatch',
              tensorName: patchEmbed.name,
              message: `Vision patch_embed shape [${s.join(', ')}] does not match config [D_v=${v.hidden_size}, C=${v.num_channels}, P=${v.patch_size}]`,
            })
          }
        }
      } else if (v.patch_embed_kind === 'conv3d') {
        const ok =
          s.length === 5 &&
          s[0] === v.hidden_size &&
          (v.temporal_patch_size === null || s[2] === v.temporal_patch_size) &&
          (v.patch_size === null || (s[3] === v.patch_size && s[4] === v.patch_size))
        if (!ok) {
          issues.push({
            code: 'patch_embed_shape',
            severity: 'mismatch',
            tensorName: patchEmbed.name,
            message: `Vision Conv3d patch_embed shape [${s.join(', ')}] does not match config [D_v=${v.hidden_size}, T_p=${v.temporal_patch_size}, P=${v.patch_size}]`,
          })
        }
      }
    }

    const hasClsTensor = tensors.some(t => t.module === 'vision_cls_token')
    const hasVisionTensors = tensors.some(t => t.component === 'vision' || t.module.startsWith('vision_'))
    if (hasClsTensor) {
      v.has_cls_token = true
    } else if (completeCheckpoint && hasVisionTensors) {
      v.has_cls_token = false
    }
    const posEmbed = tensors.find(t => t.module === 'vision_pos_embed' && Array.isArray(t.shape) && t.shape.length === 2)
    if (
      posEmbed?.shape &&
      posEmbed.shape[1] === v.hidden_size &&
      v.positional === 'learned_abs' &&
      spec.metadata_note?.includes('SiglipVisionConfig defaults')
    ) {
      const nPos = posEmbed.shape[0]
      const extra = (v.has_cls_token ? 1 : 0) + v.num_register_tokens
      if (nPos > extra) {
        v.num_patches = nPos - extra
        v.num_vision_tokens = nPos
        if (v.image_size === 224 && v.num_patches !== 196) {
          v.image_size = null
        }
      }
    }
    if (v.num_patches !== null) {
      v.num_vision_tokens = (v.has_cls_token ? 1 : 0) + v.num_register_tokens + v.num_patches
    }

    const qkvFused = tensors.find(t => t.module === 'vision_qkv_fused' && t.name.endsWith('.weight') && Array.isArray(t.shape))
    if (qkvFused?.shape && qkvFused.shape[0] === 3 * v.hidden_size) {
      v.attention.qkv_fused = true
    }
    if (tensors.some(t => t.module === 'vision_gate_proj')) {
      v.mlp_type = 'swiglu'
    }
  }

  // 3. Projector input/output checks
  if (spec.projector && spec.projector.kind !== 'none') {
    const p = spec.projector
    const isProjWeight = (t: TensorInfo, ...modules: string[]) =>
      modules.includes(t.module) &&
      (t.name.endsWith('.weight') || t.name.endsWith('mm_input_projection_weight')) &&
      Array.isArray(t.shape) &&
      t.shape.length === 2

    if (p.kind === 'pixtral_patch_merger') {
      const mergerWeight = tensors.find(t => isProjWeight(t, 'projector_merger'))
      if (mergerWeight?.shape) {
        const [outDim, inDim] = mergerWeight.shape
        if (inDim !== p.in_dim && outDim !== p.in_dim) {
          issues.push({
            code: 'projector_in_dim',
            severity: 'mismatch',
            tensorName: mergerWeight.name,
            message: `Projector weight shape [${outDim}, ${inDim}] does not match expected in_dim=${p.in_dim}`,
          })
        }
      }
      const l1Weight = tensors.find(t => isProjWeight(t, 'projector_linear1'))
      const l2Weight = tensors.find(t => isProjWeight(t, 'projector_linear2'))
      if (l1Weight?.shape) {
        const [d0, d1] = l1Weight.shape
        const expectedIn = spec.vision?.hidden_size
        const matchesOut = d0 === p.out_dim || d1 === p.out_dim
        const matchesIn = !expectedIn || d0 === expectedIn || d1 === expectedIn
        if (!matchesOut || !matchesIn) {
          issues.push({
            code: 'projector_out_dim',
            severity: 'mismatch',
            tensorName: l1Weight.name,
            message: `Projector linear_1 weight shape [${d0}, ${d1}] does not match expected [${p.out_dim}, ${expectedIn ?? '?'}]`,
          })
        }
      }
      if (l2Weight?.shape) {
        const [d0, d1] = l2Weight.shape
        if (d0 !== p.out_dim && d1 !== p.out_dim) {
          issues.push({
            code: 'projector_out_dim',
            severity: 'mismatch',
            tensorName: l2Weight.name,
            message: `Projector output weight shape [${d0}, ${d1}] does not match expected out_dim=${p.out_dim}`,
          })
        }
      }
      if (!l1Weight && !l2Weight && mergerWeight?.shape) {
        const [d0, d1] = mergerWeight.shape
        if (d0 !== p.out_dim && d1 !== p.out_dim) {
          issues.push({
            code: 'projector_out_dim',
            severity: 'mismatch',
            tensorName: mergerWeight.name,
            message: `Projector output weight shape [${d0}, ${d1}] does not match expected out_dim=${p.out_dim}`,
          })
        }
      }
    } else {
      const firstLinear = tensors.find(t =>
        isProjWeight(t, 'projector_linear1', 'projector_linear', 'projector_merger')
      )
      if (firstLinear?.shape) {
        const [outDim, inDim] = firstLinear.shape
        if (inDim !== p.in_dim && outDim !== p.in_dim) {
          issues.push({
            code: 'projector_in_dim',
            severity: 'mismatch',
            tensorName: firstLinear.name,
            message: `Projector weight shape [${outDim}, ${inDim}] does not match expected in_dim=${p.in_dim}`,
          })
        }
      }
      const lastLinear = tensors.find(t =>
        isProjWeight(t, 'projector_linear2', 'projector_linear', 'projector_merger')
      )
      if (lastLinear?.shape) {
        const [d0, d1] = lastLinear.shape
        if (d0 !== p.out_dim && d1 !== p.out_dim) {
          issues.push({
            code: 'projector_out_dim',
            severity: 'mismatch',
            tensorName: lastLinear.name,
            message: `Projector output weight shape [${d0}, ${d1}] does not match expected out_dim=${p.out_dim}`,
          })
        }
      }
    }
  }

  const hasMismatch = issues.some(i => i.severity === 'mismatch')
  const isPartial = !completeCheckpoint || verifiedTotal === null
  const status: SpecVerificationResult['status'] = hasMismatch
    ? 'mismatch'
    : isPartial
      ? 'partial'
      : 'verified'

  spec.verified_params = verifiedTotal
  spec.estimated_params = spec.total_params
  spec.param_source = isPartial
    ? verifiedTotal !== null
      ? 'partial'
      : 'config_estimate'
    : 'safetensors'

  const result: SpecVerificationResult = {
    status,
    verified_params: verifiedTotal,
    issues,
  }
  spec.verification = result
  return result
}
