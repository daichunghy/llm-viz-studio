import type { ModelModality, ParamSource, SpecVerificationResult } from '../engine/spec'

export type GraphLevel = 0 | 1 | 2 | 3

export type ModelComponent = 'vision' | 'projector' | 'encoder' | 'decoder' | 'text' | 'head' | 'unknown'

export type NodeKind =
  | 'embedding'
  | 'layer_group'
  | 'layer_block'
  | 'attention_block'
  | 'ffn_block'
  | 'moe_block'
  | 'linear'
  | 'norm'
  | 'residual'
  | 'math_op'
  | 'attention_op'
  | 'router'
  | 'expert'
  | 'head'
  | 'tensor'
  | 'io'
  | 'vision_embed'
  | 'vision_block'
  | 'vision_group'
  | 'vision_head'
  | 'projector'
  | 'fusion'
  | 'cross_attention'
  | 'unknown'

export type ConfidenceLevel = 'verified' | 'inferred' | 'partial' | 'config' | 'unknown'

export interface TensorRef {
  name: string
  shape: number[] | null
  dtype: string | null
  numel: number | null
  bytes: number | null
  shard: string
}

export interface TensorInfo extends TensorRef {
  layer: number | null
  module: string
  category: string
  expert: number | null
  is_verified_shape: boolean
  component?: ModelComponent
  visionStage?: 'local' | 'global'
}

export interface MetadataCoverage {
  totalNamedTensors: number
  tensorsWithVerifiedShapes: number
  tensorsWithoutShapeMetadata: number
  shardsInspected: number
  shardsNotInspected: number
  /** Declared model components for which no checkpoint weights were found. */
  missingWeightComponents?: string[]
  confidence: ConfidenceLevel
  modelRevision: string
}

export interface GraphNode {
  id: string
  label: string
  kind: NodeKind
  level: GraphLevel
  component?: ModelComponent
  parent?: string | null
  layer?: number | null
  module?: string
  submodule?: string
  params: number | null
  verified_params?: number | null
  estimated_params?: number | null
  dtype?: string | null
  in_dim?: number | string | null
  out_dim?: number | string | null
  shape_str?: string | null
  confidence: ConfidenceLevel
  evidence: string
  tensors: TensorRef[]
  collapsed_count?: number | null
  is_expanded?: boolean
  details?: Record<string, any>
  // layout coordinates populated by ELK
  x?: number
  y?: number
  width?: number
  height?: number
}

export interface GraphEdge {
  id: string
  src: string
  dst: string
  srcHandle?: string
  dstHandle?: string
  label?: string
  kind: 'data' | 'residual' | 'weight' | 'control'
  confidence: ConfidenceLevel
}

export interface ArchGraph {
  model_id: string
  model_type: string
  architecture: string
  modality?: ModelModality
  param_source?: ParamSource
  level: GraphLevel
  active_layer: number | null
  confidence: ConfidenceLevel
  metadata_source: 'safetensors' | 'config_only'
  metadata_note?: string | null
  coverage?: MetadataCoverage
  total_params: number
  verified_params: number | null
  estimated_params?: number | null
  verification?: SpecVerificationResult | null
  tied_note?: string | null
  nodes: GraphNode[]
  edges: GraphEdge[]
  layers: number[]
  vision_layers?: number[]
  unknowns: string[]
}

export interface ModelHierarchyItem {
  id: string
  label: string
  kind: string
  level: number
  component?: ModelComponent
  layer?: number | null
  nodeId: string
  params?: number | null
  children?: ModelHierarchyItem[]
}
