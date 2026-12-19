/**
 * Generalized SafeTensors Structural Auto-Discovery Engine.
 * Builds a verified hierarchical module graph directly from dotted tensor names, shapes, and dtypes,
 * and collapses contiguous AND interleaved repeating numbered blocks by structural signature hash.
 */
import type { MetadataCoverage, TensorInfo, TensorRef } from '../../graph/types'
import { buildSubfamilyEngineIR, classifyDomainArchitecture } from '../../modular/evidence/domainClassifier'
import { resolveShowcaseSpecSync } from '../../modular/custom/registry'
import type { ArchSpec, StructuralModuleNode, StructuralOpKind, StructuralSpec } from '../spec'

const QUANT_SCALE_RE = /(?:^|\.)(?:weight_scale(?:_inv)?|scale_inv|input_scale|activation_scale|weight_amax|amax|qzeros|outer_scale_denominator)$/i
const PACKED_NVFP4_SIDE_RE = /(_scale|_amax|_outer_scale_denominator)$/

export function isStructuralQuantScaleName(name: string): boolean {
  return QUANT_SCALE_RE.test(name) || PACKED_NVFP4_SIDE_RE.test(name)
}

function numelOf(shape: number[] | null): number {
  if (!shape || shape.length === 0) return 1
  return shape.reduce((acc, d) => acc * (Number.isFinite(d) && d > 0 ? d : 1), 1)
}

/**
 * Restore effective logical shapes for NVFP4 packed U8 weights when companion `_scale` tensors match 16:2 packing.
 */
export function normalizePackedQuantTensors(tensors: TensorInfo[]): {
  cleaned: TensorInfo[]
  nvfp4Count: number
  quantScaleCount: number
} {
  const byName = new Map<string, TensorInfo>()
  for (const t of tensors) byName.set(t.name, t)

  const unpacked = new Map<string, number[]>()
  for (const t of tensors) {
    if (t.dtype !== 'U8' && t.dtype !== 'u8') continue
    if (!t.shape || t.shape.length === 0) continue
    const scale = byName.get(`${t.name}_scale`)
    if (!scale?.shape || scale.shape.length !== t.shape.length) continue
    const s = scale.shape
    const w = t.shape
    if (
      s.slice(0, -1).every((dim, i) => dim === w[i]) &&
      s[s.length - 1] * 16 === w[w.length - 1] * 2
    ) {
      unpacked.set(t.name, [...w.slice(0, -1), w[w.length - 1] * 2])
    }
  }

  let quantScaleCount = 0
  const cleaned: TensorInfo[] = []
  for (const t of tensors) {
    const newShape = unpacked.get(t.name)
    if (newShape) {
      const n = numelOf(newShape)
      cleaned.push({
        ...t,
        shape: newShape,
        dtype: 'NVFP4',
        numel: n,
        bytes: Math.ceil(n / 2),
      })
      continue
    }
    const baseName = t.name.replace(PACKED_NVFP4_SIDE_RE, '')
    if (unpacked.has(baseName) || isStructuralQuantScaleName(t.name) || t.category === 'quant_scale') {
      quantScaleCount++
      continue
    }
    cleaned.push(t)
  }

  return { cleaned, nvfp4Count: unpacked.size, quantScaleCount }
}

function classifyLeafModuleOp(leafName: string, path: string, weightTensors: TensorRef[]): StructuralOpKind {
  const lowName = leafName.toLowerCase()
  const lowPath = path.toLowerCase()
  const primary = weightTensors.find(t => t.name.endsWith('.weight')) ?? weightTensors[0]
  const shape = primary?.shape
  const rank = shape?.length ?? 0

  if (rank === 5) return 'conv3d'
  if (rank === 4) return 'conv2d'
  if (rank === 3) {
    if (/expert|moe|w1|w2|w3|gate_up/i.test(lowPath)) return 'moe'
    return 'conv1d'
  }
  if (rank === 2) {
    if (
      /embed|wte|wpe|tok_embeddings|word_embeddings|patch_embed|pos_embed/i.test(lowName) ||
      (shape && shape[0] >= 16384 && shape[1] <= 8192 && !/lm_head|classifier|out_proj|score/.test(lowName))
    ) {
      return 'embedding'
    }
    return 'linear'
  }
  if (rank === 1) {
    if (/norm|ln|rmsnorm|groupnorm|batchnorm|bn|gamma|beta/i.test(lowPath)) return 'norm'
    return 'tensor'
  }
  return 'tensor'
}

function classifyContainerOp(name: string, children: StructuralModuleNode[]): StructuralOpKind {
  const low = name.toLowerCase()
  if (/moe|experts|block_sparse_moe/.test(low)) return 'moe'
  if (/self_attn|cross_attn|encoder_attn|decoder_attn|attn|attention/.test(low)) return 'attention'
  if (/mlp|ffn|feed_forward|geglu|swiglu/.test(low)) return 'mlp'
  if (children.every(c => c.repeatCount && c.repeatCount > 1)) return 'container'
  return 'container'
}

function summarizeDominantShape(tensors: TensorRef[]): { shapeSummary: string | null; dtype: string | null } {
  if (tensors.length === 0) return { shapeSummary: null, dtype: null }
  const preferred = tensors.find(t => t.name.endsWith('.weight') && t.shape?.length) ?? tensors.find(t => t.shape?.length)
  if (!preferred || !preferred.shape) {
    return { shapeSummary: null, dtype: tensors[0]?.dtype ?? null }
  }
  return {
    shapeSummary: `[${preferred.shape.join(', ')}]`,
    dtype: preferred.dtype ?? null,
  }
}

interface TrieNode {
  name: string
  path: string
  children: Map<string, TrieNode>
  tensors: TensorRef[]
}

const naturalCmp = (a: string, b: string): number => {
  const ai = /^\d+$/.test(a) ? Number(a) : NaN
  const bi = /^\d+$/.test(b) ? Number(b) : NaN
  if (!Number.isNaN(ai) && !Number.isNaN(bi)) return ai - bi
  if (!Number.isNaN(ai)) return -1
  if (!Number.isNaN(bi)) return 1
  return a.localeCompare(b)
}

function convertTrie(node: TrieNode): StructuralModuleNode {
  const childEntries = Array.from(node.children.values()).sort((a, b) => naturalCmp(a.name, b.name))
  const children = childEntries.map(convertTrie)

  let params = 0
  let verifiedParams = 0
  let tensorCount = node.tensors.length

  for (const t of node.tensors) {
    const n = t.numel ?? numelOf(t.shape)
    params += n
    if (t.shape && t.shape.length > 0) verifiedParams += n
  }
  for (const c of children) {
    params += c.params
    verifiedParams += c.verifiedParams
    tensorCount += c.tensorCount
  }

  const isLeaf = children.length === 0
  const opKind: StructuralOpKind = isLeaf
    ? classifyLeafModuleOp(node.name, node.path, node.tensors)
    : classifyContainerOp(node.name, children)
  const { shapeSummary, dtype } = summarizeDominantShape(node.tensors)

  return {
    id: node.path ? `st_${node.path.replace(/[^A-Za-z0-9_]/g, '_')}` : 'st_root',
    name: node.name,
    path: node.path,
    opKind,
    params,
    verifiedParams,
    shapeSummary,
    dtype,
    tensorCount,
    children,
    tensors: node.tensors,
  }
}

function structuralSignature(node: StructuralModuleNode): string {
  const tensorSig = node.tensors
    .map(t => {
      const leaf = t.name.split('.').pop() ?? t.name
      const shape = t.shape ? t.shape.join('x') : '?'
      return `${leaf}:${shape}:${t.dtype ?? ''}`
    })
    .sort()
    .join(',')
  // Note: ignore numeric module index in child signature only at the parent repeat level;
  // child names inside a block ('self_attn', 'q_proj') ARE structural roles.
  const childSig = node.children
    .map(c => `${c.name}[${c.repeatCount ?? 1}]:(${structuralSignature(c)})`)
    .join(';')
  return `${node.opKind}{${tensorSig}}|{${childSig}}`
}

/**
 * Collapse contiguous AND interleaved repeating numbered children (`0, 1, 2...`) that share the
 * exact same subtree structure and tensor shapes.
 */
export function collapseStructuralRepeats(node: StructuralModuleNode, minRun = 2): StructuralModuleNode {
  if (node.children.length === 0) return node

  const collapsedChildren = node.children.map(c => collapseStructuralRepeats(c, minRun))
  const numericIndices = new Map<string, number>()
  for (let i = 0; i < collapsedChildren.length; i++) {
    const c = collapsedChildren[i]
    if (/^\d+$/.test(c.name)) {
      numericIndices.set(c.id, Number(c.name))
    }
  }

  if (numericIndices.size < minRun) {
    return { ...node, children: collapsedChildren }
  }

  // Group all numeric children by exact structural signature so interleaved runs collapse cleanly too
  const sigGroups = new Map<string, { members: StructuralModuleNode[]; indices: number[]; firstOrder: number }>()
  for (let i = 0; i < collapsedChildren.length; i++) {
    const c = collapsedChildren[i]
    if (!numericIndices.has(c.id)) continue
    const sig = structuralSignature(c)
    const idxVal = numericIndices.get(c.id)!
    const grp = sigGroups.get(sig)
    if (grp) {
      grp.members.push(c)
      grp.indices.push(idxVal)
    } else {
      sigGroups.set(sig, { members: [c], indices: [idxVal], firstOrder: i })
    }
  }

  const emittedSig = new Set<string>()
  const nextChildren: StructuralModuleNode[] = []

  for (const c of collapsedChildren) {
    if (!numericIndices.has(c.id)) {
      nextChildren.push(c)
      continue
    }
    const sig = structuralSignature(c)
    const grp = sigGroups.get(sig)!
    if (grp.members.length < minRun) {
      nextChildren.push(c)
      continue
    }
    if (emittedSig.has(sig)) continue
    emittedSig.add(sig)

    const rep = grp.members[0]
    const totalParams = grp.members.reduce((acc, m) => acc + m.params, 0)
    const totalVerified = grp.members.reduce((acc, m) => acc + m.verifiedParams, 0)
    const totalTensors = grp.members.reduce((acc, m) => acc + m.tensorCount, 0)
    const sortedIndices = [...grp.indices].sort((a, b) => a - b)

    nextChildren.push({
      ...rep,
      id: `${node.path ? `st_${node.path.replace(/[^A-Za-z0-9_]/g, '_')}_` : 'st_'}repeat_${sortedIndices[0]}_${grp.members.length}`,
      name: `${grp.members.length} x ${node.name || 'Block'} [${formatIndexRange(sortedIndices)}]`,
      path: node.path || node.name,
      opKind: 'repeat_group',
      params: totalParams,
      verifiedParams: totalVerified,
      tensorCount: totalTensors,
      repeatCount: grp.members.length,
      repeatIndices: sortedIndices,
    })
  }

  return {
    ...node,
    children: nextChildren,
  }
}

export function formatIndexRange(indices: number[]): string {
  if (indices.length === 0) return ''
  if (indices.length === 1) return String(indices[0])
  const min = indices[0]
  const max = indices[indices.length - 1]
  if (max - min + 1 === indices.length) {
    return `${min}–${max}`
  }
  const preview = indices.slice(0, 3).join(', ')
  return indices.length > 3 ? `${preview}, …` : preview
}

export function buildStructuralModuleTree(tensors: TensorInfo[]): {
  root: StructuralModuleNode
  totalVerifiedParams: number
  tensorCount: number
  notes: string[]
} {
  const { cleaned, nvfp4Count, quantScaleCount } = normalizePackedQuantTensors(tensors)
  const trie: TrieNode = { name: 'model', path: '', children: new Map(), tensors: [] }

  for (const t of cleaned) {
    const dot = t.name.lastIndexOf('.')
    const modPath = dot > 0 ? t.name.slice(0, dot) : t.name
    const parts = modPath.split('.').filter(Boolean)
    let cur = trie
    let prefix = ''
    for (const seg of parts) {
      prefix = prefix ? `${prefix}.${seg}` : seg
      let child = cur.children.get(seg)
      if (!child) {
        child = { name: seg, path: prefix, children: new Map(), tensors: [] }
        cur.children.set(seg, child)
      }
      cur = child
    }
    cur.tensors.push({
      name: t.name,
      shape: t.shape,
      dtype: t.dtype,
      numel: t.numel,
      bytes: t.bytes,
      shard: t.shard,
    })
  }

  const rawRoot = convertTrie(trie)
  const collapsed = collapseStructuralRepeats(rawRoot, 2)

  // Unwrap generic wrapper ('model.*' or 'transformer.*') only when it isn't a named Diffusers component
  const singleChild =
    collapsed.tensors.length === 0 && collapsed.children.length === 1 ? collapsed.children[0] : null
  const root =
    singleChild && singleChild.children.length > 0 && (singleChild.name === 'model' || singleChild.name === 'blocks')
      ? singleChild
      : collapsed

  const notes: string[] = []
  if (nvfp4Count > 0) notes.push(`Unpacked ${nvfp4Count} NVFP4 4-bit tensor shapes`)
  if (quantScaleCount > 0) notes.push(`Filtered ${quantScaleCount} quantization scale tensors`)

  return {
    root,
    totalVerifiedParams: root.verifiedParams || root.params,
    tensorCount: cleaned.length,
    notes,
  }
}

function collectDominantStats(root: StructuralModuleNode): {
  maxWidth: number
  maxRepeatCount: number
  vocabGuess: number | null
  opCounts: Record<string, number>
  repeatGroups: string[]
} {
  let maxWidth = 0
  let maxRepeatCount = 0
  let vocabGuess: number | null = null
  const opCounts: Record<string, number> = {}
  const repeatGroups: string[] = []

  const walk = (n: StructuralModuleNode) => {
    opCounts[n.opKind] = (opCounts[n.opKind] ?? 0) + 1
    if (n.repeatCount && n.repeatCount > 1) {
      maxRepeatCount = Math.max(maxRepeatCount, n.repeatCount)
      repeatGroups.push(`${n.repeatCount} × ${n.path.split('.').pop() || 'block'}`)
    }
    for (const t of n.tensors) {
      if (t.shape && t.shape.length === 2) {
        const [r, c] = t.shape
        if (n.opKind === 'embedding' && r >= 16384 && c <= 16384) {
          vocabGuess = vocabGuess ?? r
          maxWidth = Math.max(maxWidth, c)
        } else if (r <= 32768 && c <= 32768) {
          maxWidth = Math.max(maxWidth, Math.min(r, c))
        }
      } else if (t.shape && t.shape.length >= 3) {
        maxWidth = Math.max(maxWidth, t.shape[0])
      }
    }
    for (const ch of n.children) walk(ch)
  }
  walk(root)

  return { maxWidth: maxWidth || 512, maxRepeatCount: maxRepeatCount || 1, vocabGuess, opCounts, repeatGroups }
}

/**
 * Assemble a first-class `ArchSpec` (`modality: 'structural'`) from SafeTensors headers + optional config/model_index.
 */
export function buildStructuralArchSpec(
  name: string,
  tensors: TensorInfo[],
  opts?: {
    rawConfig?: Record<string, any> | null
    modelIndex?: Record<string, any> | null
    modulesJson?: Array<Record<string, any>> | null
    adapterConfig?: Record<string, any> | null
    coverage?: MetadataCoverage | null
    isLocal?: boolean
    pipelineTag?: string | null
    libraryName?: string | null
  }
): ArchSpec {
  const { root, totalVerifiedParams, tensorCount, notes } = buildStructuralModuleTree(tensors)
  const rawCfg = opts?.rawConfig ?? null
  const modelIdx = opts?.modelIndex ?? null

  const pipelineClass = modelIdx?._class_name ? String(modelIdx._class_name) : null
  const sourceKind: StructuralSpec['sourceKind'] = opts?.isLocal
    ? 'local_safetensors'
    : modelIdx
      ? 'hf_diffusers'
      : 'hf_safetensors'

  const componentNames = root.children.length > 0 ? root.children.map(c => c.name) : [root.name]
  const stats = collectDominantStats(root)

  const mt = String(rawCfg?.model_type || (pipelineClass ? 'diffusers_pipeline' : 'safetensors_tree'))
  const arch = String((rawCfg?.architectures && rawCfg.architectures[0]) || pipelineClass || 'SafeTensorsModuleTree')

  const noteParts = [
    pipelineClass ? `Diffusers pipeline (${pipelineClass})` : 'Structural SafeTensors auto-discovery',
    ...notes,
    stats.repeatGroups.length > 0 ? `Collapsed ${stats.repeatGroups.slice(0, 3).join(', ')}` : null,
  ].filter(Boolean) as string[]

  const structural: StructuralSpec = {
    sourceKind,
    pipelineClass,
    componentNames,
    totalVerifiedParams,
    tensorCount,
    root,
    notes: noteParts,
  }

  const complete = opts?.coverage
    ? opts.coverage.shardsNotInspected === 0 && !opts.coverage.missingWeightComponents?.length
    : true
  const domainInfo = classifyDomainArchitecture({
    rawConfig: rawCfg,
    modelIndex: modelIdx,
    modulesJson: opts?.modulesJson,
    adapterConfig: opts?.adapterConfig,
    modelId: name,
    tensors,
    pipelineTag: opts?.pipelineTag,
    libraryName: opts?.libraryName,
  })
  const classification = {
    ...domainInfo.classification,
    inspectionMode: 'structural_checkpoint_tree' as const,
    supportStage: 'structural_only' as const,
  }
  const matchedSubfamilyGraph =
    domainInfo.matchedEntry &&
    !domainInfo.matchedEntry.usesNativeTransformerRenderer &&
    domainInfo.matchedEntry.stages?.length
      ? buildSubfamilyEngineIR({
          entry: domainInfo.matchedEntry,
          cfg: { ...(rawCfg || {}), ...(modelIdx || {}) },
          tensors,
        })
      : null

  const customSpec = resolveShowcaseSpecSync(name)
  return {
    name,
    model_type: mt,
    architecture: arch,
    modality: 'structural',
    param_source: totalVerifiedParams > 0 ? (complete ? 'safetensors' : 'partial') : 'unknown',
    hidden_size: stats.maxWidth,
    num_layers: stats.maxRepeatCount,
    vocab_size: stats.vocabGuess,
    context_length: Number(rawCfg?.max_position_embeddings ?? 0) || 0,
    intermediate_size: stats.maxWidth * 4,
    activation: 'auto',
    attention: {
      kind: 'MHA',
      num_heads: Math.max(1, Math.round(stats.maxWidth / 64)),
      num_kv_heads: Math.max(1, Math.round(stats.maxWidth / 64)),
      head_dim: 64,
      sliding_window: null,
      sliding_pattern: null,
      qk_norm: false,
      attention_bias: false,
      mla: null,
    },
    moe: null,
    norm_type: 'auto',
    norm_mode: 'pre',
    positional: 'nope',
    rope_theta: null,
    hybrid_note: null,
    parallel_block: false,
    tied_embeddings: false,
    total_params: totalVerifiedParams,
    active_params: totalVerifiedParams,
    embed_params: 0,
    verified_params: totalVerifiedParams,
    estimated_params: totalVerifiedParams,
    kv_cache_per_token_bytes: 0,
    kv_cache_dtype: null,
    kv_cache_dtype_assumed: false,
    kv_cache_note: null,
    is_moe: (stats.opCounts.moe ?? 0) > 0,
    vision: null,
    projector: null,
    fusion: null,
    structural,
    subfamilyGraph: matchedSubfamilyGraph,
    domainClassification: classification,
    customArch: customSpec,
    perLayerSchedule: domainInfo.perLayerSchedule,
    quantization: classification.quantization ?? null,
    requires_trust_remote_code: classification.requiresTrustRemoteCode ?? false,
    metadata_note: noteParts.join(' · '),
    verification: {
      status: totalVerifiedParams > 0 ? (complete ? 'verified' : 'partial') : 'unverified',
      verified_params: totalVerifiedParams,
      issues: [],
    },
  }
}
