import { Fragment, useEffect, useState, useRef, useCallback, useMemo, lazy, Suspense } from 'react'
import {
  fetchArchSpec,
  fetchModelInventory,
  searchModels,
  HuggingFaceApiError,
  downloadArchitectureDiagram,
  sanitizeExportFilename,
  svgToPngBlob,
  triggerDownload,
} from '../../shared/api/api'
import { fmtParams, fmtNum, type ArchSpec } from '../../shared/model-metadata/types'
import { deltaAt, usesRope, isLayerMoe, verifySpecAgainstTensors } from '../../engine/spec'
import { annotate } from '../../graph/mapping'
import type { MetadataCoverage, TensorInfo } from '../../graph/types'
import { buildSemanticTree } from '../../engine/semantic/tree'
import { computeDiagramLayout } from '../../engine/semantic/layout'
import { renderSemanticDiagram } from '../../engine/semantic/render'
import { type DiagramCamera } from '../../engine/semantic/tensorScene'
import {
  DEFAULT_FLOW_PROMPT,
  buildFlowTimeline,
  buildVisionPatches,
  findFlowStageIndexForNode,
  tokenizeEffectivePrompt,
  type ImagePreset,
} from '../../engine/semantic/flowSimulation'
import type {
  WorkspaceState,
  DetailPreset,
  DiagramStage,
  LayoutedNode,
  SemanticNode,
} from '../../engine/semantic/types'
import {
  ArrowLeftIcon,
  CheckIcon,
  ChevronDownIcon,
  ChevronUpIcon,
  CloseIcon,
  CompareIcon,
  ExternalLinkIcon,
  FitIcon,
  FocusIcon,
  ResetIcon,
  SearchIcon,
  ShareIcon,
} from '../../shared/ui/Icons'

const InferenceWalkthrough = lazy(() => import('../inference/InferenceWalkthrough'))
const Scene3DCanvas = lazy(() => import('./Scene3DCanvas'))

const DEFAULT_CAMERA: DiagramCamera = { yaw: -32, pitch: -23 }

const DETAIL_MODE_META: Record<DetailPreset, { label: string; summary: string }> = {
  1: {
    label: '1 · Overview',
    summary: 'Macro blocks, residual stream & parameter share',
  },
  2: {
    label: '2 · Modules',
    summary: 'Projections (Q/K/V/O, GQA/MLA), MoE & Vision mergers',
  },
  3: {
    label: '3 · Deep',
    summary: 'Atomic tensor math, masks, norms & exact shapes',
  },
}

interface SearchTreeEntry {
  node: SemanticNode
  ancestors: string[]
}

interface CompareModelSuggestion {
  id: string
  author?: string
  pipeline_tag?: string
  downloads?: number
}

function cleanCompareModelId(raw: string): string | null {
  let s = raw.trim()
  if (!s) return null

  if (/^https?:\/\//i.test(s)) {
    try {
      const url = new URL(s)
      if (!/^(?:www\.)?huggingface\.co$/i.test(url.hostname)) return null
      s = url.pathname
    } catch {
      return null
    }
  } else {
    s = s.replace(/^(?:www\.)?huggingface\.co\//i, '')
  }

  s = s.split(/[?#]/, 1)[0]
  s = s.replace(/^\/+/, '')
  s = s.replace(/\/(?:tree|blob|resolve)\/[^/]+(?:\/.*)?$/i, '')
  s = s.replace(/\/+$/, '')
  const parts = s.split('/')
  if (parts.length !== 2 || parts.some(part => !part || /\s/.test(part))) return null
  return `${parts[0]}/${parts[1]}`
}

function formatModalityLabel(modality?: ArchSpec['modality']): string {
  if (modality === 'vision') return 'Vision Encoder'
  if (modality === 'vlm') return 'Vision-Language (VLM)'
  return 'LLM'
}

function formatImageSize(sz: number | [number, number] | null | undefined): string {
  if (sz == null) return 'Dynamic'
  if (Array.isArray(sz)) return `${sz[0]} × ${sz[1]}`
  return `${sz} × ${sz}`
}

function formatBytes(bytes: number | null | undefined): string {
  if (bytes === null || bytes === undefined) return '—'
  if (bytes === 0) return '0 B (no KV cache)'
  if (bytes >= 1024 * 1024) return `${(bytes / (1024 * 1024)).toFixed(2)} MiB`
  if (bytes >= 1024) return `${(bytes / 1024).toFixed(1)} KiB`
  return `${bytes.toLocaleString()} B`
}

function collectSemanticTreeEntries(
  node: SemanticNode,
  ancestors: string[] = [],
  out: SearchTreeEntry[] = []
): SearchTreeEntry[] {
  if (node.kind !== 'model') {
    out.push({ node, ancestors })
  }
  const nextAncestors = node.is_expandable ? [...ancestors, node.id] : ancestors
  if (node.children) {
    for (const child of node.children) {
      collectSemanticTreeEntries(child, nextAncestors, out)
    }
  }
  return out
}

function treeContainsId(node: SemanticNode | null, targetId: string): boolean {
  if (!node) return false
  if (node.id === targetId) return true
  if (node.children) {
    for (const c of node.children) {
      if (treeContainsId(c, targetId)) return true
    }
  }
  return false
}

function remapLayerNodeId(
  nodeId: string,
  oldLayer: number,
  newLayer: number,
  spec: ArchSpec
): string {
  const prefix = `layer_${oldLayer}_`
  if (!nodeId.startsWith(prefix)) return nodeId
  let suffix = nodeId.slice(prefix.length)
  const wasMoe = isLayerMoe(spec, oldLayer)
  const isNowMoe = isLayerMoe(spec, newLayer)
  if (wasMoe && !isNowMoe && suffix === 'moe') suffix = 'ffn'
  else if (!wasMoe && isNowMoe && suffix === 'ffn') suffix = 'moe'
  return `layer_${newLayer}_${suffix}`
}

function remapVisionLayerNodeId(
  nodeId: string,
  oldVLayer: number,
  newVLayer: number
): string {
  const prefix = `vision_layer_${oldVLayer}_`
  if (!nodeId.startsWith(prefix)) return nodeId
  return `vision_layer_${newVLayer}_${nodeId.slice(prefix.length)}`
}

export default function DiagramView({ model }: { model: string }) {
  const [spec, setSpec] = useState<ArchSpec | null>(null)
  const [tensors, setTensors] = useState<TensorInfo[]>([])
  const [inventoryCoverage, setInventoryCoverage] = useState<MetadataCoverage | null>(null)
  const [inventoryNote, setInventoryNote] = useState<string | null>(null)
  const [err, setErr] = useState('')
  const [loading, setLoading] = useState(true)

  // Interactive Workspace State
  const [preset, setPreset] = useState<DetailPreset>(1)
  const [expandedIds, setExpandedIds] = useState<Set<string>>(new Set())
  const [collapsedIds, setCollapsedIds] = useState<Set<string>>(new Set())
  const [selectedLayer, setSelectedLayer] = useState<number>(0)
  const [selectedVisionLayer, setSelectedVisionLayer] = useState<number>(0)
  const [activeStage, setActiveStage] = useState<DiagramStage>('all')
  const [selectedNodeId, setSelectedNodeId] = useState<string | null>(null)
  const [focusedNodeId, setFocusedNodeId] = useState<string | null>(null)

  // In-Diagram Component Search
  const [searchQuery, setSearchQuery] = useState('')
  const [showSearchDropdown, setShowSearchDropdown] = useState(false)
  const [searchHighlightIdx, setSearchHighlightIdx] = useState(-1)
  const searchRef = useRef<HTMLDivElement>(null)
  const pendingZoomNodeIdRef = useRef<string | null>(null)

  // Share Toast
  const [shareToast, setShareToast] = useState<{ message: string; isError: boolean } | null>(null)
  const toastTimerRef = useRef<ReturnType<typeof setTimeout> | null>(null)

  const showShareToast = useCallback((message: string, isError: boolean, durationMs = 2800) => {
    if (toastTimerRef.current !== null) {
      clearTimeout(toastTimerRef.current)
    }
    setShareToast({ message, isError })
    toastTimerRef.current = setTimeout(() => {
      toastTimerRef.current = null
      setShareToast(null)
    }, durationMs)
  }, [])

  useEffect(() => {
    return () => {
      if (toastTimerRef.current !== null) {
        clearTimeout(toastTimerRef.current)
      }
    }
  }, [])
  // Model Comparison Modal State
  const [showCompareModal, setShowCompareModal] = useState(false)
  const compareTriggerRef = useRef<HTMLButtonElement | null>(null)
  const compareInputRef = useRef<HTMLInputElement>(null)
  const placingCompareFocus = useRef(false)
  const [compareModel, setCompareModel] = useState('HuggingFaceTB/SmolLM2-1.7B')
  const [compareSpec, setCompareSpec] = useState<ArchSpec | null>(null)
  const [compareLoading, setCompareLoading] = useState(false)
  const [compareError, setCompareError] = useState<string | null>(null)
  const [compareSuggestions, setCompareSuggestions] = useState<CompareModelSuggestion[]>([])
  const [compareSearchLoading, setCompareSearchLoading] = useState(false)
  const [compareSearchError, setCompareSearchError] = useState<string | null>(null)
  const [showCompareSuggestions, setShowCompareSuggestions] = useState(false)
  const [compareHighlightIdx, setCompareHighlightIdx] = useState(-1)

  // UI Panels & Canvas Viewport
  const [showInference, setShowInference] = useState(false)
  const shortcutDialogRef = useRef<HTMLDialogElement>(null)
  const shortcutCloseRef = useRef<HTMLButtonElement>(null)
  const shortcutTriggerRef = useRef<Element | null>(null)
  const shortcutButtonRef = useRef<HTMLButtonElement>(null)

  const openShortcuts = (trigger: Element) => {
    const dialog = shortcutDialogRef.current
    if (!dialog || dialog.open || showInference || showCompareModal) return
    shortcutTriggerRef.current = trigger
    dialog.showModal()
    shortcutCloseRef.current?.focus()
  }

  const restoreShortcutFocus = () => {
    const trigger = shortcutTriggerRef.current
    if (!trigger) return
    shortcutTriggerRef.current = null
    if (trigger.isConnected && (trigger instanceof HTMLElement || trigger instanceof SVGElement)) {
      trigger.focus({ preventScroll: true })
    } else {
      shortcutButtonRef.current?.focus({ preventScroll: true })
    }
  }
  const tourTriggerRef = useRef<HTMLButtonElement | null>(null)

  const closeShortcuts = () => {
    shortcutDialogRef.current?.close()
    restoreShortcutFocus()
  }

  useEffect(() => {
    if (showInference) return
    const trigger = tourTriggerRef.current
    tourTriggerRef.current = null
    if (trigger?.isConnected) trigger.focus({ preventScroll: true })
  }, [showInference])
  const [spatial, setSpatial] = useState(() => new URLSearchParams(window.location.search).get('view') === '3d')
  const [showExportMenu, setShowExportMenu] = useState(false)
  const exportRef = useRef<HTMLDivElement>(null)

  // 3D WebGL Flow Simulation State
  const [flowPrompt, setFlowPrompt] = useState(DEFAULT_FLOW_PROMPT)
  const [imagePreset, setImagePreset] = useState<ImagePreset>('native')
  const [activeStageIndex, setActiveStageIndex] = useState(0)
  const [reset3dTrigger, setReset3dTrigger] = useState(0)
  const [focus3dTrigger, setFocus3dTrigger] = useState(0)
  const capture3dPngRef = useRef<(() => Promise<Blob | null>) | null>(null)
  const handleRegisterCapturePng = useCallback((fn: (() => Promise<Blob | null>) | null) => {
    capture3dPngRef.current = fn
  }, [])

  const [scale, setScale] = useState(1)
  const [tx, setTx] = useState(0)
  const [ty, setTy] = useState(0)
  const scaleRef = useRef(1)
  scaleRef.current = scale
  const txRef = useRef(0)
  txRef.current = tx
  const tyRef = useRef(0)
  tyRef.current = ty

  const drag = useRef<{
    pointerId: number
    x: number
    y: number
    tx: number
    ty: number
    moved: boolean
  } | null>(null)
  const skipClick = useRef(false)
  const stage = useRef<HTMLDivElement>(null)
  const keyboardNode = useRef<string | null>(null)
  const fittedKeyRef = useRef<string | null>(null)
  const prevFocusRef = useRef<string | null>(null)

  // Restore state from URL query parameters on initial mount
  useEffect(() => {
    try {
      const params = new URLSearchParams(window.location.search)
      const p = parseInt(params.get('preset') || '', 10)
      if (p === 1 || p === 2 || p === 3) setPreset(p as DetailPreset)
      const l = parseInt(params.get('layer') || '', 10)
      if (!isNaN(l) && l >= 0) setSelectedLayer(l)
      const vl = parseInt(params.get('vlayer') || '', 10)
      if (!isNaN(vl) && vl >= 0) setSelectedVisionLayer(vl)
      const stg = params.get('stage')
      if (stg === 'all' || stg === 'vision' || stg === 'projector' || stg === 'text') {
        setActiveStage(stg)
      }
      const n = params.get('node')
      if (n) setSelectedNodeId(n)
      const f = params.get('focus')
      if (f) {
        setFocusedNodeId(f)
        prevFocusRef.current = f
      }
      const exp = params.get('expanded')
      if (exp) setExpandedIds(new Set(exp.split(',').filter(Boolean)))
      const collapsed = params.get('collapsed')
      if (collapsed) setCollapsedIds(new Set(collapsed.split(',').filter(Boolean)))
    } catch {
      // Ignore URL parsing errors
    }
  }, [])

  // Close search & export dropdowns on click outside + Escape
  useEffect(() => {
    const onMouseDown = (e: MouseEvent) => {
      if (searchRef.current && !searchRef.current.contains(e.target as Node)) {
        setShowSearchDropdown(false)
      }
      if (exportRef.current && !exportRef.current.contains(e.target as Node)) {
        setShowExportMenu(false)
      }
    }
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === 'Escape') {
        setShowExportMenu(false)
        setShowCompareModal(false)
      }
    }
    document.addEventListener('mousedown', onMouseDown)
    document.addEventListener('keydown', onKeyDown)
    return () => {
      document.removeEventListener('mousedown', onMouseDown)
      document.removeEventListener('keydown', onKeyDown)
    }
  }, [])

  useEffect(() => {
    if (showCompareModal) {
      // Place focus without opening suggestions or starting an extra search.
      placingCompareFocus.current = true
      compareInputRef.current?.focus({ preventScroll: true })
      placingCompareFocus.current = false
      return
    }

    const trigger = compareTriggerRef.current
    if (!trigger) return
    compareTriggerRef.current = null
    setShowCompareSuggestions(false)
    if (trigger.isConnected) trigger.focus({ preventScroll: true })
  }, [showCompareModal])

  // Search Hugging Face only while the comparison input is active.
  useEffect(() => {
    if (!showCompareModal || !showCompareSuggestions) {
      setCompareSuggestions([])
      setCompareSearchLoading(false)
      setCompareSearchError(null)
      return
    }

    const query = compareModel.trim()
    if (!query || /^(?:https?:\/\/)?(?:www\.)?huggingface\.co\//i.test(query)) {
      setCompareSuggestions([])
      setCompareSearchLoading(false)
      setCompareSearchError(null)
      return
    }

    const controller = new AbortController()
    setCompareSearchLoading(true)
    setCompareSearchError(null)
    const timer = setTimeout(() => {
      searchModels(query, controller.signal)
        .then(results => {
          if (!controller.signal.aborted) {
            setCompareSuggestions(results)
            setCompareHighlightIdx(-1)
          }
        })
        .catch(err => {
          if (controller.signal.aborted) return
          setCompareSuggestions([])
          setCompareSearchError(
            err instanceof Error
              ? `Could not search Hugging Face models: ${err.message}`
              : 'Could not search Hugging Face models. Check your connection and try again.'
          )
        })
        .finally(() => {
          if (!controller.signal.aborted) setCompareSearchLoading(false)
        })
    }, 250)

    return () => {
      clearTimeout(timer)
      controller.abort()
    }
  }, [showCompareModal, showCompareSuggestions, compareModel])

  // Debounced fetch comparison model spec for complete model IDs and Hugging Face URLs.
  useEffect(() => {
    if (!showCompareModal) return
    const cleaned = cleanCompareModelId(compareModel)
    if (!cleaned) {
      setCompareSpec(null)
      setCompareLoading(false)
      setCompareError(null)
      return
    }
    const controller = new AbortController()
    setCompareLoading(true)
    setCompareError(null)
    const timer = setTimeout(() => {
      fetchArchSpec(cleaned, controller.signal)
        .then(s => {
          if (!controller.signal.aborted) {
            setCompareSpec(s)
            setCompareLoading(false)
          }
        })
        .catch(err => {
          if (controller.signal.aborted) return
          setCompareSpec(null)
          setCompareLoading(false)
          setCompareError(
            err instanceof HuggingFaceApiError
              ? err.message
              : err instanceof Error
                ? err.message
                : String(err)
          )
        })
    }, 350)
    return () => {
      clearTimeout(timer)
      controller.abort()
    }
  }, [showCompareModal, compareModel])

  // Initial fetch of model specifications and SafeTensors metadata
  useEffect(() => {
    const controller = new AbortController()
    let active = true
    setLoading(true)
    setErr('')
    fittedKeyRef.current = null
    ;(async () => {
      const loadOnce = async () => {
        const [s, inv] = await Promise.all([
          fetchArchSpec(model, controller.signal),
          fetchModelInventory(model, controller.signal, selectedLayer).catch(invErr => {
            if (invErr?.name === 'AbortError' && (!active || controller.signal.aborted)) {
              throw invErr
            }
            return {
              tensors: [],
              available: false,
              note: null as string | null,
              coverage: undefined as unknown as MetadataCoverage,
            }
          }),
        ])
        return { s, inv }
      }

      try {
        let loaded: { s: ArchSpec; inv: { tensors: TensorInfo[]; available: boolean; note?: string | null; coverage: MetadataCoverage } }
        try {
          loaded = await loadOnce()
        } catch (firstErr: any) {
          if (!active || controller.signal.aborted) return
          if (firstErr?.name === 'AbortError') {
            // Upstream shared request aborted while this mount is still active — retry cleanly
            loaded = await loadOnce()
          } else {
            throw firstErr
          }
        }
        if (!active || controller.signal.aborted) return
        const { s, inv } = loaded
        const annotated = inv.tensors.length > 0 ? annotate(inv.tensors) : []
        const verifiedSpec: ArchSpec = { ...s }
        if (annotated.length > 0) {
          verifySpecAgainstTensors(verifiedSpec, annotated, inv.coverage)
        }
        setSpec(verifiedSpec)
        setTensors(annotated)
        setInventoryCoverage(inv.coverage ?? null)
        setInventoryNote(inv.note ?? null)
        setLoading(false)
      } catch (e: any) {
        if (!active || controller.signal.aborted) return
        setErr(e?.message || 'Failed to load model specification')
        setLoading(false)
      }
    })()
    return () => {
      active = false
      controller.abort()
    }
    // Only fetch initial inventory on model change; layer-triggered shard fetches run below
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [model])

  // Re-fetch shards for newly selected layer on >24-shard partial checkpoints
  useEffect(() => {
    if (!spec || !inventoryCoverage || inventoryCoverage.shardsNotInspected <= 0) return
    const controller = new AbortController()
    let active = true
    fetchModelInventory(model, controller.signal, selectedLayer)
      .then(inv => {
        if (!active || !inv.tensors.length) return
        const annotated = annotate(inv.tensors)
        setTensors(annotated)
        setInventoryCoverage(inv.coverage ?? null)
        setInventoryNote(inv.note ?? null)
        setSpec(prev => {
          if (!prev) return prev
          const next = { ...prev }
          verifySpecAgainstTensors(next, annotated, inv.coverage)
          return next
        })
      })
      .catch(() => {})
    return () => {
      active = false
      controller.abort()
    }
  }, [model, selectedLayer, selectedVisionLayer, inventoryCoverage?.shardsNotInspected, spec !== null])

  // Build semantic tree
  const semanticTree = useMemo(() => {
    if (!spec) return null
    return buildSemanticTree(spec, tensors, selectedLayer, selectedVisionLayer)
  }, [spec, tensors, selectedLayer, selectedVisionLayer])

  // Current workspace state object
  const workspaceState: WorkspaceState = useMemo(
    () => ({
      preset,
      expandedIds,
      collapsedIds,
      selectedLayer,
      selectedVisionLayer,
      activeStage,
      selectedNodeId,
      focusedNodeId,
    }),
    [preset, expandedIds, collapsedIds, selectedLayer, selectedVisionLayer, activeStage, selectedNodeId, focusedNodeId]
  )

  // Compute dynamic diagram layout
  const layout = useMemo(() => {
    if (!semanticTree || !spec) return null
    return computeDiagramLayout(semanticTree, spec, workspaceState)
  }, [semanticTree, spec, workspaceState])

  // Render 2D SVG string — NEVER depends on scale, tx, or ty, and skipped when 3D WebGL scene is active
  const svgString = useMemo(() => {
    if (!layout || !spec || spatial) return ''
    return renderSemanticDiagram(layout, spec, workspaceState, {
      interactive: true,
      selectedNodeId,
      focusedNodeId,
    })
  }, [layout, spec, workspaceState, selectedNodeId, focusedNodeId, spatial])

  // 3D Interactive Token & Vision Flow Simulation
  const flowTokens = useMemo(() => {
    if (!spec || spec.modality === 'vision') return []
    return tokenizeEffectivePrompt(flowPrompt, spec)
  }, [spec, flowPrompt])

  const visionGrid = useMemo(() => {
    if (!spec || spec.modality === 'llm') return null
    return buildVisionPatches(spec, imagePreset)
  }, [spec, imagePreset])

  const flowTimeline = useMemo(() => {
    if (!spec || !spatial) return []
    return buildFlowTimeline(spec, semanticTree, layout, {
      prompt: flowPrompt,
      preset,
      selectedLayer,
      selectedVisionLayer,
      imagePreset,
    })
  }, [spec, spatial, semanticTree, layout, flowPrompt, preset, selectedLayer, selectedVisionLayer, imagePreset])

  useEffect(() => {
    if (flowTimeline.length === 0) {
      setActiveStageIndex(0)
      return
    }
    setActiveStageIndex(prev => Math.min(prev, flowTimeline.length - 1))
  }, [flowTimeline.length])


  useEffect(() => {
    if (!keyboardNode.current) return
    const nodes = stage.current?.querySelectorAll<SVGElement>('[data-node-id]')
    Array.from(nodes ?? []).find(node => node.dataset.nodeId === keyboardNode.current)?.focus()
    keyboardNode.current = null
  }, [svgString])

  const panToNode = useCallback((node: LayoutedNode) => {
    const el = stage.current
    if (!el || !el.clientWidth || !el.clientHeight) return
    const curScale = scaleRef.current
    const targetScale = Math.max(curScale, 1.0)
    const volume = spatial
      ? Array.from(el.querySelectorAll<SVGGElement>('.tensor-volume')).find(v => v.dataset.nodeId === node.id)
      : undefined
    const bounds = volume?.getBoundingClientRect()
    const stageBounds = el.getBoundingClientRect()
    const x = bounds ? (bounds.left - stageBounds.left + bounds.width / 2 - txRef.current) / curScale : node.cx
    const y = bounds ? (bounds.top - stageBounds.top + bounds.height / 2 - tyRef.current) / curScale : node.topY + node.height / 2
    setScale(targetScale)
    setTx(el.clientWidth / 2 - x * targetScale)
    setTy(el.clientHeight / 2 - y * targetScale)
  }, [spatial])

  // Selected node lookup for inspector (fallback to semanticTree if node is inside collapsed group)
  const selectedNode: LayoutedNode | null = useMemo(() => {
    if (!selectedNodeId || !layout) return null
    return layout.allNodes.get(selectedNodeId) || null
  }, [selectedNodeId, layout])

  // Focus node lookup for breadcrumbs
  const focusedNode: LayoutedNode | null = useMemo(() => {
    if (!focusedNodeId || !layout) return null
    return layout.allNodes.get(focusedNodeId) || null
  }, [focusedNodeId, layout])

  const diagramWidth = layout?.width
  const diagramHeight = layout?.height
  const fit = useCallback(() => {
    const el = stage.current
    if (!el || !diagramWidth || !diagramHeight || !el.clientWidth || !el.clientHeight) return
    const pad = 24
    const compactScene = spatial && el.clientWidth < 600
    const top = compactScene ? 76 : pad
    const bottom = compactScene ? 50 : pad
    const targetScale = Math.max(0.08, Math.min(
      (el.clientWidth - pad * 2) / diagramWidth,
      (el.clientHeight - top - bottom) / diagramHeight,
      1,
    ))
    setScale(targetScale)
    setTx((el.clientWidth - diagramWidth * targetScale) / 2)
    setTy(top + (el.clientHeight - top - bottom - diagramHeight * targetScale) / 2)
  }, [diagramWidth, diagramHeight, spatial])

  // Fit ONLY on initial model load, 2D <-> 3D view switch, or Focus Mode entry/exit — preserve pan/zoom on Inspector/Banner resize!
  useEffect(() => {
    const el = stage.current
    if (!el || loading || err || !diagramWidth || !diagramHeight) return
    const fitKey = `${model}|${spatial ? '3d' : '2d'}`
    const tryInitialFit = () => {
      if (fittedKeyRef.current !== fitKey && el.clientWidth > 0 && el.clientHeight > 0) {
        fit()
        fittedKeyRef.current = fitKey
      }
    }
    tryInitialFit()
    const observer = new ResizeObserver(tryInitialFit)
    observer.observe(el)
    return () => observer.disconnect()
  }, [fit, loading, err, model, spatial, diagramWidth, diagramHeight])

  useEffect(() => {
    if (prevFocusRef.current !== focusedNodeId) {
      prevFocusRef.current = focusedNodeId
      if (diagramWidth && diagramHeight && fittedKeyRef.current) {
        fit()
      }
    }
  }, [focusedNodeId, fit, diagramWidth, diagramHeight])

  // Complete pending search-to-node zoom once layout updates
  useEffect(() => {
    const targetId = pendingZoomNodeIdRef.current
    if (!targetId || !layout) return
    const ln = layout.allNodes.get(targetId)
    if (ln) {
      pendingZoomNodeIdRef.current = null
      panToNode(ln)
    }
  }, [layout, panToNode])

  const zoomAt = useCallback((factor: number, x: number, y: number) => {
    const prevScale = scaleRef.current
    const nextScale = Math.min(6, Math.max(0.08, prevScale * factor))
    const ratio = nextScale / prevScale
    scaleRef.current = nextScale
    setScale(nextScale)
    setTx(prevTx => x - (x - prevTx) * ratio)
    setTy(prevTy => y - (y - prevTy) * ratio)
  }, [])

  useEffect(() => {
    const el = stage.current
    if (!el || spatial) return
    const fn = (e: WheelEvent) => {
      e.preventDefault()
      let delta = e.deltaY
      if (e.deltaMode === 1) delta *= 16
      else if (e.deltaMode === 2) delta *= 400
      const clampedDelta = Math.max(-180, Math.min(180, delta))
      const intensity = e.ctrlKey ? 0.008 : 0.0015
      const factor = Math.max(0.82, Math.min(1.22, Math.exp(-clampedDelta * intensity)))
      const bounds = el.getBoundingClientRect()
      zoomAt(factor, e.clientX - bounds.left, e.clientY - bounds.top)
    }
    el.addEventListener('wheel', fn, { passive: false })
    return () => el.removeEventListener('wheel', fn)
  }, [zoomAt, loading, err, spatial])

  const zoomFromCenter = (factor: number) => {
    const el = stage.current
    if (el) zoomAt(factor, el.clientWidth / 2, el.clientHeight / 2)
  }

  const onDown = (e: React.PointerEvent) => {
    if (spatial) return
    if (e.button !== 0 || !e.isPrimary || (e.target as Element).closest('button')) return
    skipClick.current = false
    if ((e.target as Element).closest('[data-node-id]')) return
    drag.current = {
      pointerId: e.pointerId,
      x: e.clientX,
      y: e.clientY,
      tx: txRef.current,
      ty: tyRef.current,
      moved: false,
    }
  }

  const onMove = (e: React.PointerEvent) => {
    const start = drag.current
    if (!start || start.pointerId !== e.pointerId) return
    const dx = e.clientX - start.x
    const dy = e.clientY - start.y
    if (!start.moved) {
      if (Math.hypot(dx, dy) < 5) return
      e.currentTarget.setPointerCapture(e.pointerId)
      start.moved = true
      skipClick.current = true
    }

    setTx(start.tx + dx)
    setTy(start.ty + dy)
  }

  const endDrag = (e: React.PointerEvent) => {
    if (drag.current?.pointerId === e.pointerId) {
      drag.current = null
    }
  }

  const toggleNode = (nodeId: string, expanded: boolean) => {
    setExpandedIds(ids => {
      const next = new Set(ids)
      if (expanded) next.delete(nodeId)
      else next.add(nodeId)
      return next
    })
    setCollapsedIds(ids => {
      const next = new Set(ids)
      if (expanded) next.add(nodeId)
      else next.delete(nodeId)
      return next
    })
  }

  const activateNode = (element: EventTarget) => {
    const target = (element as Element).closest('[data-node-id]')
    const nodeId = target?.getAttribute('data-node-id')
    if (!target || !nodeId) return

    const node = layout?.allNodes.get(nodeId)

    setSelectedNodeId(nodeId)

    if (node?.is_expandable) toggleNode(nodeId, node.isExpanded)
  }

  // Preset switch handler
  const handleSelectPreset = (p: DetailPreset) => {
    setPreset(p)
    setExpandedIds(new Set())
    setCollapsedIds(new Set())
  }

  // Layer switchers (keeping Focus Mode, Selection, and Expansions synchronized!)
  const handleSelectTextLayer = (newLayer: number) => {
    if (!spec) {
      setSelectedLayer(newLayer)
      return
    }
    const oldLayer = selectedLayer
    const nextTree = buildSemanticTree(spec, tensors, newLayer, selectedVisionLayer)

    if (focusedNodeId) {
      const remappedFocus = remapLayerNodeId(focusedNodeId, oldLayer, newLayer, spec)
      setFocusedNodeId(treeContainsId(nextTree, remappedFocus) ? remappedFocus : null)
    }
    if (selectedNodeId) {
      const remappedSel = remapLayerNodeId(selectedNodeId, oldLayer, newLayer, spec)
      setSelectedNodeId(treeContainsId(nextTree, remappedSel) ? remappedSel : null)
    }
    setExpandedIds(prev => new Set(Array.from(prev).map(id => remapLayerNodeId(id, oldLayer, newLayer, spec))))
    setCollapsedIds(prev => new Set(Array.from(prev).map(id => remapLayerNodeId(id, oldLayer, newLayer, spec))))
    setSelectedLayer(newLayer)
  }

  const handleSelectVisionLayer = (newVLayer: number) => {
    if (!spec) {
      setSelectedVisionLayer(newVLayer)
      return
    }
    const oldVLayer = selectedVisionLayer
    const nextTree = buildSemanticTree(spec, tensors, selectedLayer, newVLayer)

    if (focusedNodeId) {
      const remappedFocus = remapVisionLayerNodeId(focusedNodeId, oldVLayer, newVLayer)
      setFocusedNodeId(treeContainsId(nextTree, remappedFocus) ? remappedFocus : null)
    }
    if (selectedNodeId) {
      const remappedSel = remapVisionLayerNodeId(selectedNodeId, oldVLayer, newVLayer)
      setSelectedNodeId(treeContainsId(nextTree, remappedSel) ? remappedSel : null)
    }
    setExpandedIds(prev => new Set(Array.from(prev).map(id => remapVisionLayerNodeId(id, oldVLayer, newVLayer))))
    setCollapsedIds(prev => new Set(Array.from(prev).map(id => remapVisionLayerNodeId(id, oldVLayer, newVLayer))))
    setSelectedVisionLayer(newVLayer)
  }

  // Reset to default overview
  const handleResetDetail = () => {
    setPreset(1)
    setExpandedIds(new Set())
    setCollapsedIds(new Set())
    setActiveStage('all')
    setFocusedNodeId(null)
    setSelectedNodeId(null)
    if (spatial) setReset3dTrigger(n => n + 1)
    else fit()
  }

  // Index FULL semantic tree for in-diagram search (including collapsed children, MoE, MLA, Vision, Projector, Cross-Attn)
  const fullTreeEntries = useMemo(() => {
    if (!semanticTree) return []
    const entries = collectSemanticTreeEntries(semanticTree)
    const dedup = new Map<string, SearchTreeEntry>()
    for (const entry of entries) {
      if (!dedup.has(entry.node.id)) {
        dedup.set(entry.node.id, entry)
      }
    }
    return Array.from(dedup.values())
  }, [semanticTree])

  const searchMatches = useMemo(() => {
    const q = searchQuery.toLowerCase().trim()
    if (!q || fullTreeEntries.length === 0) return []
    const matches: SearchTreeEntry[] = []
    for (const entry of fullTreeEntries) {
      const n = entry.node
      if (
        n.label.toLowerCase().includes(q) ||
        n.id.toLowerCase().includes(q) ||
        n.kind.toLowerCase().includes(q) ||
        (n.badge && n.badge.toLowerCase().includes(q)) ||
        (n.sublabel && n.sublabel.toLowerCase().includes(q)) ||
        (n.evidence && n.evidence.toLowerCase().includes(q))
      ) {
        matches.push(entry)
      }
    }
    return matches.slice(0, 10)
  }, [fullTreeEntries, searchQuery])

  // Zoom to matched component, auto-expanding all ancestors & upgrading preset if needed
  const handleZoomToNode = (entry: SearchTreeEntry) => {
    const { node, ancestors } = entry

    setExpandedIds(prev => {
      const next = new Set(prev)
      for (const anc of ancestors) next.add(anc)
      return next
    })
    setCollapsedIds(prev => {
      const next = new Set(prev)
      for (const anc of ancestors) next.delete(anc)
      next.delete(node.id)
      return next
    })

    if (node.default_detail_level > preset) {
      setPreset(node.default_detail_level)
    }

    if (activeStage !== 'all' && node.component && node.component !== activeStage && node.component !== 'head') {
      setActiveStage('all')
    }

    setSelectedNodeId(node.id)
    setShowSearchDropdown(false)
    setSearchQuery('')
    setSearchHighlightIdx(-1)

    if (spatial) {
      setFocus3dTrigger(n => n + 1)
      return
    }
    const alreadyLaidOut = layout?.allNodes.get(node.id)
    if (alreadyLaidOut && node.default_detail_level <= preset && ancestors.every(a => layout?.allNodes.get(a)?.isExpanded !== false)) {
      panToNode(alreadyLaidOut)
    } else {
      pendingZoomNodeIdRef.current = node.id
    }
  }

  // Export active workspace SVG/PNG directly without redundant network fetch or layout recomputation
  const handleExportWorkspace = async (format: 'svg' | 'png') => {
    setShowExportMenu(false)
    if (!layout || !spec) return
    const safeName = sanitizeExportFilename(model)
    const suffix = spatial ? 'workspace-3d' : 'workspace'
    try {
      if (format === 'svg') {
        const exportSvg = renderSemanticDiagram(layout, spec, workspaceState, {
          interactive: false,
          camera: spatial ? DEFAULT_CAMERA : undefined,
        })
        triggerDownload(exportSvg, `${safeName}-${suffix}.svg`)
        return
      }
      if (spatial && capture3dPngRef.current) {
        const liveBlob = await capture3dPngRef.current()
        if (liveBlob) {
          triggerDownload(liveBlob, `${safeName}-${suffix}.png`)
          return
        }
      }
      const exportSvg = renderSemanticDiagram(layout, spec, workspaceState, {
        interactive: false,
        camera: spatial ? DEFAULT_CAMERA : undefined,
      })
      const blob = await svgToPngBlob(exportSvg, 2)
      triggerDownload(blob, `${safeName}-${suffix}.png`)
    } catch {
      showShareToast('Export failed on this browser — try SVG vector export.', true, 3000)
    }
  }

  const handlePresetDownload = async (mode: 'preset1' | 'preset2' | 'preset3', format: 'svg' | 'png') => {
    setShowExportMenu(false)
    try {
      await downloadArchitectureDiagram(model, mode, format, workspaceState)
    } catch {
      showShareToast('Export failed — please retry or use SVG export.', true, 3000)
    }
  }

  // 1-Click Share: syncs view state into URL query params and awaits clipboard copy
  const handleShareView = async () => {
    try {
      const params = new URLSearchParams(window.location.search)
      params.set('model', model)
      params.set('preset', String(preset))
      if (spatial) params.set('view', '3d')
      else params.delete('view')
      params.set('layer', String(selectedLayer))
      if (selectedVisionLayer > 0) params.set('vlayer', String(selectedVisionLayer))
      else params.delete('vlayer')
      if (activeStage !== 'all') params.set('stage', activeStage)
      else params.delete('stage')
      if (selectedNodeId) params.set('node', selectedNodeId)
      else params.delete('node')
      if (focusedNodeId) params.set('focus', focusedNodeId)
      else params.delete('focus')
      if (expandedIds.size > 0) params.set('expanded', Array.from(expandedIds).join(','))
      else params.delete('expanded')
      if (collapsedIds.size > 0) params.set('collapsed', Array.from(collapsedIds).join(','))
      else params.delete('collapsed')

      const newUrl = window.location.pathname + '?' + params.toString()
      window.history.replaceState(null, '', newUrl)

      let copied = false
      if (navigator.clipboard?.writeText) {
        try {
          await navigator.clipboard.writeText(window.location.href)
          copied = true
        } catch {
          copied = false
        }
      }
      if (!copied && typeof document.execCommand === 'function') {
        const ta = document.createElement('textarea')
        ta.value = window.location.href
        ta.style.position = 'fixed'
        ta.style.opacity = '0'
        document.body.appendChild(ta)
        ta.select()
        try {
          copied = document.execCommand('copy')
        } catch {
          copied = false
        }
        document.body.removeChild(ta)
      }

      showShareToast(
        copied
          ? 'Link copied to clipboard with exact view state.'
          : 'URL updated in address bar (clipboard blocked by browser).',
        !copied,
        2800
      )
    } catch {
      showShareToast('Could not update share URL.', true, 2800)
    }
  }

  const isCustomExpanded = expandedIds.size > 0 || collapsedIds.size > 0

  if (err) {
    return (
      <main className="error" role="alert">
        <h2>Architecture Unavailable</h2>
        <p>{err}</p>
        <p>The configuration for {model} could not be parsed.</p>
        <button type="button" onClick={() => window.location.reload()}>Retry</button>
      </main>
    )
  }

  if (loading || !spec) {
    return (
      <main className="loading" role="status">
        <div className="spinner" />
        <p>Generating interactive architecture diagram…</p>
      </main>
    )
  }

  const verificationStatus =
    spec.verification?.status ??
    (spec.param_source === 'safetensors'
      ? 'verified'
      : spec.param_source === 'partial'
        ? 'partial'
        : 'unverified')

  const badgeInfo =
    verificationStatus === 'verified'
      ? { cls: 'is-verified', label: 'SafeTensors Verified' }
      : verificationStatus === 'mismatch'
        ? { cls: 'is-mismatch', label: 'Mismatch Warning' }
        : verificationStatus === 'partial'
          ? {
              cls: 'is-partial',
              label: inventoryCoverage
                ? `Partial Shards (${inventoryCoverage.shardsInspected}/${inventoryCoverage.shardsInspected + inventoryCoverage.shardsNotInspected})`
                : 'Partial Shards',
            }
          : { cls: 'is-config', label: 'Config Estimate' }

  const isPureVision = spec.modality === 'vision'
  const isVlm = spec.modality === 'vlm'
  const visionLayersCount = spec.vision?.num_layers ?? (isPureVision ? spec.num_layers : 0)
  const textLayersCount = isPureVision ? 0 : spec.num_layers

  const rows: [string, string, string?][] = [
    ['Modality', formatModalityLabel(spec.modality)],
    ['Model ID', model],
    ['Architecture', spec.architecture],
    ['Model Type', spec.model_type],
    [
      spec.delta && spec.param_source !== 'safetensors' ? 'Core estimate' : 'Total Parameters',
      spec.verified_params != null
        ? spec.param_source === 'partial' || (inventoryCoverage?.shardsNotInspected ?? 0) > 0
          ? `~${fmtParams(spec.total_params)} est. (${fmtParams(spec.verified_params)} verified in partial shards)`
          : `${fmtParams(spec.verified_params)} (verified)`
        : `~${fmtParams(spec.total_params)} (est.)`,
    ],
    [spec.delta ? 'Active estimate' : 'Active Parameters', fmtParams(spec.active_params)],
  ]

  if (spec.vision) {
    const v = spec.vision
    rows.push(
      ['Vision Hidden', fmtNum(v.hidden_size)],
      [
        'Vision Layers',
        v.num_global_layers > 0
          ? `${fmtNum(v.num_layers)} local + ${fmtNum(v.num_global_layers)} global`
          : fmtNum(v.num_layers),
      ],
      ['Vision Heads', fmtNum(v.attention.num_heads)],
      ['Patch Size', v.patch_size != null ? `${v.patch_size}px (${v.patch_embed_kind})` : '—'],
      ['Image Size', formatImageSize(v.image_size)],
      ['Vision Tokens', v.num_vision_tokens != null ? fmtNum(v.num_vision_tokens) : 'Dynamic'],
      [
        'Vision Attention',
        v.attention.attention_mode === 'windowed_plus_full'
          ? 'Bidirectional (Windowed + Full)'
          : 'Bidirectional (Non-Causal)',
      ]
    )
  }

  if (spec.projector && spec.projector.kind !== 'none') {
    const p = spec.projector
    rows.push(
      [
        'Projector / Merge',
        `${p.kind} (${p.in_dim} → ${p.out_dim}${p.spatial_merge_size > 1 ? `, ${p.spatial_merge_size}×${p.spatial_merge_size}` : ''})`,
      ],
      ['Tokens / Image', p.tokens_per_image != null ? fmtNum(p.tokens_per_image) : 'Dynamic'],
      [
        'Fusion Strategy',
        spec.fusion?.strategy === 'cross_attention'
          ? `Cross-Attention (${spec.fusion.cross_attention_layers.length} layers)`
          : 'Token Concatenation',
      ]
    )
  }

  if (!isPureVision) {
    const delta = deltaAt(spec, selectedLayer)
    if (spec.delta) {
      rows.push(['Layer schedule', spec.hybrid_note ?? 'Hybrid'])
      if (spec.delta.streams) rows.push(['Residual streams', String(spec.delta.streams), 'Grouped in the diagram'])
      if (spec.delta.pleLayers.length) rows.push(['N-gram embedding layers', spec.delta.pleLayers.join(', ')])
      if (delta) rows.push(['Convolution kernel', String(delta.kernel)], ['State per head', `${delta.keyDim} × ${delta.valueDim}`])
      else if (spec.delta.indexBudget) rows.push(['Index budget', fmtNum(spec.delta.indexBudget)])
      rows.push(['Estimate scope', 'Core model', 'Excludes auxiliary prediction, n-gram tables, indexer and hyper-connection overhead.'])
    }
    rows.push(
      [isVlm ? 'Text Layers' : 'Layers', fmtNum(spec.num_layers)],
      ['Hidden Dimension', fmtNum(spec.hidden_size)],
      ['Head Dimension', fmtNum(delta?.valueDim ?? spec.attention?.head_dim)],
      ['Attention Kind', delta ? 'Gated DeltaNet' : spec.delta?.indexBudget ? 'Indexed GQA' : spec.attention?.kind || '—'],
      [delta ? 'Value heads' : 'Attention Heads', fmtNum(delta?.valueHeads ?? spec.attention?.num_heads)],
      [delta ? 'Key heads' : 'KV Heads / Groups', fmtNum(delta?.keyHeads ?? spec.attention?.num_kv_heads)],
      [spec.moe ? 'Expert intermediate' : 'FFN Intermediate', fmtNum(spec.moe?.moe_intermediate_size ?? spec.intermediate_size)],
      ['Normalization', `${spec.norm_type || '—'} (${spec.norm_mode})`],
      ['Position Encoding', delta ? 'Causal convolution' : spec.fusion?.mrope_section ? 'M-RoPE' : spec.rope_layers ? (usesRope(spec, selectedLayer) ? 'RoPE' : 'NoPE') : spec.positional || '—'],
      ['Tied Embeddings', spec.tied_embeddings ? 'Yes (shared with embed_tokens)' : 'No (separate lm_head)'],
      ['KV Cache / Token', formatBytes(spec.kv_cache_per_token_bytes), spec.kv_cache_note || undefined],
      ['Context Length', spec.context_length ? `${fmtNum(spec.context_length)} tokens` : '—'],
      ['Vocabulary Size', fmtNum(spec.vocab_size)]
    )
  }

  const focusCrumbLayerLabel = focusedNodeId?.startsWith('vision_') || focusedNode?.component === 'vision'
    ? `Vision Layer ${selectedVisionLayer}`
    : focusedNode?.component === 'projector'
      ? 'Multimodal Projector'
      : isVlm
        ? `Text Layer ${selectedLayer}`
        : `Layer ${selectedLayer}`

  const compareHasVisionOrVlm =
    spec.modality !== 'llm' || (compareSpec != null && compareSpec.modality !== 'llm')
  const compareIncompatible =
    compareSpec != null &&
    ((spec.modality === 'llm' && compareSpec.modality === 'vision') ||
      (spec.modality === 'vision' && compareSpec.modality === 'llm'))

  const selectCompareSuggestion = (modelId: string) => {
    setCompareModel(modelId)
    setCompareSpec(null)
    setCompareError(null)
    setCompareLoading(false)
    setShowCompareSuggestions(false)
    setCompareHighlightIdx(-1)
  }

  return (
    <div
      className="interactive-diagram-workspace"
      onKeyDown={event => {
        if (event.key !== '?' || event.defaultPrevented || event.repeat || event.nativeEvent.isComposing ||
          event.ctrlKey || event.metaKey || event.altKey || showInference || showCompareModal) return
        const target = event.target
        if (!(target instanceof Element) || target.closest('input, textarea, select, [role="textbox"], [role="combobox"], dialog') ||
          (target instanceof HTMLElement && target.isContentEditable)) return
        event.preventDefault()
        openShortcuts(target)
      }}
    >
      <dialog
        ref={shortcutDialogRef}
        className="keyboard-shortcuts"
        aria-labelledby="keyboard-shortcuts-heading"
        onClose={restoreShortcutFocus}
        onCancel={event => {
          event.preventDefault()
          closeShortcuts()
        }}
      >
        <div className="keyboard-shortcuts-header">
          <h2 id="keyboard-shortcuts-heading">Keyboard shortcuts</h2>
          <button
            ref={shortcutCloseRef}
            type="button"
            className="toolbar-btn"
            onClick={closeShortcuts}
          >
            Close
          </button>
        </div>
        <dl>
          <dt><kbd>?</kbd></dt><dd>Show shortcuts while focused in the workspace</dd>
          <dt><kbd>Enter</kbd> or <kbd>Space</kbd></dt><dd>Inspect a focused node in 2D</dd>
          <dt><kbd>R</kbd></dt><dd>Reset the camera when the 3D canvas is focused</dd>
          <dt><kbd>Space</kbd></dt><dd>Play or pause the Full Tour when not on a control</dd>
          <dt><kbd>←</kbd> / <kbd>→</kbd></dt><dd>Go to the previous or next Full Tour step</dd>
          <dt><kbd>Esc</kbd></dt><dd>Close a dialog or dismiss Compare suggestions</dd>
        </dl>
      </dialog>
      {showInference && (
        <Suspense fallback={<span role="status" className="inference-loading">Loading model tour…</span>}>
          <InferenceWalkthrough
            onClose={() => setShowInference(false)}
            spec={spec}
            tree={semanticTree}
            layout={layout}
            preset={preset}
            selectedLayer={selectedLayer}
            selectedVisionLayer={selectedVisionLayer}
            prompt={flowPrompt}
            onPromptChange={setFlowPrompt}
            imagePreset={imagePreset}
            onImagePresetChange={setImagePreset}
          />
        </Suspense>
      )}
      {/* Top Toolbar */}
      <div className="diagram-workspace-toolbar" role="toolbar" aria-label="Diagram Controls">
        {/* Left: View Switch, Tour, Detail Modes, Stage/Layer Pickers, Search */}
        <div className="toolbar-left-group">
          <div className="slider-pills diagram-view-switch" role="group" aria-label="Diagram view">
            <button type="button" aria-pressed={!spatial} onClick={() => setSpatial(false)}>2D</button>
            <button type="button" aria-pressed={spatial} onClick={() => setSpatial(true)}>3D</button>
          </div>
          <div className="detail-slider-control">
            <div className="slider-pills" role="radiogroup" aria-label="Detail Preset">
              {([1, 2, 3] as DetailPreset[]).map(p => (
                <button
                  key={p}
                  type="button"
                  role="radio"
                  aria-checked={preset === p && !isCustomExpanded}
                  className={`slider-pill-btn ${preset === p ? 'is-active' : ''}`}
                  onClick={() => handleSelectPreset(p)}
                  title={DETAIL_MODE_META[p].summary}
                >
                  {DETAIL_MODE_META[p].label}
                </button>
              ))}
            </div>
            {isCustomExpanded && <span className="custom-indicator-tag">Custom</span>}
          </div>

          {(isCustomExpanded || focusedNodeId || activeStage !== 'all') && (
            <button
              type="button"
              className="toolbar-btn btn-reset-detail"
              onClick={handleResetDetail}
              title="Reset all sections to base preset"
            >
              <ResetIcon size={13} /> Reset
            </button>
          )}

          {/* VLM Stage Filter */}
          {isVlm && (
            <div className="stage-picker" role="group" aria-label="VLM Stage Filter">
              {([
                ['all', 'All'],
                ['vision', 'Vision'],
                ['projector', 'Projector'],
                ['text', 'Text'],
              ] as const).map(([stg, lbl]) => (
                <button
                  key={stg}
                  type="button"
                  className={`stage-pill-btn ${activeStage === stg ? 'is-active' : ''}`}
                  onClick={() => setActiveStage(stg)}
                >
                  {lbl}
                </button>
              ))}
            </div>
          )}

          {/* Vision Layer Selector (for Vision & VLM) */}
          {(isPureVision || isVlm) && visionLayersCount > 1 && (
            <div className="layer-picker">
              <label htmlFor="diagram-vision-layer-select" className="ui-visually-hidden">Vision Layer:</label>
              <select
                id="diagram-vision-layer-select"
                value={selectedVisionLayer}
                onChange={e => handleSelectVisionLayer(Number(e.target.value))}
              >
                {Array.from({ length: visionLayersCount }, (_, i) => {
                  const fullIdx = spec.vision?.attention.fullatt_block_indexes
                  const tag = fullIdx
                    ? fullIdx.includes(i)
                      ? ' (Full Attn)'
                      : ' (Windowed)'
                    : ''
                  return (
                    <option key={i} value={i}>
                      Vision {i}{tag}
                    </option>
                  )
                })}
              </select>
            </div>
          )}

          {/* Text / Decoder Layer Selector (for LLM & VLM) */}
          {!isPureVision && textLayersCount > 1 && (
            <div className="layer-picker">
              <label htmlFor="diagram-layer-select" className={isVlm ? 'ui-visually-hidden' : undefined}>{isVlm ? 'Text Layer:' : 'Layer:'}</label>
              <select
                id="diagram-layer-select"
                value={selectedLayer}
                onChange={e => handleSelectTextLayer(Number(e.target.value))}
              >
                {Array.from({ length: textLayersCount }, (_, i) => {
                  const tags: string[] = []
                  if (spec.fusion?.cross_attention_layers?.includes(i)) tags.push('Cross-Attn')
                  const lt = spec.layer_types?.[i]
                  if (deltaAt(spec, i)) tags.push('DeltaNet')
                  else if (spec.delta?.indexBudget && lt === 'full_attention') tags.push('Indexed GQA')
                  else if (spec.rope_layers) tags.push(usesRope(spec, i) ? 'RoPE' : 'NoPE')
                  else if (lt === 'full_attention') tags.push('Full Attn')
                  else if (lt === 'sliding_attention') tags.push('Sliding')
                  if (spec.moe && !isLayerMoe(spec, i)) tags.push('Dense')
                  const suffix = tags.length > 0 ? ` (${tags.join(', ')})` : ''
                  return (
                    <option key={i} value={i}>
                      {isVlm ? `Text ${i}` : `Layer ${i}`}{suffix}
                    </option>
                  )
                })}
              </select>
            </div>
          )}

          {/* In-Diagram Component Search (indexes FULL semantic tree) */}
          <div className="component-search-wrap" ref={searchRef}>
            <span className="component-search-icon" aria-hidden="true">
              <SearchIcon size={13} />
            </span>
            <input
              type="text"
              className="component-search-input"
              aria-label="Search architecture components"
              aria-expanded={showSearchDropdown && searchMatches.length > 0}
              aria-autocomplete="list"
              placeholder="Search (q_proj, silu, norm, moe, patch)…"
              value={searchQuery}
              onChange={e => {
                setSearchQuery(e.target.value)
                setSearchHighlightIdx(-1)
                setShowSearchDropdown(true)
              }}
              onFocus={() => setShowSearchDropdown(true)}
              onKeyDown={e => {
                if (e.key === 'Escape') {
                  setShowSearchDropdown(false)
                  setSearchHighlightIdx(-1)
                  return
                }
                if (e.key === 'ArrowDown' && searchMatches.length > 0) {
                  e.preventDefault()
                  setShowSearchDropdown(true)
                  setSearchHighlightIdx(prev => Math.min(prev + 1, searchMatches.length - 1))
                  return
                }
                if (e.key === 'ArrowUp' && searchMatches.length > 0) {
                  e.preventDefault()
                  setSearchHighlightIdx(prev => Math.max(prev - 1, 0))
                  return
                }
                if (e.key === 'Enter' && searchMatches.length > 0) {
                  e.preventDefault()
                  const target = searchMatches[Math.max(0, searchHighlightIdx)]
                  if (target) handleZoomToNode(target)
                }
              }}
            />
            {showSearchDropdown && searchMatches.length > 0 && (
              <div className="component-search-dropdown" role="listbox" aria-label="Component search results">
                {searchMatches.map((entry, idx) => (
                  <button
                    key={entry.node.id}
                    type="button"
                    role="option"
                    aria-selected={idx === searchHighlightIdx}
                    className={`search-match-item ${idx === searchHighlightIdx ? 'is-highlighted' : ''}`}
                    onClick={() => handleZoomToNode(entry)}
                  >
                    <span className="search-match-label" title={entry.node.label}>
                      {entry.node.label}
                    </span>
                    <span className="search-match-badge">{entry.node.badge || entry.node.kind}</span>
                  </button>
                ))}
              </div>
            )}
          </div>
        </div>

        {/* Right: Viewport Controls, Compare, Share & Export Menu */}
        <div className="toolbar-right-group">
          <button
            ref={shortcutButtonRef}
            type="button"
            className="toolbar-btn toolbar-icon-only"
            aria-label="Keyboard shortcuts"
            aria-haspopup="dialog"
            title="Keyboard shortcuts (?)"
            onClick={event => openShortcuts(event.currentTarget)}
          >
            <span aria-hidden="true">?</span>
          </button>
          <button
            type="button"
            className="toolbar-btn btn-compare"
            onClick={event => {
              compareTriggerRef.current = event.currentTarget
              setShowCompareModal(true)
            }}
            title="Compare with another architecture"
          >
            <CompareIcon size={13} /> Compare
          </button>
          <button
            type="button"
            className="toolbar-btn btn-share toolbar-icon-only"
            onClick={handleShareView}
            title={shareToast && !shareToast.isError ? 'Link copied' : 'Copy a shareable link to this view'}
            aria-label={shareToast && !shareToast.isError ? 'Link copied' : 'Share view link'}
          >
            {shareToast && !shareToast.isError ? <CheckIcon size={14} /> : <ShareIcon size={14} />}
          </button>
          <button
            type="button"
            className="toolbar-btn toolbar-icon-only"
            onClick={() => {
              if (spatial) setReset3dTrigger(n => n + 1)
              else fit()
            }}
            title={spatial ? 'Reset 3D camera (R)' : 'Fit to screen'}
            aria-label={spatial ? 'Reset 3D camera' : 'Fit to screen'}
          >
            <FitIcon size={14} />
          </button>
          {!spatial && (
            <div className="toolbar-zoom-group" role="group" aria-label="Zoom">
              <button
                type="button"
                className="toolbar-btn"
                onClick={() => zoomFromCenter(1 / 1.2)}
                title="Zoom Out"
                aria-label="Zoom Out"
              >
                {'\u2212'}
              </button>
              <button
                type="button"
                className="toolbar-btn"
                onClick={() => zoomFromCenter(1.2)}
                title="Zoom In"
                aria-label="Zoom In"
              >
                +
              </button>
            </div>
          )}

          {/* Export Menu */}
          <div className="toolbar-export-stack">
            <div className="export-dropdown-wrap" ref={exportRef}>
              <button
                type="button"
                className="toolbar-btn btn-export-main"
                onClick={() => setShowExportMenu(prev => !prev)}
                aria-expanded={showExportMenu}
              >
                {spatial ? 'Export 3D' : 'Export 2D'} <ChevronDownIcon size={12} />
              </button>

            {showExportMenu && (
              <div className="export-menu-dropdown" role="menu">
                <div className="export-menu-section-title">Current Active View</div>
                <button
                  type="button"
                  role="menuitem"
                  onClick={() => handleExportWorkspace('svg')}
                >
                  <b>{spatial ? 'Export 3D SVG' : 'Export 2D SVG'} (Current)</b>
                  <small>Exact current arrangement · SVG vector</small>
                </button>
                <button
                  type="button"
                  role="menuitem"
                  onClick={() => handleExportWorkspace('png')}
                >
                  <b>{spatial ? 'Export 3D PNG' : 'Export 2D PNG'} (Current)</b>
                  <small>Exact current arrangement · PNG</small>
                </button>

                <div className="export-menu-divider" />
                <div className="export-menu-section-title">2D Publication Presets</div>
                <button
                  type="button"
                  role="menuitem"
                  onClick={() => handlePresetDownload('preset1', 'svg')}
                >
                  <b>Preset 1 · Overview</b>
                  <small>2D SVG vector</small>
                </button>
                <button
                  type="button"
                  role="menuitem"
                  onClick={() => handlePresetDownload('preset1', 'png')}
                >
                  <b>Preset 1 · Overview</b>
                  <small>2D PNG (High-res)</small>
                </button>

                <button
                  type="button"
                  role="menuitem"
                  onClick={() => handlePresetDownload('preset2', 'svg')}
                >
                  <b>Preset 2 · Modules</b>
                  <small>2D SVG vector</small>
                </button>
                <button
                  type="button"
                  role="menuitem"
                  onClick={() => handlePresetDownload('preset2', 'png')}
                >
                  <b>Preset 2 · Modules</b>
                  <small>2D PNG (High-res)</small>
                </button>

                <button
                  type="button"
                  role="menuitem"
                  onClick={() => handlePresetDownload('preset3', 'svg')}
                >
                  <b>Preset 3 · Deep Detail</b>
                  <small>2D SVG vector</small>
                </button>
                <button
                  type="button"
                  role="menuitem"
                  onClick={() => handlePresetDownload('preset3', 'png')}
                >
                  <b>Preset 3 · Deep Detail</b>
                  <small>2D PNG (High-res)</small>
                </button>
              </div>
            )}
            </div>
          </div>
        </div>
      </div>

      {/* Focus Mode Breadcrumb Bar (if focused) */}
      {focusedNodeId && (
        <div className="focus-mode-banner">
          <div className="focus-breadcrumb">
            <span className="crumb-root">Model</span>
            <span className="crumb-sep">/</span>
            <span className="crumb-layer">{focusCrumbLayerLabel}</span>
            <span className="crumb-sep">/</span>
            <span className="crumb-active">{focusedNode?.label || 'Component'}</span>
          </div>
          <button
            type="button"
            className="btn-exit-focus"
            onClick={() => setFocusedNodeId(null)}
          >
            <ArrowLeftIcon size={12} /> Return to Full Model Architecture
          </button>
        </div>
      )}

      {/* Main Stage & Canvas */}
      <div className="diagram-canvas-row">
        <div
          className={`stage interactive-stage${spatial ? ' is-spatial' : ''}`}
          role={spatial ? 'region' : undefined}
          aria-label={spatial ? '3D architecture canvas' : undefined}
          tabIndex={spatial ? 0 : undefined}
          ref={stage}
          onPointerDown={onDown}
          onPointerMove={onMove}
          onPointerUp={endDrag}
          onPointerCancel={endDrag}
          onLostPointerCapture={endDrag}
          onClick={e => {
            if (spatial) return
            if (!skipClick.current || e.detail === 0) activateNode(e.target)
            skipClick.current = false
          }}
          onKeyDown={e => {
            const tag = (e.target as HTMLElement)?.tagName
            if (tag === 'INPUT' || tag === 'TEXTAREA' || tag === 'SELECT') return
            if (spatial) {
              if (e.key === 'r' || e.key === 'R') {
                e.preventDefault()
                setReset3dTrigger(n => n + 1)
              }
              return
            }
            if ((e.key === 'Enter' || e.key === ' ') && (e.target as Element).hasAttribute('data-node-id')) {
              e.preventDefault()
              keyboardNode.current = (e.target as SVGElement).dataset.nodeId ?? null
              activateNode(e.target)
            }
          }}
        >
          {spatial && layout && spec ? (
            <div className="scene3d-host">
              <Suspense
                fallback={
                  <div className="loading" role="status">
                    <div className="spinner" />
                    <p>Loading 3D WebGL tensor scene…</p>
                  </div>
                }
              >
                <Scene3DCanvas
                  layout={layout}
                  spec={spec}
                  preset={preset}
                  selectedLayer={selectedLayer}
                  selectedVisionLayer={selectedVisionLayer}
                  selectedNodeId={selectedNodeId}
                  onSelectNode={id => {
                    setSelectedNodeId(id)
                    if (id) {
                      const matchedIdx = findFlowStageIndexForNode(flowTimeline, id)
                      if (matchedIdx >= 0) setActiveStageIndex(matchedIdx)
                    }
                  }}
                  flowTimeline={flowTimeline}
                  flowTokens={flowTokens}
                  visionGrid={visionGrid}
                  activeStageIndex={activeStageIndex}
                  isPlaying={false}
                  followCamera={false}
                  playbackSpeed={1}
                  resetTrigger={reset3dTrigger}
                  focusTrigger={focus3dTrigger}
                  stageFilter={activeStage}
                  onRegisterCapturePng={handleRegisterCapturePng}
                  mode="explore"
                />
              </Suspense>
            </div>
          ) : (
            <div
              className="svg-viewport-wrapper"
              style={{
                transform: `translate(${tx}px, ${ty}px) scale(${scale})`,
                transformOrigin: 'top left',
              }}
              dangerouslySetInnerHTML={{ __html: svgString }}
            />
          )}

          {/* Prominent floating canvas CTA matching mockup style */}
          <button
            type="button"
            className="stage-live-cta"
            onPointerDown={e => e.stopPropagation()}
            onClick={e => {
              e.stopPropagation()
              tourTriggerRef.current = e.currentTarget
              setShowInference(true)
            }}
            title="Watch an animated step-by-step live explanation of this model"
          >
            <svg className="stage-live-icon" width="14" height="14" viewBox="0 0 12 12" aria-hidden="true">
              <path d="M2.5 1.5v9L10.5 6z" fill="currentColor" />
            </svg>
            <span>Watch Live Explanation</span>
          </button>
        </div>

        {/* Always-Visible Inspector Panel */}
        <aside className="panel contextual-inspector-panel">
          <div className="panel-header">
            <h3>{selectedNode ? selectedNode.label : 'Architecture'}</h3>
          </div>

            <div className="inspector-badges-bar">
              <span className={`modality-pill is-${spec.modality}`}>
                {formatModalityLabel(spec.modality)}
              </span>
              <span className={`verif-badge ${badgeInfo.cls}`} title={inventoryNote || spec.metadata_note || undefined}>
                {badgeInfo.label}
              </span>
            </div>

            {spec.verification?.issues && spec.verification.issues.length > 0 && (
              <ul className="verif-issues" role="alert">
                {spec.verification.issues.map((issue, idx) => (
                  <li key={`${issue.code}-${idx}`}>{issue.message}</li>
                ))}
              </ul>
            )}

            {selectedNode ? (
              <div className="inspector-selected-content">
                <div className="inspector-kind-row">
                  <span className="inspector-badge">{selectedNode.badge || selectedNode.kind.toUpperCase()}</span>
                  {selectedNode.is_expandable && !focusedNodeId && (
                    <button
                      type="button"
                      className="btn-inline-toggle"
                      onClick={() => toggleNode(selectedNode.id, selectedNode.isExpanded)}
                    >
                      {selectedNode.isExpanded ? (
                        <>
                          Collapse <ChevronUpIcon size={11} />
                        </>
                      ) : (
                        <>
                          Expand <ChevronDownIcon size={11} />
                        </>
                      )}
                    </button>
                  )}
                </div>

                {selectedNode.description && (
                  <p className="inspector-desc">{selectedNode.description}</p>
                )}

                <table className="inspector-specs-table">
                  <tbody>
                    {(selectedNode.verified_params != null || selectedNode.params != null) && (
                      <tr>
                        <th>Parameters</th>
                        <td>
                          {selectedNode.verified_params != null
                            ? selectedNode.param_source === 'partial'
                              ? `${fmtParams(selectedNode.verified_params)} (partial)`
                              : `${fmtParams(selectedNode.verified_params)} (verified)`
                            : selectedNode.params === 0 && selectedNode.kind === 'lm_head' && spec.tied_embeddings
                              ? '0 (tied to embed_tokens)'
                              : selectedNode.param_source === 'config_estimate' || selectedNode.estimated_params != null
                                ? `~${fmtParams(selectedNode.params ?? selectedNode.estimated_params)} (config)`
                                : fmtParams(selectedNode.params)}
                        </td>
                      </tr>
                    )}
                    {selectedNode.shape_str && (
                      <tr>
                        <th>Dimensions</th>
                        <td><code>{selectedNode.shape_str}</code></td>
                      </tr>
                    )}
                    {selectedNode.dtype && (
                      <tr>
                        <th>Dtype</th>
                        <td><code>{selectedNode.dtype}</code></td>
                      </tr>
                    )}
                    {selectedNode.is_causal !== undefined && (
                      <tr>
                        <th>Masking</th>
                        <td>{selectedNode.is_causal ? 'Causal (Lower-Triangular)' : 'Bidirectional (No causal mask)'}</td>
                      </tr>
                    )}
                    {selectedNode.evidence && (
                      <tr>
                        <th>Evidence</th>
                        <td className="evidence-cell">
                          {selectedNode.evidence.split('.').map((part, idx, arr) => (
                            <Fragment key={idx}>
                              {part}
                              {idx < arr.length - 1 ? (
                                <>
                                  .<wbr />
                                </>
                              ) : null}
                            </Fragment>
                          ))}
                        </td>
                      </tr>
                    )}
                  </tbody>
                </table>

                {/* Focus Button */}
                {['attention', 'ffn', 'moe', 'vision_attention', 'vision_ffn', 'projector', 'cross_attention'].includes(selectedNode.kind) &&
                  focusedNodeId !== selectedNode.id && (
                    <button
                      type="button"
                      className="btn-focus-section"
                      onClick={() => setFocusedNodeId(selectedNode.id)}
                    >
                      <FocusIcon size={13} /> Focus Section in Isolation
                    </button>
                  )}

                {/* Associated SafeTensors Table */}
                {selectedNode.tensors && selectedNode.tensors.length > 0 && (
                  <div className="inspector-tensors-box">
                    <h4>Associated SafeTensors ({selectedNode.tensors.length})</h4>
                    <div className="tensors-table-scroll">
                      <table>
                        <thead>
                          <tr>
                            <th>Tensor</th>
                            <th>Shape</th>
                            <th>Dtype</th>
                            <th>Params</th>
                          </tr>
                        </thead>
                        <tbody>
                          {selectedNode.tensors.map(t => (
                            <tr key={t.name}>
                              <td title={t.name}><code>{t.name}</code></td>
                              <td>{t.shape ? `[${t.shape.join('×')}]` : '—'}</td>
                              <td>{t.dtype || '—'}</td>
                              <td>{t.numel ? fmtParams(t.numel) : '—'}</td>
                            </tr>
                          ))}
                        </tbody>
                      </table>
                    </div>
                  </div>
                )}
              </div>
            ) : (
              <div className="inspector-model-overview">
                <table>
                  <tbody>
                    {rows.map(([k, v, sub]) => (
                      <tr key={k}>
                        <th>{k}</th>
                        <td>
                          {v ?? '—'}
                          {sub && <span className="inspector-subnote">{sub}</span>}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
                {(inventoryNote || spec.metadata_note) && (
                  <p className="note">{inventoryNote || spec.metadata_note}</p>
                )}
                <p className="note">
                  Click any module directly in the diagram to inspect its internal operations and SafeTensors weights.
                </p>
                <a
                  href={`https://huggingface.co/${model}`}
                  target="_blank"
                  rel="noreferrer"
                  className="hf-external-link"
                >
                  Open on Hugging Face <ExternalLinkIcon size={12} />
                </a>
              </div>
            )}
          </aside>
      </div>

      {/* 1-Click Share Toast Notification */}
      {shareToast && (
        <div className={`share-toast${shareToast.isError ? ' is-error' : ''}`} role="status">
          {!shareToast.isError && <CheckIcon size={13} />} {shareToast.message}
        </div>
      )}

      {/* Side-by-Side Model Architecture Comparison Modal */}
      {showCompareModal && (
        <div className="compare-modal-backdrop" onClick={() => setShowCompareModal(false)}>
          <div className="compare-modal" role="dialog" aria-modal="true" aria-label="Side-by-Side Architecture Comparison" onClick={e => e.stopPropagation()}>
            <div className="compare-modal-header">
              <h3>Side-by-Side Architecture Comparison</h3>
              <button
                type="button"
                className="btn-close-panel"
                onClick={() => setShowCompareModal(false)}
                aria-label="Close Comparison"
              >
                <CloseIcon size={14} />
              </button>
            </div>
            <div className="compare-modal-body">
              <div className="compare-selector-row">
                <label htmlFor="compare-model-input">Compare with Model:</label>
                <div className="compare-input-wrap">
                  <input
                    id="compare-model-input"
                    ref={compareInputRef}
                    type="text"
                    role="combobox"
                    aria-autocomplete="list"
                    aria-expanded={showCompareSuggestions && compareSuggestions.length > 0}
                    aria-controls="compare-model-suggestions"
                    aria-activedescendant={
                      compareHighlightIdx >= 0
                        ? `compare-model-suggestion-${compareHighlightIdx}`
                        : undefined
                    }
                    value={compareModel}
                    onChange={e => {
                      setCompareModel(e.target.value)
                      setCompareSpec(null)
                      setCompareError(null)
                      setCompareLoading(false)
                      setCompareSuggestions([])
                      setCompareSearchError(null)
                      setCompareHighlightIdx(-1)
                      setShowCompareSuggestions(true)
                    }}
                    onFocus={() => {
                      if (!placingCompareFocus.current) setShowCompareSuggestions(true)
                    }}
                    onBlur={() => setShowCompareSuggestions(false)}
                    onKeyDown={e => {
                      if (e.key === 'ArrowDown' && compareSuggestions.length > 0) {
                        e.preventDefault()
                        setCompareHighlightIdx(index =>
                          Math.min(index + 1, compareSuggestions.length - 1)
                        )
                      } else if (e.key === 'ArrowUp' && compareSuggestions.length > 0) {
                        e.preventDefault()
                        setCompareHighlightIdx(index => Math.max(index - 1, -1))
                      } else if (e.key === 'Enter') {
                        e.preventDefault()
                        const selected = compareSuggestions[compareHighlightIdx]
                        if (selected) {
                          selectCompareSuggestion(selected.id)
                        } else {
                          const cleaned = cleanCompareModelId(compareModel)
                          if (cleaned) {
                            setCompareModel(cleaned)
                            setShowCompareSuggestions(false)
                          }
                        }
                      } else if (e.key === 'Escape' && showCompareSuggestions) {
                        e.stopPropagation()
                        setShowCompareSuggestions(false)
                        setCompareHighlightIdx(-1)
                      }
                    }}
                    placeholder="Search Hugging Face or enter org/model"
                  />
                  {showCompareSuggestions && compareSuggestions.length > 0 && (
                    <ul
                      id="compare-model-suggestions"
                      className="compare-suggestions"
                      role="listbox"
                      aria-label="Hugging Face model suggestions"
                    >
                      {compareSuggestions.map((suggestion, index) => (
                        <li key={suggestion.id}>
                          <button
                            id={`compare-model-suggestion-${index}`}
                            type="button"
                            role="option"
                            aria-selected={index === compareHighlightIdx}
                            className={index === compareHighlightIdx ? 'is-highlighted' : ''}
                            onMouseDown={e => e.preventDefault()}
                            onClick={() => selectCompareSuggestion(suggestion.id)}
                          >
                            <strong>{suggestion.id}</strong>
                            <small>
                              {suggestion.author || ''}
                              {suggestion.pipeline_tag ? ` · ${suggestion.pipeline_tag}` : ''}
                            </small>
                          </button>
                        </li>
                      ))}
                    </ul>
                  )}
                  {compareSearchLoading && (
                    <span className="compare-search-status" role="status">Searching Hugging Face…</span>
                  )}
                  {compareSearchError && (
                    <span className="compare-search-error" role="alert">{compareSearchError}</span>
                  )}
                </div>
              </div>

              {compareLoading ? (
                <div style={{ textAlign: 'center', padding: '30px' }}>
                  <div className="spinner" />
                  <p>Loading {cleanCompareModelId(compareModel) || compareModel} architecture…</p>
                </div>
              ) : compareError ? (
                <p className="compare-error" role="alert">{compareError}</p>
              ) : compareSpec ? (
                compareIncompatible ? (
                  <p className="compare-incompatibility-message" role="alert">
                    You cannot compare an LLM with a Pure Vision model. Compare compatible architectures such as LLM vs LLM, LLM vs VLM, or Vision vs Vision instead.
                  </p>
                ) : (
                <table className="compare-table">
                  <thead>
                    <tr>
                      <th>Specification Metric</th>
                      <th className="col-model-a">{model}</th>
                      <th className="col-model-b">{cleanCompareModelId(compareModel) || compareModel}</th>
                    </tr>
                  </thead>
                  <tbody>
                    <tr className="compare-modality-row">
                      <th>Modality</th>
                      <td className="col-model-a">{formatModalityLabel(spec.modality)}</td>
                      <td className="col-model-b">
                        {formatModalityLabel(compareSpec.modality)}
                        {spec.modality !== compareSpec.modality && (
                          <span className="compare-diff-badge">Diff</span>
                        )}
                      </td>
                    </tr>
                    {(() => {
                      const paramValA = spec.verified_params ?? spec.total_params
                      const paramValB = compareSpec.verified_params ?? compareSpec.total_params
                      const bothPureVision = spec.modality === 'vision' && compareSpec.modality === 'vision'
                      const fmtCompareParams = (s: ArchSpec) => {
                        const v = s.verified_params ?? s.total_params
                        if (s.verified_params != null) {
                          return s.param_source === 'partial'
                            ? `~${fmtParams(s.total_params)} (${fmtParams(s.verified_params)} partial)`
                            : `${fmtParams(s.verified_params)} (verified)`
                        }
                        return `~${fmtParams(v)} (est.)`
                      }
                      return (
                        <>
                          <tr>
                            <th>Total Parameters</th>
                            <td className="col-model-a">{fmtCompareParams(spec)}</td>
                            <td className="col-model-b">
                              {fmtCompareParams(compareSpec)}
                              {paramValA !== paramValB && (
                                <span className="compare-diff-badge">Diff</span>
                              )}
                            </td>
                          </tr>
                          {compareHasVisionOrVlm && (
                            <>
                              <tr>
                                <th>Vision Hidden</th>
                                <td className="col-model-a">{spec.vision ? fmtNum(spec.vision.hidden_size) : '—'}</td>
                                <td className="col-model-b">
                                  {compareSpec.vision ? fmtNum(compareSpec.vision.hidden_size) : '—'}
                                  {spec.vision?.hidden_size !== compareSpec.vision?.hidden_size && (
                                    <span className="compare-diff-badge">Diff</span>
                                  )}
                                </td>
                              </tr>
                              <tr>
                                <th>Patch Size</th>
                                <td className="col-model-a">
                                  {spec.vision?.patch_size != null ? `${spec.vision.patch_size}px` : '—'}
                                </td>
                                <td className="col-model-b">
                                  {compareSpec.vision?.patch_size != null ? `${compareSpec.vision.patch_size}px` : '—'}
                                  {spec.vision?.patch_size !== compareSpec.vision?.patch_size && (
                                    <span className="compare-diff-badge">Diff</span>
                                  )}
                                </td>
                              </tr>
                              <tr>
                                <th>Vision Layers</th>
                                <td className="col-model-a">{spec.vision ? fmtNum(spec.vision.num_layers) : '—'}</td>
                                <td className="col-model-b">
                                  {compareSpec.vision ? fmtNum(compareSpec.vision.num_layers) : '—'}
                                  {spec.vision?.num_layers !== compareSpec.vision?.num_layers && (
                                    <span className="compare-diff-badge">Diff</span>
                                  )}
                                </td>
                              </tr>
                              {!bothPureVision && (
                                <tr>
                                  <th>Projector / Merge</th>
                                  <td className="col-model-a">
                                    {spec.projector && spec.projector.kind !== 'none'
                                      ? `${spec.projector.kind} (${spec.projector.spatial_merge_size}×${spec.projector.spatial_merge_size})`
                                      : '—'}
                                  </td>
                                  <td className="col-model-b">
                                    {compareSpec.projector && compareSpec.projector.kind !== 'none'
                                      ? `${compareSpec.projector.kind} (${compareSpec.projector.spatial_merge_size}×${compareSpec.projector.spatial_merge_size})`
                                      : '—'}
                                    {spec.projector?.kind !== compareSpec.projector?.kind && (
                                      <span className="compare-diff-badge">Diff</span>
                                    )}
                                  </td>
                                </tr>
                              )}
                            </>
                          )}
                          {!bothPureVision && (
                            <>
                              <tr>
                                <th>Layers</th>
                                <td className="col-model-a">{fmtNum(spec.num_layers)}</td>
                                <td className="col-model-b">
                                  {fmtNum(compareSpec.num_layers)}
                                  {spec.num_layers !== compareSpec.num_layers && (
                                    <span className="compare-diff-badge">Diff</span>
                                  )}
                                </td>
                              </tr>
                              <tr>
                                <th>Hidden Dimension</th>
                                <td className="col-model-a">{fmtNum(spec.hidden_size)}</td>
                                <td className="col-model-b">
                                  {fmtNum(compareSpec.hidden_size)}
                                  {spec.hidden_size !== compareSpec.hidden_size && (
                                    <span className="compare-diff-badge">Diff</span>
                                  )}
                                </td>
                              </tr>
                            </>
                          )}
                        </>
                      )
                    })()}
                    <tr>
                      <th>Attention Kind</th>
                      <td className="col-model-a">{spec.attention?.kind || '—'}</td>
                      <td className="col-model-b">
                        {compareSpec.attention?.kind || '—'}
                        {spec.attention?.kind !== compareSpec.attention?.kind && (
                          <span className="compare-diff-badge">Diff</span>
                        )}
                      </td>
                    </tr>
                    <tr>
                      <th>Attention Heads</th>
                      <td className="col-model-a">{fmtNum(spec.attention?.num_heads)}</td>
                      <td className="col-model-b">
                        {fmtNum(compareSpec.attention?.num_heads)}
                        {spec.attention?.num_heads !== compareSpec.attention?.num_heads && (
                          <span className="compare-diff-badge">Diff</span>
                        )}
                      </td>
                    </tr>
                    <tr>
                      <th>KV Heads / Groups</th>
                      <td className="col-model-a">{fmtNum(spec.attention?.num_kv_heads)}</td>
                      <td className="col-model-b">
                        {fmtNum(compareSpec.attention?.num_kv_heads)}
                        {spec.attention?.num_kv_heads !== compareSpec.attention?.num_kv_heads && (
                          <span className="compare-diff-badge">Diff</span>
                        )}
                      </td>
                    </tr>
                    <tr>
                      <th>Intermediate Dimension</th>
                      <td className="col-model-a">{fmtNum(spec.intermediate_size)}</td>
                      <td className="col-model-b">
                        {fmtNum(compareSpec.intermediate_size)}
                        {spec.intermediate_size !== compareSpec.intermediate_size && (
                          <span className="compare-diff-badge">Diff</span>
                        )}
                      </td>
                    </tr>
                    <tr>
                      <th>Normalization</th>
                      <td className="col-model-a">{spec.norm_type || '—'}</td>
                      <td className="col-model-b">
                        {compareSpec.norm_type || '—'}
                        {spec.norm_type !== compareSpec.norm_type && (
                          <span className="compare-diff-badge">Diff</span>
                        )}
                      </td>
                    </tr>
                    <tr>
                      <th>Positional Embedding</th>
                      <td className="col-model-a">{spec.positional || '—'}</td>
                      <td className="col-model-b">
                        {compareSpec.positional || '—'}
                        {spec.positional !== compareSpec.positional && (
                          <span className="compare-diff-badge">Diff</span>
                        )}
                      </td>
                    </tr>
                    {!(spec.modality === 'vision' && compareSpec.modality === 'vision') && (
                      <>
                        <tr>
                          <th>KV Cache / Token</th>
                          <td className="col-model-a">{formatBytes(spec.kv_cache_per_token_bytes)}</td>
                          <td className="col-model-b">
                            {formatBytes(compareSpec.kv_cache_per_token_bytes)}
                            {spec.kv_cache_per_token_bytes !== compareSpec.kv_cache_per_token_bytes && (
                              <span className="compare-diff-badge">Diff</span>
                            )}
                          </td>
                        </tr>
                        <tr>
                          <th>Context Window</th>
                          <td className="col-model-a">
                            {spec.context_length ? `${fmtNum(spec.context_length)} tokens` : '—'}
                          </td>
                          <td className="col-model-b">
                            {compareSpec.context_length ? `${fmtNum(compareSpec.context_length)} tokens` : '—'}
                            {spec.context_length !== compareSpec.context_length && (
                              <span className="compare-diff-badge">Diff</span>
                            )}
                          </td>
                        </tr>
                        <tr>
                          <th>Vocab Size</th>
                          <td className="col-model-a">{fmtNum(spec.vocab_size)}</td>
                          <td className="col-model-b">
                            {fmtNum(compareSpec.vocab_size)}
                            {spec.vocab_size !== compareSpec.vocab_size && (
                              <span className="compare-diff-badge">Diff</span>
                            )}
                          </td>
                        </tr>
                      </>
                    )}
                  </tbody>
                </table>
                )
              ) : (
                <p className="compare-help-text">
                  Search Hugging Face, choose a suggestion, or enter a valid org/model ID or model URL.
                </p>
              )}
            </div>
          </div>
        </div>
      )}
    </div>
  )
}
