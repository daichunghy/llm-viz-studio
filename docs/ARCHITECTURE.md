# Core Architecture (`config.json` Parsing, Verification & Backend Parity)

This document describes the core pipeline that converts a Hugging Face repository ID or raw `config.json` + SafeTensors header inventory into an `ArchSpec`, verified `ArchGraph`, and consistent frontend/backend outputs.

---

## 1. End-to-End Data Flow

```text
User Input (HF URL or org/repo)
  │
  ├─► shared/api/api.ts: fetchArchSpec() & searchModels()
  │     ├─ GET https://huggingface.co/{id}/raw/main/config.json
  │     └─ Abort-safe in-memory Promise cache (evicts rejected/aborted calls)
  │
  ├─► engine/spec.ts: parseConfig(cfg, name)
  │     └─ Modality dispatch: Pure Vision | VLM | Text LLM -> ArchSpec
  │
  ├─► graph/tensors.ts: fetchInventory(id)
  │     ├─ Check model.safetensors.index.json -> per-shard bounded Range (8 bytes + JSON header only)
  │     ├─ Single-file fallback -> model.safetensors bounded Range (aborts HTTP 200 stream)
  │     └─ No full weight tensors downloaded
  │
  ├─► graph/mapping.ts: annotate(tensors)
  │     └─ Regex matcher -> (component, layer, module, category, expert, visionStage)
  │
  ├─► engine/spec.ts: verifySpecAgainstTensors(spec, tensors, coverage)
  │     └─ Cross-checks tied embeddings, QK-Norm, KV dtype, patch_embed shape, CLS, fused QKV, MoE
  │
├─► engine/domains/* + catalog.json (TS & backend/app/engine/domains.py): 18 Level-One Domain Families pipeline + P0 manifest/task-head/quant/wrapper/per-layer classifiers + composable DAG IR
├─► engine/families/* + traits.json: Plugin registry for family overrides & SafeTensors tensorRules
  ├─► engine/structural/* + graph/discovery.ts: Multi-container Diffusers/SafeTensors, modules.json/adapter_config.json, & local checkpoint fallback
  ├─► engine/ir/architectureIR.ts: Unified ArchitectureIR shared by tree.ts, atlas/, & flowSimulation.ts
  ├─► engine/domains/composableRenderer.ts & atlas/composableAtlas.ts: Data-driven 2D SVG, 3D Atlas, & Watch Live Explanation for non-LLM domain subfamilies
  │
  └─► graph/topology.ts: buildGraph(name, spec, tensors, ...)
        └─ Canonical hierarchical ArchGraph (Levels 0..3) + JSON/DOT export
```

---

## 2. Frontend API Layer & Bounded Range Inspection

- **`frontend/src/shared/api/api.ts`:**
  - `searchModels(query, signal)` queries `https://huggingface.co/api/models?search=...&limit=8&full=false`.
  - `classifyHttpError` maps HTTP `401` (auth/gated), `403` (forbidden), and `404` (`config.json` missing) into typed `HuggingFaceApiError` instances.
  - StrictMode-safe Promise caching evicts aborted or failed fetches and uses `raceWithAbort` so unmounting components do not poison shared cache slots.
- **`frontend/src/graph/tensors.ts`:**
  - Reads `model.safetensors.index.json` when present (avoiding unnecessary 404 probes on `model.safetensors`).
  - Fetches the 8-byte little-endian `uint64` header length via `Range: bytes=0-7`, then fetches only the SafeTensors JSON header bytes. If a server ignores `Range` and responds with HTTP `200`, the stream is aborted immediately instead of pulling multi-GB weights.
  - Tracks inspection coverage (`shardsTotal`, `shardsInspected`, `shardsNotInspected`) so partial inspections are reported honestly (`Partial Shards`) rather than marked full-verified.

---

## 3. Config Normalization (`engine/spec.ts` / `backend/app/engine/spec.py`)

### Modality Detection Order (`parseConfig`)
1. **Dual-Encoder Check:** `CLIPModel`, `SiglipModel`, `Siglip2Model` (without `ForConditionalGeneration` / `Chat`) are classified as Pure Vision (`modality = 'vision'`) showing the Vision Encoder.
2. **Pure Vision Check:** Matches `VISION_MODEL_TYPES`, `VISION_ARCHITECTURES`, or top-level `image_size` + `patch_size` without text vocab/sub-config.
3. **Encoder-Decoder & Vision-Seq2Seq Check:** Configs with `is_encoder_decoder === true` (top-level or `text_config`) or `model_type === 'florence2'` classify as `modality = 'encoder_decoder'` (with dual encoder + decoder cross-attention stacks, plus optional `vision` + `projector` towers such as DaViT + BART).
4. **VLM Check:** Configs with `vision_config` **plus** `text_config` / `llm_config` (or top-level `vocab_size` + `hidden_size`) -> `modality = 'vlm'`. Wraps `parseVisionConfig`, `parseTextSpec`, `parseProjectorConfig`, and `parseFusionConfig`, summing text + vision + projector + cross-attention parameters.
5. **Encoder-Only & Text LLM:** Matches bidirectional encoders (`ENCODER_ONLY_MODEL_TYPES`, `Chronos2Model`, `T5EncoderModel`) to `'encoder_only'`, otherwise unwraps `text_config` / `llm_config` into `'llm'`.
6. **Universal Structural Auto-Discovery & 268-Subfamily Domain Pipeline (`modality = 'structural'` / `subfamilyGraph`):** When a Hugging Face repository uses Diffusers (`model_index.json`), Audio (`whisper`, `wav2vec2`, codecs), State-Space (`mamba`), `timm` CNNs, Graph/Tabular/Robotics/Science models, or local `.safetensors` files dropped in browser, `domains/classifier.ts`, `graph/discovery.ts`, and `engine/structural/structuralGraph.ts` map it across the 18 domain families / 268 subfamilies with composable 2D/3D/Walkthrough diagrams backed by bounded SafeTensors header verification without fabricating weights.

### Modular Family Plugins & Unified `ArchitectureIR`
- **Family Registry (`frontend/src/engine/families/*`):** Declarative family plugins (`qwen.ts`, `gemma.ts`, `olmoSmol.ts`, `classicAndParallel.ts`, `encoders.ts`, `t5AndSeq2Seq.ts`, `visionVlm.ts`) register text/vision/projector overrides and SafeTensors regex rules via `registerArchFamily`. Shared trait lists live in `traits.json` and are verified 1:1 against Python in `backend/tests/test_family_traits_sync.py`.
- **Unified `ArchitectureIR` (`frontend/src/engine/ir/architectureIR.ts`):** `buildArchitectureIR(spec, opts)` emits a single canonical sequence of `IRTower` descriptors (`vision`, `projector`, `encoder`, `decoder`, `structural`) consumed uniformly by 2D semantic trees (`tree.ts` + `layout.ts`), the 3D WebGL Atlas (`buildAtlas.ts` + `layerConfig.ts`), and Watch Live Explanation (`flowSimulation.ts`).

### Key Parameter & Architecture Derivations
- **Attention Kind (`AttentionKind`):**
  - `MLA` when `kv_lora_rank` is present (DeepSeek-V2/V3).
  - `MQA` when `num_kv_heads === 1`.
  - `GQA` when `1 < num_kv_heads < num_heads`.
  - `MHA` otherwise.
- **MoE (`MoE` interface & `isLayerMoe`):**
  - Supports `num_experts`, `n_routed_experts`, `num_local_experts`, `moe_num_experts`.
  - Respects `first_k_dense_replace`, `decoder_sparse_step`, and `mlp_only_layers` (`dense_layers`) so `active_params` counts only `experts_per_tok` routed + `shared_experts` per MoE layer while `total_params` counts all routed experts.
- **Normalization Mode (`norm_mode`):**
  - `'parallel'`: Falcon (`parallel_attn`), GPT-NeoX/Pythia (`use_parallel_residual !== false`), GPT-J, CodeGen, Phi-1/2 (`phi`), Cohere.
  - `'post'`: `olmo2` (`POST_NORM_MODEL_TYPES`).
  - `'sandwich'`: `gemma2`, `gemma3`, `gemma3_text` (`SANDWICH_NORM_MODEL_TYPES`).
  - `'pre'`: default pre-normalization across modern decoders.
- **KV Cache per Token:** Calculated from the number of self-attention layers, `num_kv_heads`, `head_dim` (or `kv_lora_rank + qk_rope_head_dim` for MLA), and the cache element width. Pure Mamba/Mamba-2/Falcon-Mamba have no growing KV cache. Jamba uses a declared layer schedule, or its documented attention offset and period when both are provided. Fixed recurrent state is separate and is not estimated by this metric. Undeclared layers retain the existing attention estimate.

---

### Layer schedules

The [Qwen 4 config](https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/main/config.json) uses one-based per-layer embedding IDs. The [reference decoder](https://github.com/huggingface/transformers/blob/main/src/transformers/models/qwen4_moe/modeling_qwen4_moe.py) subtracts one for checkpoint placement. The 35B-A3B table on text layer 1 has eight bigram and eight trigram heads. Sum successive prime bucket counts starting at 10,000,000 and round the table up to a multiple of 512. The resulting 160,003,584 rows of width 128 contain 20,480,458,752 parameters. Each of the 128 weight shards has 1,250,028 rows. The FP8 scale is separate. The inspector reports this configuration-derived count separately from the core estimate.

Qwen 4 and 3.5 use the explicit `text_config.layer_types` schedule. Both engines count Gated DeltaNet projections, convolution, decay and normalization separately from gated attention. The KV bytes per token cover the attention layers only. Fixed recurrent state and indexer storage are excluded. Qwen 4 core estimates exclude the auxiliary n-gram embeddings, multi-token prediction tower, hyper-connection mixers and sparse indexer. The checkpoint inventory can therefore be larger.

For SmolLM3, `rope_layers[i]` records whether layer i rotates Q and K. The Hugging Face field `no_rope_layers` uses 1 for rotation and 0 for skipping it. A complete explicit array takes precedence. When absent, a positive `no_rope_layer_interval` skips each nth layer starting at index n − 1. This schedule is independent of the attention mask.

OLMo 3 normalizes each full Q and K projection before splitting heads. The attention and FFN branches each normalize their output before residual addition. The 7B Instruct fixture contains 24 local layers with a 4,096-token window and eight global layers. KV bytes per token describe the cost before any window eviction.

## 4. SafeTensors Verification & Canonical Graph (`graph/`)

- **`mapping.ts` / `mapping.py` (`annotate` / `map_tensor_full`):**
  - Classifies quantization scale tensors (`weight_scale_inv`) into category `'quant_scale'` (excluded from parameter summation so FP8 scale matrices do not double-count weights).
  - Matches Vision tower prefixes (`vision_tower.`, `vision_model.`, `visual.`, `vit.`, `dinov2.`), Projector prefixes (`multi_modal_projector.`, `visual.merger.`, `mlp1.`), Cross-Attention prefixes (`cross_attn.*`, `cross_attn_*_gate`), Standard/Fused Attention (`q/k/v/o_proj`, `qkv_proj`, `c_attn`, MLA `q_a/b_proj` & `kv_a/b_proj`), Fused/SwiGLU/MLP projections, and Sparse/Mixtral/Stacked-3D MoE experts.
  - Any unrecognized tensor retains its exact shard/shape in category `'unknown'` (`unmapped`).
- **`verifySpecAgainstTensors` (`spec.ts` / `spec.py`):**
  - Reconciles inferred config flags against actual tensors (tied `lm_head` existence, actual `dtype` from inspected KV/Q projection shards, actual `q_norm` presence and per-head vs full-hidden shape, `o_proj` bias, Vision `conv2d`/`conv3d` patch kernel dimensions, CLS token presence, and fused QKV).
  - Sets `spec.verification.status` (`'verified' | 'partial' | 'mismatch' | 'unverified'`).

---

## 5. FastAPI Parity Backend (`backend/app/`)

- Optional local API (`uvicorn app.main:app --port 8000` from `backend/` or `./start.sh`) with in-memory TTL cache (`CACHE_TTL`) and per-worker IP rate limiting (`RATE_LIMIT_PER_MIN`):
  - `GET /api/v1/health`
  - `GET /api/v1/models/search`
  - `GET /api/v1/models/architecture` — returns `ArchSpec` JSON matching frontend `spec.ts`.
  - `GET /api/v1/models/diagram` & `GET /api/v1/models/download` — SVG & CairoSVG PNG exports.
  - `GET /api/v1/models/graph`, `/tensors`, `/graph/download` — canonical graph & verified tensor inventory.
- **Parity Requirement:** Every fixture in `backend/tests/fixtures/*.json` should produce matching `modality`, layer counts, `active_params`, projector kinds, and tensor counts between `backend/app/` (`pytest`) and `frontend/src/` (`vitest`).

---

## 6. Roadmap Wishlist

Modular family plugins (`PR 1–3`), the `18`-family / `268`-subfamily composable engine, unified Raschka-grade 2D diagrams, and in-app custom-model / inaccuracy feedback are landed on `main`. Tracked future items:
1. **Interactive Architecture Sandbox:** Fork any loaded Hugging Face model into an editable sandbox (layers, hidden size, GQA/MHA/MLA, MoE, norm mode, RoPE) with live tensor shape & parameter recalculation (explicitly badged as hypothetical estimates, separate from SafeTensors Verified models; see issue #64).
2. **Hardware & Inference Cost Explorer:** Analytical memory & throughput panel decomposing weight memory, KV-cache growth over context length & batch size, activation memory, quantization precision, and GPU/TP fit.
3. **Enhanced Side-by-Side Compare & Local Tensor Explorer:** Deepened Tensor/GGUF header treemaps and cross-modality structural diffing.
