"""Verified topology adapters -> canonical graph. Uncertain => partial/unknown, never fabricated."""
from __future__ import annotations

from .graph import ArchGraph, GraphEdge, GraphNode, TensorRef
from .mapping import annotate

DENSE_TYPES = {"llama", "qwen2", "qwen3", "qwen", "mistral", "gemma", "gemma2", "gemma3",
               "phi3", "olmo2", "olmo3", "smollm3", "granite", "lfm2", "glm", "falcon", "starcoder", "gpt2", "gpt_oss"}
MOE_TYPES = {
    "deepseek_v3",
    "deepseek_v2",
    "deepseek_v4",
    "deepseek_v41",
    "qwen3_moe",
    "qwen3_vl_moe",
    "qwen3_5_moe",
    "qwen3_5_moe_text",
    "qwen4_moe",
    "qwen4_moe_text",
    "qwen3_next",
    "mixtral",
    "mistral_large4",
    "llama4",
    "glm4_moe",
    "glm_moe_dsa",
    "kimi_k2",
    "kimi_k3",
    "kimi_k31",
    "ernie5_5_moe",
    "mimo_v2",
    "sarvam_moe",
    "grug_moe",
    "olmoe",
    "dbrx",
    "arctic",
}

def _tref(t) -> TensorRef:
    return TensorRef(name=t.name, shape=t.shape, dtype=t.dtype, numel=t.numel, bytes=t.bytes, shard=t.shard)

def _group(tensors, layer, module, component: str | None = None):
    return [
        t for t in tensors
        if t.layer == layer
        and t.module == module
        and t.category != "quant_scale"
        and (component is None or getattr(t, "component", "text") == component)
    ]

def _params(ts) -> int:
    return sum(t.numel for t in ts)

def _dim(ts, idx=0):
    for t in ts:
        if len(t.shape) > idx:
            return t.shape[idx]
    return None

def _is_moe_layer(spec, layer_idx: int) -> bool:
    m = getattr(spec, "moe", None)
    if not m:
        return (spec.model_type or "").lower() in MOE_TYPES
    if layer_idx < getattr(m, "dense_layers", 0):
        return False
    if layer_idx in getattr(m, "mlp_only_layers", []):
        return False
    step = getattr(m, "decoder_sparse_step", 1) or 1
    return not (step > 1 and (layer_idx + 1) % step != 0)

def build_graph(model_id: str, spec, tensors: list, available: bool, note: str | None, rep_layer: int | None = None) -> ArchGraph:
    tensors = annotate(tensors)
    mt = (spec.model_type or "").lower()
    modality = getattr(spec, "modality", "llm")
    is_moe = bool(spec.moe) or mt in MOE_TYPES

    text_tensors = [t for t in tensors if getattr(t, "component", "text") in ("text", "head")]
    vision_tensors = [t for t in tensors if getattr(t, "component", "unknown") == "vision"]
    proj_tensors = [t for t in tensors if getattr(t, "component", "unknown") == "projector"]

    if modality == "vision":
        v = spec.vision
        v_layers = sorted({t.layer for t in vision_tensors if t.layer is not None and getattr(t, "vision_stage", None) != "global"}) or list(range(v.num_layers if v else spec.num_layers))
        layers = v_layers
    else:
        layers = sorted({t.layer for t in text_tensors if t.layer is not None}) or list(range(spec.num_layers))
        v = getattr(spec, "vision", None)
        v_layers = sorted({t.layer for t in vision_tensors if t.layer is not None and getattr(t, "vision_stage", None) != "global"}) or (list(range(v.num_layers)) if v else [])

    g = ArchGraph(
        model_id=model_id,
        model_type=spec.model_type,
        architecture=spec.architecture,
        modality=modality,
        metadata_source="safetensors" if available else "config_only",
        metadata_note=note or getattr(spec, "metadata_note", None),
        total_params=spec.total_params,
        layers=layers,
        vision_layers=v_layers,
    )
    g.verified_params = sum(t.numel for t in tensors if t.category != "quant_scale")
    if modality != "vision" and (modality != "encoder_only" or getattr(spec, "encoder_head_type", None) == "masked_lm"):
        g.tied_note = (
            "lm_head absent from checkpoint (tied embeddings) — verified total excludes it"
            if available and not any("lm_head" in t.name for t in tensors)
            else None
        )
    unknowns = sorted({t.name for t in tensors if t.module == "unknown"})
    g.unknowns = unknowns[:50]

    def N(
        id,
        label,
        kind,
        level=1,
        parent=None,
        layer=None,
        component="text",
        ts=None,
        conf="verified",
        ev="",
        in_dim=None,
        out_dim=None,
        collapsed=None,
        est=None,
    ):
        ts = ts or []
        p = _params(ts)
        g.nodes.append(
            GraphNode(
                id=id,
                label=label,
                kind=kind,
                level=level,
                parent=parent,
                layer=layer,
                component=component,
                params=p,
                verified_params=p if (available and ts) else None,
                estimated_params=est,
                dtype=ts[0].dtype if ts else None,
                in_dim=in_dim,
                out_dim=out_dim,
                confidence=conf,
                evidence=ev,
                tensors=[_tref(t) for t in ts[:20]],
                collapsed_count=collapsed,
            )
        )

    def E(src, dst, kind="data", conf="verified"):
        g.edges.append(GraphEdge(src=src, dst=dst, kind=kind, confidence=conf))

    if modality == "encoder_decoder" and mt in {"t5", "mt5", "umt5", "longt5"} and spec.encoder_decoder:
        encoder_decoder = spec.encoder_decoder
        g.layers = list(range(encoder_decoder.decoder_layers))
        shared = [t for t in tensors if t.name == "shared.weight"] if available else []
        head = _group(tensors, None, "lm_head") if available else []
        N("embed", "Shared token embeddings", "embedding", ts=shared,
          in_dim=spec.vocab_size, out_dim=spec.hidden_size, conf="verified" if shared else "config")

        for stack, size, width in (
            ("encoder", encoder_decoder.encoder_layers, encoder_decoder.encoder_hidden_size),
            ("decoder", encoder_decoder.decoder_layers, encoder_decoder.decoder_hidden_size),
        ):
            blocks = f"{stack}_blocks"
            N(blocks, f"{stack.capitalize()} layers ×{size}", "block", collapsed=size,
              in_dim=width, out_dim=width, conf="config")
            E("embed", blocks, conf="config")
            index = rep_layer if rep_layer is not None else 0
            if 0 <= index < size:
                representative = f"{stack}_block:{index}"
                prefix = f"{stack}.block.{index}."
                layer_tensors = [t for t in tensors if t.name.startswith(prefix)] if available else []
                N(representative, f"{stack.capitalize()} layer {index}", "block", level=2,
                  parent=blocks, layer=index, ts=layer_tensors, in_dim=width, out_dim=width,
                  conf="verified" if layer_tensors else "config")
                E(representative, blocks, conf="config")

        N("encoder_memory", "Encoder memory for cross-attention", "cross_attention",
          in_dim=encoder_decoder.encoder_hidden_size, conf="config")
        E("encoder_blocks", "encoder_memory", conf="config")
        E("encoder_memory", "decoder_blocks", conf="config")
        N("lm_head", "LM head", "head", component="head", ts=head,
          in_dim=encoder_decoder.decoder_hidden_size, out_dim=spec.vocab_size,
          conf="verified" if head else "config")
        E("decoder_blocks", "lm_head", conf="config")

        attached = {tensor.name for node in g.nodes for tensor in node.tensors}
        g.unknowns = [name for name in g.unknowns if name not in attached]
        g.tied_note = (
            "LM head uses shared embeddings"
            if spec.tied_embeddings and shared and not head else None
        )
        g.confidence = "partial"  # Stack overview; internal operators are not inferred here.
        return g

    def _build_vision_section() -> str | None:
        v_spec = getattr(spec, "vision", None)
        if not v_spec:
            return None
        v_embed_ts = [t for t in vision_tensors if t.category == "vision_embed"]
        N(
            "vision_embed",
            "Patchify & Vision Embeddings",
            "embedding",
            component="vision",
            ts=v_embed_ts,
            ev="vision patch/pos embeddings" if v_embed_ts else "config only",
            in_dim=v_spec.num_channels,
            out_dim=v_spec.hidden_size,
            conf="verified" if v_embed_ts else "config",
        )
        prev_node = "vision_embed"

        v_pre_ts = [t for t in vision_tensors if t.module == "vision_pre_norm"]
        if v_spec.pre_norm or v_pre_ts:
            N("vision_pre_norm", "Vision Pre-Norm", "norm", component="vision", ts=v_pre_ts, conf="verified" if v_pre_ts else "config")
            E(prev_node, "vision_pre_norm")
            prev_node = "vision_pre_norm"

        N(
            "vision_blocks",
            f"Vision encoder layers ×{len(v_layers)}",
            "block",
            component="vision",
            conf="verified" if available else "config",
            collapsed=len(v_layers),
            ev="bidirectional vision transformer blocks",
        )
        E(prev_node, "vision_blocks")
        prev_node = "vision_blocks"

        v_rep = rep_layer if (rep_layer is not None and rep_layer in v_layers) else (v_layers[0] if v_layers else 0)
        vbp = f"vision_block:{v_rep}"
        N(
            vbp,
            f"Vision Layer {v_rep} (representative)",
            "block",
            level=2,
            parent="vision_blocks",
            layer=v_rep,
            component="vision",
            conf="verified" if available else "partial",
            ev="tensors present" if available else "no tensor evidence",
        )
        E(vbp, "vision_blocks")

        v_rep_ts = [t for t in vision_tensors if t.layer == v_rep and getattr(t, "vision_stage", None) != "global"]
        if available and v_rep_ts:
            vpre = f"{vbp}:"
            vn1 = [t for t in v_rep_ts if t.module == "vision_norm1"]
            vn2 = [t for t in v_rep_ts if t.module == "vision_norm2"]
            N(vpre + "norm1", "Vision Norm 1", "norm", level=2, parent=vbp, layer=v_rep, component="vision", ts=vn1, conf="verified" if vn1 else "inferred")
            N(vpre + "norm2", "Vision Norm 2", "norm", level=2, parent=vbp, layer=v_rep, component="vision", ts=vn2, conf="verified" if vn2 else "inferred")

            vqkv = [t for t in v_rep_ts if t.module == "vision_qkv_fused"]
            vq = [t for t in v_rep_ts if t.module in ("vision_q_proj", "vision_k_proj", "vision_v_proj")]
            vo = [t for t in v_rep_ts if t.module == "vision_o_proj"]
            if vqkv:
                N(vpre + "attn_qkv", "Fused Vision QKV", "attention", level=2, parent=vbp, layer=v_rep, component="vision", ts=vqkv, in_dim=v_spec.hidden_size)
                N(vpre + "attn_o", "Vision O projection", "attention", level=2, parent=vbp, layer=v_rep, component="vision", ts=vo, in_dim=v_spec.hidden_size, out_dim=v_spec.hidden_size)
                E(vpre + "norm1", vpre + "attn_qkv")
                E(vpre + "attn_qkv", vpre + "attn_o")
            elif vq:
                N(vpre + "attn_qkv", "Vision Q/K/V projections", "attention", level=2, parent=vbp, layer=v_rep, component="vision", ts=vq, in_dim=v_spec.hidden_size)
                N(vpre + "attn_o", "Vision O projection", "attention", level=2, parent=vbp, layer=v_rep, component="vision", ts=vo, in_dim=v_spec.hidden_size, out_dim=v_spec.hidden_size)
                E(vpre + "norm1", vpre + "attn_qkv")
                E(vpre + "attn_qkv", vpre + "attn_o")
            else:
                N(vpre + "attn", "Vision Attention (no tensor evidence)", "attention", level=2, parent=vbp, layer=v_rep, component="vision", conf="unknown")
                E(vpre + "norm1", vpre + "attn")

            if v_spec.positional == "rope_2d":
                N(vpre + "rope_2d", "2D RoPE", "op", level=2, parent=vbp, layer=v_rep, component="vision", conf="inferred", ev="positional=rope_2d")
            N(vpre + "softmax", "Bidirectional attention (no causal mask)", "op", level=2, parent=vbp, layer=v_rep, component="vision", conf="inferred", ev="is_causal=false")

            v_mlp = [t for t in v_rep_ts if t.category == "vision_mlp"]
            if v_mlp:
                N(
                    vpre + "mlp",
                    "Vision SwiGLU MLP" if v_spec.mlp_type == "swiglu" else "Vision MLP (fc1/fc2)",
                    "mlp",
                    level=2,
                    parent=vbp,
                    layer=v_rep,
                    component="vision",
                    ts=v_mlp,
                    in_dim=v_spec.hidden_size,
                    out_dim=_dim(v_mlp),
                )
                E(vpre + "norm2", vpre + "mlp")
            else:
                N(vpre + "mlp", "Vision MLP (no tensor evidence)", "mlp", level=2, parent=vbp, layer=v_rep, component="vision", conf="unknown")
                E(vpre + "norm2", vpre + "mlp")

            v_ls = [t for t in v_rep_ts if t.module in ("vision_ls1", "vision_ls2")]
            if v_ls:
                N(vpre + "layerscale", "LayerScale (λ1/λ2)", "norm", level=2, parent=vbp, layer=v_rep, component="vision", ts=v_ls)

            v_unk = [t for t in v_rep_ts if t.module == "unknown"]
            if v_unk:
                N(vpre + "unknown", f"Unmapped vision tensors ×{len(v_unk)}", "unknown", level=2, parent=vbp, layer=v_rep, component="vision", ts=v_unk, conf="unknown")

        v_post_ts = [t for t in vision_tensors if t.module == "vision_post_norm"]
        if v_spec.post_norm or v_post_ts:
            N("vision_post_norm", "Vision Post-Norm", "norm", component="vision", ts=v_post_ts, conf="verified" if v_post_ts else "config")
            E(prev_node, "vision_post_norm")
            prev_node = "vision_post_norm"

        v_head_ts = [t for t in vision_tensors if t.category == "vision_head"]
        if modality == "vision" and (v_spec.head_type != "none" or v_head_ts):
            N(
                "vision_head",
                f"Vision head ({v_spec.head_type})",
                "head",
                component="vision",
                ts=v_head_ts,
                in_dim=v_spec.hidden_size,
                out_dim=v_spec.num_labels or v_spec.projection_dim or v_spec.hidden_size,
                conf="verified" if v_head_ts else "config",
            )
            E(prev_node, "vision_head")
            prev_node = "vision_head"

        return prev_node

    if modality == "vision":
        _build_vision_section()
        if not available:
            g.confidence = "partial"
            g.metadata_note = (g.metadata_note or "safetensors unavailable") + " — config-only graph; block internals unavailable"
        else:
            g.confidence = "verified"
        problems = g.validate_graph()
        if problems:
            g.metadata_note = (g.metadata_note or "") + f" | validation: {problems}"
        return g

    vision_exit = None
    if modality == "vlm":
        vision_exit = _build_vision_section()
        proj = getattr(spec, "projector", None)
        N(
            "projector",
            f"Projector ({proj.kind})" if proj else "Multimodal Projector",
            "projector",
            component="projector",
            ts=proj_tensors,
            in_dim=proj.in_dim if proj else None,
            out_dim=proj.out_dim if proj else spec.hidden_size,
            conf="verified" if proj_tensors else "config",
            est=proj.estimated_params if proj else None,
        )
        if vision_exit:
            E(vision_exit, "projector")

    emb = _group(tensors, None, "embedding")
    N("embed", "Token embeddings", "embedding", component="text", ts=emb, ev="embed_tokens.weight" if emb else "config only",
      in_dim=spec.vocab_size, out_dim=spec.hidden_size, conf="verified" if emb else "config")
    N("blocks", f"Transformer layers ×{len(layers)}", "block", component="text",
      conf="verified" if available else "config", collapsed=len(layers),
      ev="repeated block — expand one layer below")

    rep = rep_layer if rep_layer is not None else (layers[0] if layers else 0)
    if rep_layer is None and is_moe:
        moe_layers = sorted({t.layer for t in text_tensors if t.layer is not None and t.category in ("moe_router", "moe_expert")})
        if moe_layers:
            rep = moe_layers[0]
    bp = f"block:{rep}"
    N(bp, f"Layer {rep} (representative)", "block", level=2, parent="blocks", layer=rep, component="text",
      conf="verified" if available else "partial", ev="tensors present" if available else "no tensor evidence")

    if modality == "vlm":
        fusion = getattr(spec, "fusion", None)
        if fusion and fusion.strategy == "cross_attention":
            E("embed", "blocks")
            E("projector", "blocks", kind="data", conf="inferred")
        else:
            N("mm_fusion", "Multimodal token fusion", "op", component="projector", conf="inferred", ev="scatter vision tokens into text stream")
            E("projector", "mm_fusion")
            E("embed", "mm_fusion")
            E("mm_fusion", "blocks")
    else:
        E("embed", "blocks")

    E("blocks", "final_norm")
    E(bp, "blocks")
    fin = _group(tensors, None, "final_norm")
    N("final_norm", "Final normalization", "norm", component="text", ts=fin, conf="verified" if fin else "config")
    head = _group(tensors, None, "lm_head")
    N("lm_head", "LM head", "head", component="head", ts=head, in_dim=spec.hidden_size, out_dim=spec.vocab_size,
      conf="verified" if head else "inferred", ev="tied embeddings" if (available and not head) else "")

    pre = f"{bp}:"
    # Block internals (only if tensor evidence exists for this layer)
    if available and any(t.layer == rep for t in text_tensors):
        post = spec.norm_mode == "post"
        n1 = _group(text_tensors, rep, "post_attn_norm" if post else "input_norm")
        n2 = _group(text_tensors, rep, "post_ffn_norm" if post else "post_attn_norm")
        if spec.delta and spec.delta.streams:
            n1, n2 = _group(text_tensors, rep, "attn_hyper"), _group(text_tensors, rep, "mlp_hyper")
        N(pre + "norm1", "RMSNorm/LayerNorm 1", "norm", level=2, parent=bp, layer=rep, component="text", ts=n1, conf="verified" if n1 else "inferred")
        N(pre + "norm2", "RMSNorm/LayerNorm 2", "norm", level=2, parent=bp, layer=rep, component="text", ts=n2, conf="verified" if n2 else "inferred")

        pre_ffn_n = _group(text_tensors, rep, "pre_ffn_norm")
        post_ffn_n = _group(text_tensors, rep, "post_ffn_norm")
        if pre_ffn_n:
            N(pre + "pre_ffn_norm", "Pre-FFN Norm", "norm", level=2, parent=bp, layer=rep, component="text", ts=pre_ffn_n, conf="verified")
        if post_ffn_n and not post:
            N(pre + "post_ffn_norm", "Post-FFN Norm", "norm", level=2, parent=bp, layer=rep, component="text", ts=post_ffn_n, conf="verified")

        q_all = _group(text_tensors, rep, "attention")
        q_only = [t for t in q_all if ".o_proj." not in t.name]
        qa = _group(text_tensors, rep, "attention_q_a")
        qb = _group(text_tensors, rep, "attention_q_b")
        kva = _group(text_tensors, rep, "attention_kv_a")
        kvb = _group(text_tensors, rep, "attention_kv_b")
        op = _group(text_tensors, rep, "attention_o") + [t for t in q_all if ".o_proj." in t.name]
        fused = _group(text_tensors, rep, "attention_qkv_fused")
        qk_norm = _group(text_tensors, rep, "attention_qk_norm")

        delta = spec.delta and spec.layer_types and 0 <= rep < len(spec.layer_types) and spec.layer_types[rep] == "linear_attention"
        if delta:
            linear = _group(text_tensors, rep, "linear_attn")
            N(pre + "linear_attn", "Gated DeltaNet", "attention", level=2, parent=bp, layer=rep, component="text",
              ts=linear, conf="verified" if linear else "config", in_dim=spec.hidden_size, out_dim=spec.hidden_size)
            E(pre + "norm1", pre + "linear_attn", conf="inferred")
        elif spec.attention.kind == "MLA" or qa or qb:
            m = spec.attention.mla
            qb_out = (spec.attention.num_heads * (m.qk_nope_head_dim + m.qk_rope_head_dim)) if m else _dim(qb)
            kvb_out = (spec.attention.num_heads * (m.qk_nope_head_dim + m.v_head_dim)) if m else _dim(kvb)
            o_in = (spec.attention.num_heads * m.v_head_dim) if m else spec.hidden_size
            N(pre + "attn_qa", "Q latent ↓ (q_a)", "attention", level=2, parent=bp, layer=rep, component="text", ts=qa, in_dim=spec.hidden_size, out_dim=m.q_lora_rank if m else _dim(qa))
            N(pre + "attn_kva", "KV latent ↓ (kv_a, MQA)", "attention", level=2, parent=bp, layer=rep, component="text", ts=kva, in_dim=spec.hidden_size, out_dim=(m.kv_lora_rank + m.qk_rope_head_dim) if m else _dim(kva))
            N(pre + "attn_qb", "Q ↑ (q_b)", "attention", level=2, parent=bp, layer=rep, component="text", ts=qb, in_dim=(m.q_lora_rank if (m and m.q_lora_rank) else spec.hidden_size), out_dim=qb_out)
            N(pre + "attn_kvb", "KV ↑ (kv_b)", "attention", level=2, parent=bp, layer=rep, component="text", ts=kvb, in_dim=m.kv_lora_rank if m else None, out_dim=kvb_out)
            N(pre + "attn_o", "O projection", "attention", level=2, parent=bp, layer=rep, component="text", ts=op, in_dim=o_in, out_dim=spec.hidden_size)
            for s, d in [
                (pre + "norm1", pre + "attn_qa"),
                (pre + "norm1", pre + "attn_kva"),
                (pre + "attn_qa", pre + "attn_qb"),
                (pre + "attn_kva", pre + "attn_kvb"),
                (pre + "attn_qb", pre + "attn_o"),
                (pre + "attn_kvb", pre + "attn_o"),
            ]:
                E(s, d)
        elif fused:
            N(pre + "attn_qkv", "Fused QKV projection", "attention", level=2, parent=bp, layer=rep, component="text", ts=fused, in_dim=spec.hidden_size, out_dim=_dim(fused))
            N(pre + "attn_o", "O projection", "attention", level=2, parent=bp, layer=rep, component="text", ts=op, in_dim=spec.attention.num_heads * spec.attention.head_dim, out_dim=spec.hidden_size)
            E(bp if post else pre + "norm1", pre + "attn_qkv")
            E(pre + "attn_qkv", pre + "attn_o")
            if post:
                E(pre + "attn_o", pre + "norm1")
        elif q_only:
            N(pre + "attn_qkv", "Q/K/V projections", "attention", level=2, parent=bp, layer=rep, component="text", ts=q_only, in_dim=spec.hidden_size, out_dim=_dim(q_only))
            N(pre + "attn_o", "O projection", "attention", level=2, parent=bp, layer=rep, component="text", ts=op, in_dim=spec.attention.num_heads * spec.attention.head_dim, out_dim=spec.hidden_size)
            E(bp if post else pre + "norm1", pre + "attn_qkv")
            E(pre + "attn_qkv", pre + "attn_o")
            if post:
                E(pre + "attn_o", pre + "norm1")
        else:
            cross_ts = [t for t in text_tensors if t.layer == rep and t.category == "cross_attention"]
            if cross_ts:
                N(pre + "cross_attn", "Gated Cross-Attention", "cross_attention", level=2, parent=bp, layer=rep, component="text", ts=cross_ts, in_dim=spec.hidden_size, out_dim=spec.hidden_size)
                E(pre + "norm1", pre + "cross_attn")
            else:
                N(pre + "attn", "Attention (no tensor evidence)", "attention", level=2, parent=bp, layer=rep, component="text", conf="unknown")
                if post:
                    E(pre + "attn", pre + "norm1", conf="inferred")
                else:
                    E(pre + "norm1", pre + "attn")

        if not delta and spec.positional == "rope" and (not spec.rope_layers or (0 <= rep < len(spec.rope_layers) and spec.rope_layers[rep])):
            N(pre + "rope", "RoPE", "op", level=2, parent=bp, layer=rep, component="text", conf="inferred", ev="positional=rope in config")
        if not delta:
            N(pre + "softmax", "Softmax attention", "op", level=2, parent=bp, layer=rep, component="text", conf="inferred", ev="standard attention rule")
        if qk_norm and not delta:
            N(pre + "qk_norm", "Q/K norm", "norm", level=2, parent=bp, layer=rep, component="text", ts=qk_norm)
        table = next((t for t in spec.delta.tables if t.layer == rep), None) if spec.delta else None
        if table:
            ple = _group(text_tensors, rep, "ple")
            weights = [t for t in ple if ".ngram_embedding." in t.name and t.name.endswith(".weight")]
            shard_ids = {t.name.split(".")[-2] for t in weights}
            complete = (len(weights) == table.shards and table.rows % table.shards == 0
                        and all(f"shard_{i}" in shard_ids for i in range(table.shards))
                        and all(t.shape == [table.rows // table.shards, table.width] for t in weights))
            N(pre + "ngram_table", "N-gram table", "embedding", level=2, parent=bp, layer=rep,
              ts=weights, est=table.rows * table.width, ev=f"{table.rows} rows x {table.width} features",
              conf="verified" if complete else "partial" if weights else "config")
            N(pre + "ple_update", "Gated n-gram injection", "residual", level=2, parent=bp, layer=rep,
              ts=[t for t in ple if ".ple_embedding." not in t.name], conf="config",
              ev=f"Gated values + causal convolution, kernel {table.kernel}, dilation {table.order}")
            E(pre + "ngram_table", pre + "ple_update", conf="config")
            E(bp, pre + "ple_update", kind="residual", conf="config")
            E(pre + "ple_update", pre + "norm1", conf="config")
        else:
            E(bp, pre + "norm1", kind="residual", conf="inferred")

        # MLP / MoE
        mlp = _group(text_tensors, rep, "mlp")
        gate_up = _group(text_tensors, rep, "mlp_gate_up_fused")
        router = _group(text_tensors, rep, "router")
        shared = _group(text_tensors, rep, "shared_expert")
        experts = [t for t in text_tensors if t.layer == rep and t.category == "moe_expert"]
        routed = is_moe and _is_moe_layer(spec, rep) and (router or experts)
        if routed:
            expert_indices = {t.expert for t in experts if t.expert is not None}
            expert_evidence = (
                f"{len(expert_indices)} named experts in layer {rep} (showing first 20)"
                if expert_indices
                else f"{len(experts)} packed expert tensors in layer {rep}"
            )
            N(pre + "router", "MoE router (top-k)", "moe", level=2, parent=bp, layer=rep, component="text", ts=router, conf="verified" if router else "inferred")
            N(pre + "experts", f"Routed experts ×{spec.moe.num_experts if spec.moe else len({t.expert for t in experts})}", "moe",
              level=2, parent=bp, layer=rep, component="text", ts=experts[:20], conf="verified" if experts else "inferred",
              ev=expert_evidence)
            if shared:
                N(pre + "shared", "Shared experts", "moe", level=2, parent=bp, layer=rep, component="text", ts=shared, conf="verified")
            E(pre + "norm2", pre + "router")
            E(pre + "router", pre + "experts")
            if shared:
                E(pre + "norm2", pre + "shared")
        elif mlp or gate_up:
            N(pre + "mlp", "SwiGLU MLP (gate/up/down)" if mlp else "Fused MLP", "mlp",
              level=2, parent=bp, layer=rep, component="text", ts=mlp + gate_up, conf="verified",
              in_dim=spec.hidden_size, out_dim=_dim(mlp + gate_up))
            N(pre + "silu", f"{spec.activation} activation", "op", level=2, parent=bp, layer=rep, component="text", conf="inferred", ev=f"activation={spec.activation}")
            E(pre + "mlp", pre + "silu")
        else:
            N(pre + "mlp", "Feed-forward (no tensor evidence)", "mlp", level=2, parent=bp, layer=rep, component="text", conf="unknown")
        if not routed:
            if post:
                E(pre + "norm1", pre + "mlp", kind="residual", conf="inferred")
                E(pre + "mlp", pre + "norm2")
            else:
                E(pre + "norm2", pre + "mlp")

        unk = [t for t in text_tensors if t.layer == rep and t.module == "unknown"]
        if unk:
            N(pre + "unknown", f"Unmapped tensors ×{len(unk)}", "unknown", level=2, parent=bp, layer=rep, component="text", ts=unk, conf="unknown")
        g.confidence = "verified" if available else "partial"
    else:
        g.confidence = "partial"
        if not available:
            g.metadata_note = (g.metadata_note or "safetensors unavailable") + " — config-only graph; block internals unavailable"

    problems = g.validate_graph()
    if problems:
        g.metadata_note = (g.metadata_note or "") + f" | validation: {problems}"
    return g
