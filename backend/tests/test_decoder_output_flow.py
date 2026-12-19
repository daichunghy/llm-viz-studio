"""Offline data-flow checks using config and synthetic header metadata only."""

from collections import defaultdict
import json
from math import prod
from pathlib import Path

import pytest

from app.engine.spec import parse_config
from app.graph.tensors import TensorInfo
from app.graph.topology import build_graph


FIXTURES = Path(__file__).resolve().parent / "fixtures"


def _fixture(name):
    return json.loads((FIXTURES / name).read_text(encoding="utf-8"))


def _header(name, shape):
    numel = prod(shape)
    return TensorInfo(name, shape, "BF16", numel, 2 * numel, "synthetic.safetensors")


def _data_reaches(graph, source, target):
    adjacency = defaultdict(list)
    for edge in graph.edges:
        if edge.kind == "data":
            adjacency[edge.src].append(edge.dst)
    seen, pending = set(), [source]
    while pending:
        current = pending.pop()
        if current == target:
            return True
        if current not in seen:
            seen.add(current)
            pending.extend(adjacency[current])
    return False


@pytest.mark.parametrize("tied", [False, True], ids=["untied", "tied"])
@pytest.mark.parametrize("available", [False, True], ids=["config", "headers"])
def test_decoder_embeddings_reach_output_projection(tied, available):
    spec = parse_config(dict(_fixture("llama3_8b.json"), tie_word_embeddings=tied), "synthetic-llama")
    tensors = []
    if available:
        tensors = [
            _header("model.embed_tokens.weight", [spec.vocab_size, spec.hidden_size]),
            _header("model.norm.weight", [spec.hidden_size]),
        ]
        if not tied:
            tensors.append(_header("lm_head.weight", [spec.vocab_size, spec.hidden_size]))

    graph = build_graph("synthetic-llama", spec, tensors, available, None)
    assert graph.modality == "llm"
    assert graph.validate_graph() == []
    assert _data_reaches(graph, "embed", "lm_head")
    output_edges = [e for e in graph.edges if (e.src, e.dst) == ("final_norm", "lm_head")]
    assert len(output_edges) == 1
    edge = output_edges[0]
    assert edge.kind == "data"
    expected_confidence = "config" if not available else ("inferred" if tied else "verified")
    assert edge.confidence == expected_confidence
    head = next(node for node in graph.nodes if node.id == "lm_head")
    assert head.verified_params == (spec.vocab_size * spec.hidden_size if available and not tied else None)


def test_decoder_projection_with_partial_inventory_is_only_inferred():
    spec = parse_config(_fixture("llama3_8b.json"), "synthetic-llama")
    tensors = [_header("lm_head.weight", [spec.vocab_size, spec.hidden_size])]
    graph = build_graph("synthetic-llama", spec, tensors, True, None)
    assert _data_reaches(graph, "embed", "lm_head")
    edge = next(e for e in graph.edges if (e.src, e.dst) == ("final_norm", "lm_head"))
    assert edge.confidence == "inferred"


@pytest.mark.parametrize(("cfg", "modality"), [
    (
        {
            "model_type": "bert", "architectures": ["BertModel"], "hidden_size": 32,
            "num_hidden_layers": 2, "num_attention_heads": 4, "intermediate_size": 64, "vocab_size": 256,
        },
        "encoder_only",
    ),
    (
        {
            "model_type": "t5", "architectures": ["T5ForConditionalGeneration"], "is_encoder_decoder": True,
            "d_model": 32, "num_layers": 2, "num_decoder_layers": 2, "num_heads": 4, "d_ff": 64, "vocab_size": 256,
        },
        "encoder_decoder",
    ),
    (_fixture("llama3_2_11b_vision.json"), "vlm"),
])
def test_non_decoder_graphs_keep_existing_output_wiring(cfg, modality):
    spec = parse_config(cfg, "synthetic-control")
    graph = build_graph("synthetic-control", spec, [], False, None)
    assert graph.modality == modality
    assert not any((e.src, e.dst) == ("final_norm", "lm_head") for e in graph.edges)
