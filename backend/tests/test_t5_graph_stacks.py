"""Offline graph regressions for a T5 encoder and decoder of unequal depth."""
import pytest
from app.engine.spec import parse_config
from app.graph.tensors import TensorInfo
from app.graph.topology import build_graph


def t5():
    return parse_config({
        "model_type": "t5", "architectures": ["T5ForConditionalGeneration"],
        "is_encoder_decoder": True, "num_layers": 6, "num_decoder_layers": 4,
        "num_heads": 8, "d_model": 512, "d_ff": 2048, "d_kv": 64, "vocab_size": 32128,
    }, name="fixture/t5")


@pytest.mark.parametrize("available", [False, True])
def test_t5_graph_has_distinct_stacks_and_memory(available):
    tensors = [
        TensorInfo("encoder.block.2.layer.0.SelfAttention.q.weight", [4, 4], "BF16", 16, 32, "fixture"),
        TensorInfo("decoder.block.2.layer.1.EncDecAttention.q.weight", [4, 4], "BF16", 16, 32, "fixture"),
    ] if available else []
    graph = build_graph("fixture/t5", t5(), tensors, available, None, rep_layer=2)
    nodes = {node.id: node for node in graph.nodes}
    assert graph.modality == "encoder_decoder"
    assert graph.layers == list(range(4))
    assert nodes["encoder_blocks"].collapsed_count == 6
    assert nodes["decoder_blocks"].collapsed_count == 4
    assert nodes["encoder_block:2"].parent == "encoder_blocks"
    assert nodes["decoder_block:2"].parent == "decoder_blocks"
    assert not graph.validate_graph()
    edges = {(edge.src, edge.dst) for edge in graph.edges}
    assert ("encoder_blocks", "encoder_memory") in edges
    assert ("encoder_memory", "decoder_blocks") in edges
    assert ("decoder_blocks", "lm_head") in edges
    assert nodes["encoder_block:2"].verified_params == (16 if available else None)
    assert nodes["decoder_block:2"].verified_params == (16 if available else None)


def test_t5_requested_encoder_layer_does_not_invent_decoder_layer():
    graph = build_graph("fixture/t5", t5(), [], False, None, rep_layer=5)
    ids = {node.id for node in graph.nodes}
    assert "encoder_block:5" in ids and "decoder_block:5" not in ids
    assert not graph.validate_graph()
