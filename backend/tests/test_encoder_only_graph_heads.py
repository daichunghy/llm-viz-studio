"""Offline task-head coverage for canonical encoder-only graphs."""
import pytest
from app.engine.spec import parse_config
from app.graph.export import graph_to_svg
from app.graph.tensors import TensorInfo
from app.graph.topology import build_graph


def spec(architecture):
    return parse_config(
        {
            "model_type": "bert",
            "architectures": [architecture],
            "hidden_size": 768,
            "num_hidden_layers": 12,
            "num_attention_heads": 12,
            "intermediate_size": 3072,
            "vocab_size": 30522,
            "num_labels": 3,
        },
        name=architecture,
    )


@pytest.mark.parametrize("inventory_available", [False, True])
def test_sequence_classifier_has_three_outputs(inventory_available):
    tensors = (
        [TensorInfo("classifier.weight", [3, 768], "BF16", 2304, 4608, "fixture")]
        if inventory_available
        else []
    )
    graph = build_graph("fixture/bert", spec("BertForSequenceClassification"), tensors, inventory_available, None)
    nodes = {node.id: node for node in graph.nodes}
    assert "lm_head" not in nodes
    classifier = nodes["encoder_classifier"]
    assert classifier.out_dim == 3
    assert classifier.in_dim == 768
    assert classifier.verified_params == (2304 if inventory_available else None)
    assert classifier.component == "head"
    assert "Classifier" in graph_to_svg(graph)
    assert not graph.validate_graph()


def test_masked_lm_keeps_vocabulary_prediction():
    graph = build_graph("fixture/bert", spec("BertForMaskedLM"), [], False, None)
    heads = [node for node in graph.nodes if node.kind == "head"]
    assert [(head.id, head.out_dim) for head in heads] == [("lm_head", 30522)]
    assert not graph.validate_graph()


def test_bare_encoder_does_not_invent_a_task_head():
    graph = build_graph("fixture/bert", spec("BertModel"), [], False, None)
    assert not any(node.kind == "head" for node in graph.nodes)
    assert "LM head" not in graph_to_svg(graph)
    assert not graph.validate_graph()
