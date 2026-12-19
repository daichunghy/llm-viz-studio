"""Offline contract checks for the graph API's layer view."""
import json
import pathlib
import sys

import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from app import main
from app.engine.spec import parse_config
from app.graph.tensors import TensorInfo

FIXTURES = pathlib.Path(__file__).resolve().parent / "fixtures"


@pytest.mark.parametrize(
    ("filename", "tensor_name", "prefix"),
    [
        ("llama3_8b.json", "model.layers.2.self_attn.q_proj.weight", "block:2"),
        (
            "llama3_2_11b_vision.json",
            "vision_tower.vision_model.encoder.layers.2.self_attn.q_proj.weight",
            "vision_block:2",
        ),
    ],
)
@pytest.mark.parametrize("with_tensor", [False, True])
def test_layer_graph_edges_are_local(monkeypatch, filename, tensor_name, prefix, with_tensor):
    # All input comes from local config fixtures and one fake tensor header.
    config = json.loads((FIXTURES / filename).read_text())
    spec = parse_config(config, name=filename)
    inventory = [TensorInfo(tensor_name, [8, 8], "BF16", 64, 0, "fixture")] if with_tensor else []
    monkeypatch.setattr(main, "load_spec_cached", lambda model: spec)
    monkeypatch.setattr(main, "_inventory_cached", lambda model: (inventory, with_tensor, None))
    monkeypatch.setattr(main, "_get", lambda key: None)
    monkeypatch.setattr(main, "_put", lambda key, value: None)

    with TestClient(main.app) as client:
        response = client.get("/api/v1/models/graph", params={"model": "offline/fixture", "layer": 2})
        assert response.status_code == 200, response.text
        layer = response.json()
        ids = {node["id"] for node in layer["nodes"]}
        assert prefix in ids
        assert layer["layer"] == 2
        assert layer["metadata_source"] == ("safetensors" if with_tensor else "config_only")
        edges = {(edge["src"], edge["dst"]) for edge in layer["edges"]}
        assert all(src in ids and dst in ids for src, dst in edges), edges
        if with_tensor:
            assert (f"{prefix}:norm1", f"{prefix}:attn_qkv") in edges
        else:
            assert not edges, "No internal connections are asserted without tensor evidence"

        overview = client.get("/api/v1/models/graph", params={"model": "offline/fixture"})
        assert overview.status_code == 200, overview.text
        assert ("blocks", "final_norm") in {
            (edge["src"], edge["dst"]) for edge in overview.json()["edges"]
        }
