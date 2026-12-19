import pytest

from app.engine.spec import parse_config


SYNTHETIC_ATTENTION = {
    "hidden_size": 4096,
    "num_hidden_layers": 32,
    "num_attention_heads": 32,
    "num_key_value_heads": 8,
    "vocab_size": 256,
}
PER_ATTENTION_LAYER = 2 * 8 * 128 * 2
MIXED = ["attention" if i % 8 == 4 else "mamba" for i in range(32)]


@pytest.mark.parametrize("model_type", ["mamba", "mamba2", "falcon_mamba"])
def test_pure_ssm_has_no_growing_kv_cache(model_type):
    spec = parse_config({
        "model_type": model_type,
        "hidden_size": 768,
        "num_hidden_layers": 24,
        "vocab_size": 50280,
        "state_size": 16,
        "expand": 2,
    }, "synthetic-pure-ssm")
    assert spec.kv_cache_per_token_bytes == 0


@pytest.mark.parametrize("schedule", [
    {"layer_types": MIXED},
    {"layers_block_type": MIXED},
    {"attn_layer_offset": 4, "attn_layer_period": 8},
    {"layer_types": ["linear_attention" if kind == "mamba" else "full_attention" for kind in MIXED]},
])
def test_jamba_charges_only_explicit_attention_blocks(schedule):
    spec = parse_config({**SYNTHETIC_ATTENTION, "model_type": "jamba", **schedule}, "synthetic-jamba")
    assert spec.kv_cache_per_token_bytes == 4 * PER_ATTENTION_LAYER


def test_jamba_schedule_excludes_entries_past_declared_depth():
    spec = parse_config({
        **SYNTHETIC_ATTENTION,
        "model_type": "jamba",
        "num_hidden_layers": 2,
        "layer_types": ["attention", "ssm", "mamba"],
    }, "synthetic-truncated")
    assert spec.kv_cache_per_token_bytes == PER_ATTENTION_LAYER


@pytest.mark.parametrize("overrides", [
    {"model_type": "llama"},
    {"model_type": "jamba", "layer_types": ["attention"] * 32},
    {"model_type": "jamba", "attn_layer_offset": 8, "attn_layer_period": 8},
])
def test_full_attention_and_invalid_schedule_keep_existing_estimate(overrides):
    spec = parse_config({**SYNTHETIC_ATTENTION, **overrides}, "synthetic-controls")
    assert spec.kv_cache_per_token_bytes == 32 * PER_ATTENTION_LAYER
