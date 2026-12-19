import { describe, expect, it } from 'vitest'
import { computeKvCachePerTokenBytes, parseConfig } from './engine/spec'

const syntheticAttention = {
  hidden_size: 4096,
  num_hidden_layers: 32,
  num_attention_heads: 32,
  num_key_value_heads: 8,
  vocab_size: 256,
}
const perAttentionLayer = 2 * 8 * 128 * 2
const mixed = Array.from({ length: 32 }, (_, i) => (i % 8 === 4 ? 'attention' : 'mamba'))

describe('growing KV cache for recurrent models (synthetic config estimates)', () => {
  it.each(['mamba', 'mamba2', 'falcon_mamba'])('excludes fixed state for pure %s', model_type => {
    const spec = parseConfig({
      model_type, hidden_size: 768, num_hidden_layers: 24, vocab_size: 50280, state_size: 16, expand: 2,
    }, 'synthetic-pure-ssm')
    expect(spec.kv_cache_per_token_bytes).toBe(0)
    expect(spec.kv_cache_note).toContain('excludes fixed recurrent state')
  })

  it.each([
    { layer_types: mixed },
    { layers_block_type: mixed },
    { attn_layer_offset: 4, attn_layer_period: 8 },
    { layer_types: mixed.map(kind => (kind === 'mamba' ? 'linear_attention' : 'full_attention')) },
  ])('charges 4 attention layers from the supplied Jamba schedule (%j)', schedule => {
    const spec = parseConfig({ ...syntheticAttention, model_type: 'jamba', ...schedule }, 'synthetic-jamba')
    expect(spec.kv_cache_per_token_bytes).toBe(4 * perAttentionLayer)
    expect(computeKvCachePerTokenBytes(spec, 4)).toBe(8 * perAttentionLayer)
    expect(spec.kv_cache_note).toContain('excludes fixed recurrent state')
  })

  it('counts only the declared depth of an explicit schedule', () => {
    const spec = parseConfig({
      ...syntheticAttention, model_type: 'jamba', num_hidden_layers: 2, layer_types: ['attention', 'ssm', 'mamba'],
    }, 'synthetic-truncated')
    expect(spec.kv_cache_per_token_bytes).toBe(perAttentionLayer)
  })

  it.each([
    { model_type: 'llama' },
    { model_type: 'jamba', layer_types: Array(32).fill('attention') },
    { model_type: 'jamba', attn_layer_offset: 8, attn_layer_period: 8 },
  ])('preserves attention estimates and does not infer an invalid schedule (%j)', overrides => {
    expect(parseConfig({ ...syntheticAttention, ...overrides }, 'synthetic-controls').kv_cache_per_token_bytes)
      .toBe(32 * perAttentionLayer)
  })
})
