/**
 * Selective State-Space (Mamba / Mamba-2), Linear RNN (RWKV / xLSTM / RecurrentGemma),
 * Short-Conv Hybrid (LFM2 / LFM3), and Hybrid SSM+Transformer (Jamba / Nemotron-H / Falcon-H1 / StripedHyena) plugin.
 */
import type { ArchFamilyPlugin } from './types'

export const ssmAndHybridFamily: ArchFamilyPlugin = {
  id: 'ssm_and_hybrid',
  modelTypes: [
    'mamba', 'mamba2', 'falcon_mamba', 'jamba', 'falcon_h1', 'nemotron_h', 'nemotron_h_omni',
    'granitemoehybrid', 'bailing_hybrid', 'lfm2', 'lfm2_moe', 'lfm3',
    'xlstm', 'rwkv6', 'rwkv7', 'recurrent_gemma', 'stripedhyena', 'minimax_m1', 'minimax_text_01',
  ],
  architectures: [
    'MambaForCausalLM', 'Mamba2ForCausalLM', 'JambaForCausalLM', 'FalconH1ForCausalLM',
    'NemotronHForCausalLM', 'Lfm2ForCausalLM', 'Rwkv6ForCausalLM', 'Rwkv7ForCausalLM', 'RecurrentGemmaForCausalLM',
  ],
  applyTextOverrides({ mt, cfg, layers }) {
    const patternRaw = cfg.hybrid_override_pattern ?? cfg.layers_block_type ?? cfg.layer_types
    let layerTypes: string[] | null = Array.isArray(cfg.layer_types) ? cfg.layer_types : null
    if (!layerTypes && mt === 'jamba' && Array.isArray(cfg.layers_block_type)) {
      layerTypes = cfg.layers_block_type
    } else if (!layerTypes && typeof patternRaw === 'string' && patternRaw.length > 0) {
      layerTypes = patternRaw.split('').map((ch: string) =>
        ch === '*' || ch === 'A' ? 'attention' : ch === 'M' || ch === 'S' ? 'ssm' : 'mlp'
      )
    } else if (!layerTypes && mt.startsWith('lfm') && layers) {
      layerTypes = Array.from({ length: layers }, (_, i) => (i % 4 === 2 ? 'full_attention' : 'short_conv'))
    }
    if (!layerTypes && mt === 'jamba' && layers) {
      const period = cfg.attn_layer_period
      const offset = cfg.attn_layer_offset
      if (Number.isInteger(period) && Number.isInteger(offset) && period > 0 && offset >= 0 && offset < period) {
        layerTypes = Array.from({ length: layers }, (_, i) => (i % period === offset ? 'attention' : 'mamba'))
      }
    }
    const isPureSsm = mt === 'mamba' || mt === 'mamba2' || mt === 'falcon_mamba' || mt.startsWith('rwkv') || mt === 'xlstm'
    return {
      normTypeDefault: 'rmsnorm',
      positional: isPureSsm ? 'nope' : 'rope',
      isGatedMlp: true,
      intermediateKeys: ['ssm_cfg_d_inner', 'conv_L_cache'],
      ...(layerTypes ? { layerTypes } : {}),
      diffNote: isPureSsm
        ? `O(1)-state recurrent ${mt.toUpperCase()} selective scan / linear state mixing`
        : `Hybrid multi-operator layer schedule (${mt})`,
    }
  },
}
