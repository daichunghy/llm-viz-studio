import { expect, it } from 'vitest'
import { compileModelScene } from '../index'
import { loadModelEvidence } from '../evidence/loader'

const header = new TextEncoder().encode(
  JSON.stringify({ 'conv.weight': { dtype: 'BF16', shape: [8, 8], data_offsets: [0, 128] } })
)
const bytes = new ArrayBuffer(header.length + 8)
new DataView(bytes).setBigUint64(0, BigInt(header.length), true)
new Uint8Array(bytes).set(header, 8)

it.each([
  { label: 'missing', vae: ['diffusers', 'AutoencoderKL'], serveVae: false, expected: 'partial' },
  { label: 'complete', vae: ['diffusers', 'AutoencoderKL'], serveVae: true, expected: 'verified' },
  { label: 'disabled', vae: [null, null], serveVae: false, expected: 'verified' },
])('reports accurate Diffusers inventory coverage when VAE is $label', async scenario => {
  const attemptedVae: string[] = []
  const fetchFn: typeof fetch = async (input, init) => {
    const url = String(input)
    if (url.includes('/vae/')) attemptedVae.push(url)
    if (url.endsWith('/model_index.json')) {
      return new Response(JSON.stringify({
        _class_name: 'StableDiffusionPipeline',
        unet: ['diffusers', 'UNet2DConditionModel'],
        vae: scenario.vae,
        scheduler: ['diffusers', 'EulerDiscreteScheduler'],
      }), { status: 200 })
    }
    if (
      url.endsWith('/unet/diffusion_pytorch_model.safetensors') ||
      (scenario.serveVae && url.endsWith('/vae/diffusion_pytorch_model.safetensors'))
    ) {
      const range = /^bytes=(\d+)-(\d+)$/.exec((init?.headers as Record<string, string>)?.Range ?? '')
      if (!range) throw new Error('Fixture only serves requested header bytes')
      return {
        ok: true, status: 206,
        arrayBuffer: async () => bytes.slice(Number(range[1]), Number(range[2]) + 1),
      } as Response
    }
    return new Response('Not Found', { status: 404 })
  }
  const evidence = await loadModelEvidence(`offline/model-${scenario.label}`, { fetchFn })
  const inventory = evidence.inventory
  expect(inventory.coverage.confidence).toBe(scenario.expected)
  expect(inventory.coverage.missingWeightComponents ?? []).toEqual(scenario.label === 'missing' ? ['vae'] : [])
  expect(inventory.coverage.shardsNotInspected).toBe(0)
  expect(inventory.tensors.length).toBe(scenario.serveVae ? 2 : 1)
  if (scenario.label === 'disabled') expect(attemptedVae).toHaveLength(0)
  if (scenario.label === 'missing') {
    const scene = compileModelScene(evidence)
    expect(scene.archSpec.param_source).toBe('partial')
    expect(inventory.note).toContain('vae')
  }
})
