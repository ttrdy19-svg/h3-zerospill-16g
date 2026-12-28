#!/usr/bin/env node
'use strict';

/**
 * H3-ZeroSpill 16G — Portable 3-Phase Batch Runner for 16GB Consumer GPUs (RTX 5060 Ti / 40xx / L4).
 *
 * Eliminates DiT <-> VAE reload thrashing across PCIe 3.0/4.0 x8 by executing a multi-shot batch in phases:
 *   Phase 1+2: Encode + DiT denoise ALL scenes to `.latent.safetensors` (using baked NVFP4/INT4, --lora none).
 *   Phase 3  : Sequentially `tela decode` ALL saved latents using A/B-verified `vae-video-dec=int8`.
 *
 * Usage:
 *   TELA_BIN=tela TELA_MODELS=/path/to/tela/models COMFYUI_MODELS=/path/to/comfy/models \
 *     node scripts/h3_phase_batch_runner.cjs --batch shots.json --preset 1080p-2stage
 */
const fs = require('node:fs');
const path = require('node:path');
const { spawnSync } = require('node:child_process');

const PRESETS = Object.freeze({
  '544p': { width: 960, height: 544, upscale: null },
  '720p-native': { width: 1280, height: 736, upscale: null },
  '720p-2stage': { width: 960, height: 544, upscale: '1280x736' },
  '1080p-2stage': { width: 960, height: 544, upscale: '1920x1088' },
  '1080p-hq-2stage': { width: 1280, height: 736, upscale: '1920x1088' },
});

function snapH3Frames(seconds = 8, fps = 24) {
  const raw = Math.max(5, Math.round(Number(seconds) * fps));
  const rem = (raw - 5) % 17;
  return Math.min(362, Math.max(5, rem === 0 ? raw : raw + (17 - rem)));
}

function runBatch({
  shots,
  preset = '720p-2stage',
  checkpoint,
  textEncoder = '',
  latentUpscaler = '',
  vaeQuant = 'int8',
  ditQuant = 'nvfp4',
  telaBin = process.env.TELA_BIN || 'tela',
}) {
  const cfg = PRESETS[preset] || PRESETS['720p-2stage'];
  const env = { ...process.env, TELA_OVERWRITE: '1' };
  const latents = [];

  // Phase 1 + 2: Render all scenes to latents without touching Video VAE decode
  for (const shot of shots) {
    const outMp4 = path.resolve(shot.out);
    fs.mkdirSync(path.dirname(outMp4), { recursive: true });
    const stem = path.basename(outMp4, path.extname(outMp4));
    const promptFile = path.join(path.dirname(outMp4), `${stem}.prompt.txt`);
    const latentFile = path.join(path.dirname(outMp4), `${stem}.latent.safetensors`);
    fs.writeFileSync(promptFile, String(shot.prompt || '').trim(), 'utf8');

    const args = [
      'render',
      '--checkpoint', checkpoint,
      '--lora', 'none',
      ...(textEncoder ? ['--text-encoder', textEncoder] : []),
      '--prompt', `@${promptFile}`,
      '--width', String(cfg.width),
      '--height', String(cfg.height),
      '--frames', String(snapH3Frames(shot.seconds || 8)),
      '--seed', String(shot.seed ?? 42),
      '--steps', String(shot.steps ?? 8),
      '--sampler', 'euler',
      '--shift', '6/3',
      '--audio', shot.audio || 'none',
      '--quant', `dit=${ditQuant}`,
      '--quant', 'attn=fp4',
      '--refiner-residency', 'host',
      '--spark', 'on',
      '--cuda-graph', 'auto',
      '--preview', 'off',
      '-o', latentFile,
    ];
    for (const ref of (shot.refs || [])) args.push('--ref', `${ref}:match`);
    if (cfg.upscale && latentUpscaler) args.push('--latent-upscaler', `${latentUpscaler}:size=${cfg.upscale}`);

    const t0 = Date.now();
    const r = spawnSync(telaBin, args, { env, stdio: 'inherit', windowsHide: true });
    if (r.status !== 0) throw new Error(`Phase 2 DiT failed on ${stem} (exit ${r.status})`);
    latents.push({ stem, outMp4, latentFile, promptFile, ditSec: ((Date.now() - t0) / 1000).toFixed(1) });
  }

  // Phase 3: Decode all saved latents sequentially with INT8 ConvRot VAE
  const summary = [];
  for (const item of latents) {
    const t1 = Date.now();
    const r = spawnSync(telaBin, [
      'decode', item.latentFile, '-o', item.outMp4,
      '--quant', `vae-video-dec=${vaeQuant}`,
      '--crf', '16', '--video-codec', 'libx264', '--pix-fmt', 'yuv420p',
    ], { env, stdio: 'inherit', windowsHide: true });
    if (r.status !== 0) throw new Error(`Phase 3 VAE failed on ${item.stem} (exit ${r.status})`);
    fs.rmSync(item.latentFile, { force: true });
    fs.rmSync(item.promptFile, { force: true });
    summary.push({ id: item.stem, out: item.outMp4, ditSec: Number(item.ditSec), vaeSec: Number(((Date.now() - t1) / 1000).toFixed(1)) });
  }
  return summary;
}

if (require.main === module) {
  const argv = process.argv.slice(2);
  const getArg = k => { const i = argv.indexOf(k); return i >= 0 ? argv[i + 1] : ''; };
  const batchFile = getArg('--batch');
  const checkpoint = getArg('--checkpoint');
  if (!batchFile || !checkpoint) {
    console.error('Usage: node scripts/h3_phase_batch_runner.cjs --batch shots.json --checkpoint <baked.safetensors> [--preset 720p-2stage|1080p-2stage] [--latent-upscaler <path>] [--text-encoder <path>]');
    process.exit(1);
  }
  const shots = JSON.parse(fs.readFileSync(path.resolve(batchFile), 'utf8'));
  const res = runBatch({
    shots,
    preset: getArg('--preset') || '720p-2stage',
    checkpoint: path.resolve(checkpoint),
    textEncoder: getArg('--text-encoder') ? path.resolve(getArg('--text-encoder')) : '',
    latentUpscaler: getArg('--latent-upscaler') ? path.resolve(getArg('--latent-upscaler')) : '',
    vaeQuant: getArg('--vae-quant') || 'int8',
    ditQuant: getArg('--dit-quant') || 'nvfp4',
  });
  console.log(JSON.stringify({ ok: true, results: res }, null, 2));
}

module.exports = { PRESETS, snapH3Frames, runBatch };
