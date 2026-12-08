// Sirius Lyrics Extractor: Whisper speech-to-text running in a Web Worker.
// The page sends 16 kHz mono audio; this worker loads the model once (the browser caches it)
// and transcribes the song piece by piece, posting lines back as they are ready.
import { pipeline, env, Tensor } from 'https://cdn.jsdelivr.net/npm/@huggingface/transformers@4.3.2';

env.allowLocalModels = false;
env.useBrowserCache = true;

const SR = 16000;
const MODELS = {
  tiny:  'onnx-community/whisper-tiny_timestamped',
  base:  'onnx-community/whisper-base_timestamped',
  small: 'onnx-community/whisper-small_timestamped',
  turbo: 'onnx-community/whisper-large-v3-turbo_timestamped', // GPU only
};

let asr = null, asrKey = '', device = '', cancelled = false;
const post = (type, data = {}) => self.postMessage({ type, ...data });

async function gpuInfo() {
  try {
    if (!self.navigator?.gpu) return null;
    const adapter = await navigator.gpu.requestAdapter();
    if (!adapter) return null;
    return { f16: adapter.features.has('shader-f16') };
  } catch { return null; }
}

// The library looks the encoder up as "encoder_model" when loading but as "model" when sizing the
// download, so give it under both names (otherwise the progress bar counts the 2.5 GB full encoder).
function dtypeFor(dev, size, gpu) {
  const d = dtypeFor0(dev, size, gpu);
  return { ...d, model: d.encoder_model };
}
function dtypeFor0(dev, size, gpu) {
  if (dev === 'wasm') return { encoder_model: 'q8', decoder_model_merged: 'q8' };
  // Large v3 Turbo: 4-bit weights keep the download near 560–760 MB (full precision would be 3 GB).
  if (size === 'turbo') return gpu?.f16 ? { encoder_model: 'q4f16', decoder_model_merged: 'q4f16' } : { encoder_model: 'q4', decoder_model_merged: 'q4' };
  // WebGPU: full-precision encoder (fp16 for the bigger model when the GPU supports it), 4-bit decoder.
  const enc = size === 'small' && gpu?.f16 ? 'fp16' : 'fp32';
  return { encoder_model: enc, decoder_model_merged: 'q4' };
}

async function load(size, wantGpu) {
  const gpu = wantGpu ? await gpuInfo() : null;
  if (size === 'turbo' && !gpu) throw new Error('The Extra Large model needs a graphics card (WebGPU). Please choose Large.');
  const tries = size === 'turbo' ? ['webgpu'] : gpu ? ['webgpu', 'wasm'] : ['wasm'];
  for (const dev of tries) {
    const key = size + '|' + dev;
    if (asr && asrKey === key) return;
    if (asr) { try { await asr.dispose(); } catch {} asr = null; }
    try {
      post('load', { stage: 'start', device: dev });
      asr = await pipeline('automatic-speech-recognition', MODELS[size], {
        device: dev,
        dtype: dtypeFor(dev, size, gpu),
        progress_callback: p => {
          if (p.status === 'progress_total') post('load', { stage: 'progress', loaded: p.loaded, total: p.total, progress: p.progress });
        },
      });
      asrKey = key; device = dev;
      post('load', { stage: 'ready', device: dev });
      return;
    } catch (err) {
      console.warn('Model load failed on ' + dev, err);
      asr = null;
      if (dev === tries[tries.length - 1]) throw err;
    }
  }
}

// ---- Split the song into pieces under 30 s, cutting at the quietest moment near each boundary ----
function rmsFrames(audio, hop) {
  const n = Math.floor(audio.length / hop), out = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    let s = 0; const o = i * hop;
    for (let j = 0; j < hop; j++) { const v = audio[o + j]; s += v * v; }
    out[i] = Math.sqrt(s / hop);
  }
  return out;
}

function makePieces(audio) {
  const hop = SR / 20; // 50 ms frames
  const rms = rmsFrames(audio, hop);
  const pieces = [];
  let start = 0;
  const minLen = 18 * SR, maxLen = 28 * SR;
  while (start < audio.length) {
    if (audio.length - start <= maxLen) { pieces.push([start, audio.length]); break; }
    const a = Math.floor((start + minLen) / hop), b = Math.floor((start + maxLen) / hop);
    let best = b, bestV = Infinity;
    for (let f = a; f < b; f++) {
      // smooth over 3 frames so one quiet click does not win
      const v = (rms[f - 1] ?? rms[f]) + rms[f] + (rms[f + 1] ?? rms[f]);
      if (v < bestV) { bestV = v; best = f; }
    }
    const end = best * hop;
    pieces.push([start, end]);
    start = end;
  }
  return pieces.map(([s, e]) => {
    let sum = 0; for (let i = s; i < e; i += 64) sum += audio[i] * audio[i];
    return { s, e, energy: Math.sqrt(sum / ((e - s) / 64)) };
  });
}

// ---- Language detection (the library would otherwise assume English) ----
async function detectLanguage(audio, pieces) {
  const model = asr.model, cfg = model.generation_config;
  const langIds = Object.entries(cfg.lang_to_id || {});
  if (!langIds.length) return null;
  const picks = [...pieces].sort((x, y) => y.energy - x.energy).slice(0, 3);
  const score = new Map();
  for (const p of picks) {
    const { input_features } = await asr.processor(audio.subarray(p.s, p.e));
    const ids = new Tensor('int64', BigInt64Array.from([BigInt(cfg.decoder_start_token_id)]), [1, 1]);
    const out = await model({ input_features, decoder_input_ids: ids });
    const logits = out.logits.data;
    let max = -Infinity; for (const [, id] of langIds) max = Math.max(max, logits[id]);
    let z = 0; const probs = langIds.map(([tok, id]) => { const e = Math.exp(logits[id] - max); z += e; return [tok, e]; });
    for (const [tok, e] of probs) score.set(tok, (score.get(tok) || 0) + e / z);
  }
  let best = null, bestV = -1;
  for (const [tok, v] of score) if (v > bestV) { bestV = v; best = tok; }
  return best ? best.replace(/[<|>]/g, '') : null;
}

// ---- Clean-up of common Whisper slips on music ----
const JUNK = /^(?:[\s♪♫♬#*.,\-–—_~()\[\]]|music|instrumental|applause|silence)*$/i;
const PHANTOM = /(thanks? (you )?for watching|subscribe to|subtitles? by|amara\.org|transcribed by|copyright)/i;
const isJunk = t => !t || JUNK.test(t) || PHANTOM.test(t);

async function transcribe({ audio, size, language, words, gpu }) {
  cancelled = false;
  const t0 = performance.now();
  await load(size, gpu);
  post('load', { stage: 'done', device, ms: performance.now() - t0 });

  const pieces = makePieces(audio);
  let lang = language || null;
  if (!lang) {
    post('progress', { done: 0, total: pieces.length, note: 'Detecting language…' });
    try { lang = await detectLanguage(audio, pieces); } catch (e) { console.warn('Language detection failed', e); lang = 'en'; }
    post('language', { language: lang });
  }

  const t1 = performance.now();
  // Ignore pieces that are near silence (fade-ins, gaps) to avoid made-up text.
  const loudest = Math.max(...pieces.map(p => p.energy), 1e-6);
  for (let i = 0; i < pieces.length; i++) {
    if (cancelled) { post('cancelled'); return; }
    const p = pieces[i];
    post('progress', { done: i, total: pieces.length, note: '' });
    if (p.energy < loudest * 0.02) continue;
    const off = p.s / SR, dur = (p.e - p.s) / SR;
    const out = await asr(audio.subarray(p.s, p.e), {
      language: lang, task: 'transcribe',
      return_timestamps: words ? 'word' : true,
    });
    const chunks = (out.chunks || []).map(c => {
      const [a, b] = c.timestamp || [0, dur];
      return { text: c.text, start: off + Math.max(0, a ?? 0), end: off + Math.min(dur, b ?? dur) };
    });
    if (words) post('words', { words: chunks.filter(c => c.text.trim()), pieceEnd: off + dur });
    else post('segments', { segments: chunks.filter(c => !isJunk(c.text.trim())) });
  }
  post('progress', { done: pieces.length, total: pieces.length, note: '' });
  post('finished', { device, language: lang, ms: performance.now() - t1, seconds: audio.length / SR });
}

self.onmessage = async e => {
  const m = e.data;
  if (m.type === 'cancel') { cancelled = true; return; }
  if (m.type === 'probe') { const g = await gpuInfo(); post('probe', { gpu: !!g, f16: !!g?.f16 }); return; }
  if (m.type === 'run') {
    try { await transcribe(m); }
    catch (err) { console.error(err); post('error', { message: String(err?.message || err) }); }
  }
};
