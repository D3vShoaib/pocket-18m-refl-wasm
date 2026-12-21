import { CpuEngine } from "../assets/remote.js";
import { Tokenizer } from "../assets/tokenizer.js";
import { packVoice, saveVoice } from "../assets/voice.js";
import { promptChunks } from "./text.js";
import { WordTiming } from "./timing.js";
import { preparePrompt } from "./audio.js";

export const MODEL_ID = "english_18m_refl_2026-10";
export const SAMPLE_RATE = 24000;

const VOICES = Object.freeze([
  "alba", "anna", "azelma", "bill_boerst", "caro_davy", "charles", "cosette", "daan",
  "eponine", "estelle", "eve", "fantine", "george", "giovanni", "jane", "javert",
  "jean", "juergen", "lola", "marius", "mary", "michael", "paul", "peter_yearsley",
  "rafael", "stuart_bell", "vera",
]);
const voiceStates = new WeakMap();

async function load(url, signal) {
  const response = await fetch(url, { signal });
  if (!response.ok) throw new Error(`Could not load ${url} (HTTP ${response.status}).`);
  return response;
}

function presetUrl(name) {
  return new URL(`../assets/voices/${name}.safetensors`, import.meta.url);
}

async function readPrompt(source, signal) {
  signal?.throwIfAborted();
  let name = null;
  let bytes;
  if (source instanceof ArrayBuffer) bytes = source.slice(0);
  else if (source instanceof Blob) bytes = await source.arrayBuffer();
  else if (typeof source === "string" || source instanceof URL) {
    let url;
    if (VOICES.includes(source)) {
      name = source;
      url = presetUrl(name);
    } else {
      const value = String(source);
      const hf = /^hf:\/\/([^/]+\/[^/]+)\/(.+?)(?:@([^@/]+))?$/u.exec(value);
      url = hf
        ? new URL(`https://huggingface.co/${hf[1]}/resolve/${hf[3] ?? "main"}/${hf[2]}`)
        : new URL(value, globalThis.location?.href ?? import.meta.url);
    }
    bytes = await load(url, signal).then((response) => response.arrayBuffer());
  } else {
    throw new TypeError("Expected a preset name, .safetensors URL, Blob, or ArrayBuffer.");
  }
  signal?.throwIfAborted();
  return { name, bytes };
}

function safetensors(bytes) {
  if (bytes.byteLength < 10) return false;
  const size = new DataView(bytes).getBigUint64(0, true);
  return size <= BigInt(bytes.byteLength - 8) && new Uint8Array(bytes)[8] === 123;
}

function makeState(name, packed, bytes) {
  const state = Object.freeze({ model: MODEL_ID });
  voiceStates.set(state, { name, bytes, packed });
  return state;
}

/** Load a saved voice state without starting an engine. */
export async function getStateForAudioPrompt(source, { signal } = {}) {
  const { name, bytes } = await readPrompt(source, signal);
  if (!safetensors(bytes)) throw new TypeError("Use model.getStateForAudioPrompt() to encode an audio recording.");
  return makeState(name, packVoice(bytes), bytes);
}

/** Return the original upstream-format safetensors data for a loaded voice. */
export function exportModelState(state) {
  const data = voiceStates.get(state);
  if (!data) throw new TypeError("Expected a Pocket voice state.");
  return data.bytes ? data.bytes.slice(0) : saveVoice(data.packed);
}

/** Load the bundled Pocket TTS model in a standalone WASM SIMD worker. */
export async function createPocketTTS({
  kernel = "simd", threads = 1, temperature: defaultTemperature = 0.3,
  noiseClamp: defaultNoiseClamp = null, eosThreshold: defaultEosThreshold = -1,
  signal,
} = {}) {
  signal?.throwIfAborted();
  if (!["auto", "simd", "relaxed"].includes(kernel)) throw new TypeError("Unknown WASM kernel variant.");
  if (!Number.isInteger(threads) || threads < 1 || threads > 8) throw new TypeError("threads must be an integer from 1 to 8.");
  validateSampling(defaultTemperature, defaultNoiseClamp, defaultEosThreshold);
  const [model, tokenizerData, alba] = await Promise.all([
    load(new URL("../assets/pocket-18m-refl.int8.bin", import.meta.url), signal).then((r) => r.arrayBuffer()),
    load(new URL("../assets/pocket-tokenizer.json", import.meta.url), signal).then((r) => r.json()),
    getStateForAudioPrompt("alba", { signal }),
  ]);
  signal?.throwIfAborted();
  const tokenizer = new Tokenizer(tokenizerData);
  const worker = await CpuEngine.start(model, threads, kernel);
  try {
    signal?.throwIfAborted();
    await worker.synthesize([], "alba", { latents: voiceStates.get(alba).packed });
    signal?.throwIfAborted();
  } catch (error) {
    await worker.close();
    throw error;
  }
  let closed = false;
  let busy = false;
  const modelInstance = {
    model: MODEL_ID,
    sampleRate: SAMPLE_RATE,
    defaultVoice: "alba",
    voices: VOICES,
    backend: { name: "wasm", simd: worker.simd, threads: worker.threads, precision: "int8" },
    async getStateForAudioPrompt(source, { signal, truncate = false } = {}) {
      if (closed) throw new Error("This engine is closed.");
      if (busy) throw new Error("Pocket TTS is already busy.");
      signal?.throwIfAborted();
      busy = true;
      try {
        let audio = source;
        if (!(source instanceof Float32Array) && !(source instanceof AudioBuffer)) {
          const { name, bytes } = await readPrompt(source, signal);
          if (safetensors(bytes)) return makeState(name, packVoice(bytes), bytes);
          audio = bytes;
        }
        const pcm = await preparePrompt(audio, truncate);
        signal?.throwIfAborted();
        const packed = await worker.encodeVoice(pcm, signal);
        return makeState(null, packed);
      } finally {
        busy = false;
      }
    },
    generateAudio(state, text, options) {
      return modelInstance.speak(text, { ...options, voice: state });
    },
    generateAudioStream(state, text, options) {
      return streamAudio(modelInstance, state, text, options);
    },
    async speak(text, {
      voice = "alba", seed = 1, temperature = defaultTemperature, timestamps = true,
      noiseClamp = defaultNoiseClamp, eosThreshold = defaultEosThreshold, maxTokens = 50, framesAfterEos,
      onAudio, onWordStart, onWord, signal: sig,
    } = {}) {
      if (closed) throw new Error("This engine is closed.");
      if (busy) throw new Error("Pocket TTS is already busy.");
      if (typeof text !== "string") throw new TypeError("text must be a string.");
      if (!Number.isInteger(seed)) throw new TypeError("seed must be an integer.");
      validateSampling(temperature, noiseClamp, eosThreshold);
      if (!Number.isInteger(maxTokens) || maxTokens < 1 || maxTokens > 240) {
        throw new TypeError("maxTokens must be an integer from 1 to 240.");
      }
      if (framesAfterEos != null && (!Number.isSafeInteger(framesAfterEos) || framesAfterEos < 0 || framesAfterEos > 768)) {
        throw new TypeError("framesAfterEos must be an integer from 0 to 768.");
      }
      const named = typeof voice === "string";
      if (named ? !VOICES.includes(voice) : !voiceStates.has(voice)) {
        throw new Error("Unknown Pocket TTS voice. Use an engine.voices name or an imported voice state.");
      }
      sig?.throwIfAborted();
      busy = true;
      try {
        const data = named
          ? (worker.hasVoice(voice) ? null : voiceStates.get(await getStateForAudioPrompt(voice, { signal: sig })))
          : voiceStates.get(voice);
        const name = named ? voice : data.name;
        if (name !== null && !worker.hasVoice(name)) {
          await worker.synthesize([], name, { latents: data.packed });
        }
        sig?.throwIfAborted();
        if (closed) throw new Error("This engine is closed.");
        const chunks = [];
        const timedWords = [];
        let wordIndex = 0;
        let samples = 0;
        let truncated = false;
        let callbackFailed = false;
        let callbackError;
        for (const chunk of promptChunks(text, tokenizer, maxTokens)) {
          sig?.throwIfAborted();
          const { ids, words } = chunk;
          const timing = timestamps && !chunk.skipAlignment
            ? new WordTiming(
              chunk, tokenizer, wordIndex, samples,
              (word) => {
                onWordStart?.({ ...word });
                sig?.throwIfAborted();
              },
              (word) => {
                timedWords.push(word);
                onWord?.({ ...word });
                sig?.throwIfAborted();
              },
            )
            : null;
          const result = await worker.synthesize(ids, name, {
            seed: seed++, temperature, words, timestamps: Boolean(timing?.wordUnits.length),
            noiseClamp: noiseClamp ?? undefined, eosThreshold, framesAfterEos: framesAfterEos ?? undefined,
            latents: name === null ? data.packed : undefined,
            cancelled: () => callbackFailed || sig?.aborted,
            onChunk(pcm, scores) {
              chunks.push(pcm);
              samples += pcm.length;
              try {
                if (scores) timing.addAudio(pcm, scores);
                if (sig?.aborted) return;
                onAudio?.(pcm);
              } catch (error) {
                callbackFailed = true;
                callbackError = error;
              }
            },
          });
          sig?.throwIfAborted();
          if (callbackFailed) throw callbackError;
          timing?.finish();
          wordIndex += timing?.wordUnits.length ?? 0;
          sig?.throwIfAborted();
          truncated ||= result?.truncated === true;
        }
        const audio = new Float32Array(samples);
        let offset = 0;
        for (const chunk of chunks) {
          audio.set(chunk, offset);
          offset += chunk.length;
        }
        return { audio, sampleRate: SAMPLE_RATE, truncated, words: timedWords };
      } finally {
        busy = false;
      }
    },
    async close() {
      closed = true;
      await worker.close();
    },
  };
  return modelInstance;
}

export const TTSModel = Object.freeze({ loadModel: createPocketTTS });

async function* streamAudio(engine, state, text, { signal, onAudio, onWordStart, onWord, ...options } = {}) {
  const stop = new AbortController();
  const combined = signal ? AbortSignal.any([signal, stop.signal]) : stop.signal;
  let wake;
  let done = false;
  let failure;
  let pending = [];
  const send = (event) => { pending.push(event); wake?.(); };
  const task = engine.generateAudio(state, text, {
    ...options, signal: combined,
    onAudio: (pcm) => { onAudio?.(pcm); send({ type: "audio", pcm }); },
    onWordStart: (word) => { onWordStart?.(word); send({ type: "wordStart", ...word }); },
    onWord: (word) => { onWord?.(word); send({ type: "wordEnd", ...word }); },
  }).then(
    (speech) => { send({ type: "done", sampleRate: speech.sampleRate, words: speech.words, truncated: speech.truncated }); },
    (error) => { failure = error; },
  ).finally(() => { done = true; wake?.(); });
  try {
    while (!done || pending.length) {
      combined.throwIfAborted();
      if (!pending.length) await new Promise((resolve) => { wake = resolve; });
      const batch = pending;
      pending = [];
      for (const event of batch) {
        combined.throwIfAborted();
        yield event;
      }
    }
    if (failure) throw failure;
  } finally {
    stop.abort();
    await task;
  }
}

function validateSampling(temperature, noiseClamp, eosThreshold) {
  if (!Number.isFinite(temperature) || temperature < 0 || !Number.isFinite(Math.fround(temperature))) {
    throw new TypeError("temperature must be finite and non-negative.");
  }
  if (noiseClamp !== null && (!Number.isFinite(noiseClamp) || !Number.isFinite(Math.fround(noiseClamp)) || Math.fround(noiseClamp) <= 0)) {
    throw new TypeError("noiseClamp must be null or a finite positive number.");
  }
  if (!Number.isFinite(eosThreshold) || !Number.isFinite(Math.fround(eosThreshold))) {
    throw new TypeError("eosThreshold must be finite.");
  }
}
