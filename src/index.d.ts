export const MODEL_ID: "english_18m_refl_2026-10";
export const SAMPLE_RATE: 24000;

export interface PocketTTSOptions {
  kernel?: "auto" | "simd" | "relaxed";
  threads?: number;
  temperature?: number;
  noiseClamp?: number | null;
  eosThreshold?: number;
  signal?: AbortSignal;
}

declare const voiceStateBrand: unique symbol;
export interface VoiceState {
  readonly model: typeof MODEL_ID;
  readonly [voiceStateBrand]: true;
}

/** Load a preset or an upstream .safetensors voice state for this checkpoint. */
export function getStateForAudioPrompt(
  source: string | URL | Blob | ArrayBuffer,
  options?: { signal?: AbortSignal },
): Promise<VoiceState>;

/** Return an independent copy of the upstream safetensors file. */
export function exportModelState(state: VoiceState): ArrayBuffer;

export interface SpeakOptions {
  voice?: string | VoiceState;
  seed?: number;
  temperature?: number;
  noiseClamp?: number | null;
  eosThreshold?: number;
  /** Defaults to automatic. Each frame is 80 ms. */
  framesAfterEos?: number | null;
  /** Maximum tokens per text chunk, from 1 to 240. Defaults to 50. */
  maxTokens?: number;
  /** Capture word timings (default true). */
  timestamps?: boolean;
  onAudio?: (pcm: Float32Array) => void;
  onWordStart?: (word: WordStart) => void;
  onWord?: (word: TimedWord) => void;
  signal?: AbortSignal;
}

export interface WordStart {
  text: string;
  /** Zero-based position in the input's spoken words. */
  index: number;
  /** Seconds from the start of the take. */
  start: number;
}

export interface TimedWord extends WordStart {
  /** Seconds from the start of the take. */
  end: number;
}

export interface Speech {
  audio: Float32Array;
  sampleRate: 24000;
  /** At least one text chunk reached its generation limit without completing its EOS tail. */
  truncated: boolean;
  words: TimedWord[];
}

export type VoicePrompt = string | URL | Blob | ArrayBuffer | AudioBuffer | Float32Array;

export type SpeechEvent =
  | { type: "audio"; pcm: Float32Array }
  | ({ type: "wordStart" } & WordStart)
  | ({ type: "wordEnd" } & TimedWord)
  | ({ type: "done" } & Omit<Speech, "audio">);

export interface PocketTTSEngine {
  readonly model: typeof MODEL_ID;
  readonly sampleRate: typeof SAMPLE_RATE;
  readonly defaultVoice: "alba";
  readonly voices: readonly string[];
  readonly backend: { name: "wasm"; simd: "simd" | "relaxed"; threads: number; precision: "int8" };
  /** Encode a recording, or load a preset or an upstream safetensors state. */
  getStateForAudioPrompt(source: VoicePrompt, options?: {
    /** Limit the reference audio to its first 30 seconds. */
    truncate?: boolean;
    signal?: AbortSignal;
  }): Promise<VoiceState>;
  generateAudio(state: VoiceState, text: string, options?: Omit<SpeakOptions, "voice">): Promise<Speech>;
  generateAudioStream(
    state: VoiceState, text: string, options?: Omit<SpeakOptions, "voice">,
  ): AsyncGenerator<SpeechEvent, void, void>;
  speak(text: string, options?: SpeakOptions): Promise<Speech>;
  close(): Promise<void>;
}

export function createPocketTTS(options?: PocketTTSOptions): Promise<PocketTTSEngine>;
export const TTSModel: Readonly<{ loadModel: typeof createPocketTTS }>;
