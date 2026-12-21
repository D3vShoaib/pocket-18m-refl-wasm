const RATE = 24000;
const SHORT_LIMIT = 30 * RATE;
const LONG_LIMIT = 781 * 1920 - 1920;

export async function preparePrompt(source, truncate) {
  let audio = source;
  if (source instanceof ArrayBuffer) {
    audio = await new OfflineAudioContext(1, 1, RATE).decodeAudioData(source);
  }
  let mono;
  if (audio instanceof Float32Array) {
    mono = audio.subarray(0, truncate ? SHORT_LIMIT : audio.length);
  } else if (audio instanceof AudioBuffer) {
    const length = truncate ? Math.min(audio.length, 30 * audio.sampleRate) : audio.length;
    if (length * RATE / audio.sampleRate > LONG_LIMIT) throw new RangeError("Voice prompt is too long; pass truncate: true.");
    mono = new Float32Array(length);
    for (let c = 0; c < audio.numberOfChannels; c++) {
      const channel = audio.getChannelData(c);
      for (let i = 0; i < length; i++) mono[i] += channel[i] / audio.numberOfChannels;
    }
    if (audio.sampleRate !== RATE && mono.length) {
      const context = new OfflineAudioContext(1, Math.ceil(length * RATE / audio.sampleRate), RATE);
      const input = context.createBuffer(1, length, audio.sampleRate);
      input.copyToChannel(mono, 0);
      const node = context.createBufferSource();
      node.buffer = input;
      node.connect(context.destination);
      node.start();
      mono = (await context.startRendering()).getChannelData(0);
    }
  } else {
    throw new TypeError("Expected encoded audio, an AudioBuffer, or mono 24 kHz Float32Array PCM.");
  }
  if (!mono.length || mono.some((value) => !Number.isFinite(value))) throw new TypeError("Invalid voice prompt audio.");
  if (mono.length > LONG_LIMIT) throw new RangeError("Voice prompt is too long; pass truncate: true.");

  // Match upstream end_on_pause: trim below peak -35 dB in 20 ms windows,
  // fade out the final window, then add one 80 ms frame of silence.
  const window = 480;
  const frames = Math.floor(mono.length / window);
  if (!frames) return new Float32Array(mono);
  const energy = new Float64Array(frames);
  let peak = 0;
  for (let i = 0; i < frames; i++) {
    let sum = 0;
    for (let j = i * window; j < (i + 1) * window; j++) sum += mono[j] ** 2;
    energy[i] = Math.sqrt(sum / window) + 1e-12;
    peak = Math.max(peak, energy[i]);
  }
  let last = frames - 1;
  while (energy[last] <= peak * 10 ** (-35 / 20)) last--;
  const end = (last + 1) * window;
  const prompt = new Float32Array(end + 1920);
  prompt.set(mono.subarray(0, end));
  for (let i = 0; i < window; i++) prompt[end - window + i] *= 1 - i / (window - 1);
  return prompt;
}
