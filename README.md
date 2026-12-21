# Pocket TTS 18M REFL — INT8 WASM

A standalone browser package for Kyutai's full `english_18m_refl_2026-10`
checkpoint, including the Mimi encoder for voice cloning. Standard and relaxed
WASM SIMD use the same packed INT8 model. Serve `src/` and `assets/` together
over HTTP. No installation or build step is needed.

## Use in React

Install from GitHub:

```json
{
  "dependencies": {
    "pocket-18m-refl-engine": "github:D3vShoaib/pocket-18m-refl-wasm#v0.4.0"
  }
}
```

After `npm install`, copy `src/` and `assets/` from
`node_modules/pocket-18m-refl-engine/` into your app's `public/pocket-tts/`
directory (or serve them directly from the installed package with your backend).
Keep those directories side by side so the browser can resolve the worker,
model, and voices. Import the module in the browser, for example inside a
button's `onClick` handler. Avoid importing it during server rendering.

```js
const runtime = "/pocket-tts/src/index.js";
let modelPromise;

function getModel() {
  return modelPromise ??= import(/* webpackIgnore: true */ /* @vite-ignore */ runtime)
    .then(({ TTSModel }) => TTSModel.loadModel({ kernel: "simd", threads: 1 }))
    .catch((error) => {
      modelPromise = undefined;
      throw error;
    });
}

export async function speak(text, voice = "alba") {
  // Call from a click so browser playback is permitted.
  const context = new AudioContext();
  try {
    await context.resume();
    const model = await getModel();
    const result = await model.speak(text, { voice });
    const buffer = context.createBuffer(1, result.audio.length, result.sampleRate);
    buffer.copyToChannel(result.audio, 0);
    const source = context.createBufferSource();
    source.buffer = buffer;
    source.connect(context.destination);
    source.onended = () => { void context.close(); };
    source.start();
    return result.words;
  } catch (error) {
    await context.close();
    throw error;
  }
}
```

This example plays the completed take. For live playback, use the `onAudio`
callback or `generateAudioStream` and queue PCM chunks in your player as they
arrive. `voice` can be a preset name or a state returned by
`model.getStateForAudioPrompt(file)`, where `file` is a recording or saved
`.safetensors` from a file input.

## Use with a backend

This build runs inference in a **browser Web Worker**. A Node/Express backend
can host the files while the React client runs synthesis. For example, if
`public/pocket-tts` contains the two directories above:

```js
import express from "express";
import path from "node:path";

const app = express();
app.use((req, res, next) => {
  res.set("Cross-Origin-Opener-Policy", "same-origin");
  res.set("Cross-Origin-Embedder-Policy", "require-corp");
  next();
});
app.use("/pocket-tts", express.static(path.resolve("public/pocket-tts")));
// Mount your app on this origin as well.
app.listen(8095);
```

The headers are needed on the app page and worker responses if you use more
than one thread. The runtime does not run directly in Node as an audio-generation
API. For CPU inference in a server process, use [upstream Pocket TTS][upstream]
with `english_18m_refl_2026-10`; you can exchange `.safetensors` voice states
with this runtime. Kyutai's stock API does not return word timestamps.

## Clone a voice, save it, and generate speech

```js
import { TTSModel, exportModelState } from "./src/index.js";

const model = await TTSModel.loadModel();
try {
  // A File from a browser file input also works.
  const state = await model.getStateForAudioPrompt("./reference.wav");
  const saved = exportModelState(state); // ArrayBuffer in upstream safetensors format

  // You can download saved as a .safetensors file, serve it later by URL,
  // or pass the bytes directly as shown here. Reloading skips audio encoding.
  const restored = await model.getStateForAudioPrompt(saved);
  const { audio, sampleRate, words, truncated } =
    await model.generateAudio(restored, "Hello world!");

  console.table(words);
} finally {
  await model.close();
}
```

`getStateForAudioPrompt` accepts a preset name, URL, `Blob`/`File`, `ArrayBuffer`,
`AudioBuffer`, or mono 24 kHz `Float32Array` PCM. Audio files use the browser's
supported formats (including WAV); recordings are downmixed and resampled as
needed. `truncate: true` uses at most the first 30 seconds of audio. Otherwise
the model supports prompts up to about 62 seconds, including the ending pause.
Reference audio stays in the browser; fetching a supplied remote URL requires
that host to allow the request.

The 27 bundled [presets][voices] load on demand; use `"alba"`, `"marius"`, or
another name from `model.voices`. Saved states from upstream's exact
`english_18m_refl_2026-10` checkpoint are accepted. Exported states are also
readable by upstream. Other checkpoints' states are not interchangeable.

## Stream audio and timings

```js
const runtime = "/pocket-tts/src/index.js";
const { TTSModel } = await import(/* webpackIgnore: true */ /* @vite-ignore */ runtime);
const model = await TTSModel.loadModel();

// Call this from a click; reuse the model across takes.
async function streamSpeech(text, onWord) {
  const context = new AudioContext();
  let playbackEnded;
  try {
    await context.resume();
    const state = await model.getStateForAudioPrompt("marius");
    let next = 0;
    for await (const event of model.generateAudioStream(state, text)) {
      if (event.type === "audio") {
        const buffer = context.createBuffer(1, event.pcm.length, model.sampleRate);
        buffer.copyToChannel(event.pcm, 0);
        const source = context.createBufferSource();
        source.buffer = buffer;
        source.connect(context.destination);
        const start = next > context.currentTime ? next : context.currentTime + 0.025;
        playbackEnded = new Promise((resolve) => { source.onended = resolve; });
        source.start(start);
        next = start + buffer.duration;
      } else if (event.type === "wordEnd") {
        onWord(event); // { type, text, index, start, end } in audio seconds
      } else if (event.type === "done") {
        console.log(event.words); // Final intervals
      }
    }
    await playbackEnded;
  } finally {
    await context.close();
  }
}
```

The stream yields `audio`, `wordStart`, `wordEnd`, and a final `done` event
containing `sampleRate`, `words`, and `truncated`. `generateAudio` returns
the complete 24 kHz mono `Float32Array` PCM plus the same metadata.
`createPocketTTS()` and `model.speak(text, { voice, onAudio, onWordStart, onWord })`
remain available for callback-based integration.

A completed word has `{ text, index, start, end }`. Times are seconds from
the beginning of the take, with 80 ms resolution and zero-based indices.
Use your playback clock to schedule highlighting. Alignment uses calibrated
attention heads from [Pocket TTS Timestamped][timestamps] and decoded audio
activity. Timings are estimates; skipped or truncated words may have no interval.
Set `timestamps: false` for audio only.

## Options

| Where | Options |
| --- | --- |
| `TTSModel.loadModel(options)` | `kernel`: `"simd"` (default), `"relaxed"`, or `"auto"`; `threads`: 1–8 (multiple threads require cross-origin isolation); `temperature`: 0.3; `noiseClamp`: null; `eosThreshold`: −1; `signal`. |
| `getStateForAudioPrompt(source, options)` | `truncate`: false; `signal`. |
| `generateAudio`, `generateAudioStream`, or `speak` | `temperature`, `noiseClamp`, `eosThreshold` can override model defaults. `framesAfterEos` defaults to automatic; each frame is 80 ms. `maxTokens` defaults to 50 (1–240). Also accepts `seed`, `timestamps`, `signal`, and the callbacks above. |

Reuse a loaded model for one operation at a time. Conditioning states are
reusable and generation leaves them intact. Upstream's Python-only in-place
continuation is not exposed. The drifting head always takes one step, and
Pocket TTS doesn't have speaking-rate, pitch, or SSML controls. `close()` shuts
down the worker.

The full [Kyutai checkpoint][model] retains CC BY 4.0. See `NOTICE` for model,
voice, and code attribution.

[model]: https://huggingface.co/kyutai/pocket-tts/tree/db04f0e653473e5c7333c69686ac92b7460b0c1d/languages/english_18m_refl_2026-10
[voices]: https://huggingface.co/kyutai/pocket-tts-without-voice-cloning/tree/a7056f505a4a8ca72d8b5fb1440071d6f1a35739/languages/english_18m_refl_2026-10/embeddings
[timestamps]: https://github.com/dpm63/pocket-tts-timestamped/tree/8be55b237436188b010164fb55af43395fbcd121
[upstream]: https://github.com/kyutai-labs/pocket-tts
