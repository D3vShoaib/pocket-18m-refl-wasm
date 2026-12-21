// Two independently normalized attention heads, reduced onto the lexical and
// punctuation spans of the spoken prompt. See NOTICE for the alignment source.
const WORD = /[\p{L}\p{N}][\p{L}\p{N}\p{M}]*(?:[-'’][\p{L}\p{N}][\p{L}\p{N}\p{M}]*)*/gu;
const BYTE = /^<0x[\dA-Fa-f]{2}>$/u;
const encoder = new TextEncoder();
const FRAME = 1920;
const SAMPLE_RATE = 24000;
const HEADS = 2;

function tokenLayout({ input, display, syntheticFrom, ids }, tokenizer) {
  const units = [];
  const displayWords = Array.from(display.matchAll(WORD), (match) => match[0]);
  let cursor = 0;
  let word = 0;
  const addPunctuation = (start, end) => {
    for (const match of input.slice(start, end).matchAll(/\S+/gu)) {
      const from = start + match.index;
      units.push({ from, to: from + match[0].length, synthetic: from >= syntheticFrom });
    }
  };
  for (const match of input.matchAll(WORD)) {
    addPunctuation(cursor, match.index);
    cursor = match.index + match[0].length;
    units.push({ from: match.index, to: cursor, text: displayWords[word++] ?? match[0] });
  }
  addPunctuation(cursor, input.length);
  const bytesAt = (position) => 1 + encoder.encode(input.slice(0, position)).length;
  const byByte = new Int16Array(bytesAt(input.length)).fill(-1);
  // The leading metaspace is represented by one space here; every later
  // metaspace also represents one original ASCII space.
  units.forEach(({ from, to }, i) => byByte.fill(i, bytesAt(from), bytesAt(to)));
  let at = 0;
  const mapping = ids.map((id) => {
    const piece = tokenizer.pieces[id];
    const length = BYTE.test(piece) ? 1 : encoder.encode(piece.replaceAll("▁", " ")).length;
    const counts = new Map();
    let total = 0;
    for (let i = at; i < at + length; i++) {
      const unit = byByte[i];
      if (unit !== undefined && unit >= 0) {
        counts.set(unit, (counts.get(unit) ?? 0) + 1);
        total++;
      }
    }
    at += length;
    return [...counts].map(([unit, count]) => [unit, count / total]);
  });
  return { units, mapping };
}

export class WordTiming {
  constructor(chunk, tokenizer, index, startSample, onStart, onEnd) {
    const { units, mapping } = tokenLayout(chunk, tokenizer);
    this.units = units;
    this.mapping = mapping;
    this.wordUnits = units.flatMap((unit, i) => unit.text === undefined ? [] : [i]);
    this.index = index;
    this.sample = startSample;
    this.onStart = onStart;
    this.onEnd = onEnd;
    this.next = 0;
    this.open = null;
    this.scores = new Float64Array(units.length);
    this.probability = new Float64Array(mapping.length);
  }

  addAudio(pcm, logits) {
    const { mapping, probability, scores } = this;
    let at = 0;
    for (let from = 0; from < pcm.length; from += FRAME) {
      const end = Math.min(from + FRAME, pcm.length);
      let energy = 0;
      for (let i = from; i < end; i++) energy += pcm[i] * pcm[i];
      scores.fill(0);
      for (let head = 0; head < HEADS; head++) {
        let max = -Infinity;
        for (let token = 0; token < mapping.length; token++) max = Math.max(max, logits[at + token]);
        let sum = 0;
        for (let token = 0; token < mapping.length; token++) {
          const value = Math.exp(logits[at + token] - max);
          probability[token] = value;
          sum += value;
        }
        at += mapping.length;
        for (let token = 0; token < mapping.length; token++) {
          for (const [unit, fraction] of mapping[token]) {
            scores[unit] += fraction * probability[token] / (sum * HEADS);
          }
        }
      }
      this.processFrame(energy > 1e-6 * (end - from));
      this.sample += end - from;
    }
  }

  processFrame(voiced) {
    const { wordUnits, scores } = this;
    if (!this.open) {
      if (voiced && this.next < wordUnits.length) this.startWord();
      return;
    }
    const current = wordUnits[this.next - 1];
    const currentScore = scores[current];
    if (!voiced) {
      if (scores.subarray(current + 1).some((score) => score > currentScore)
          || (this.next === wordUnits.length && this.units.slice(current + 1).every((unit) => unit.synthetic))) {
        this.finish();
      }
      return;
    }
    if (this.next < wordUnits.length &&
        (scores[wordUnits[this.next]] > currentScore ||
         (currentScore < 0.001 && wordUnits.slice(this.next + 1).some((unit) => scores[unit] > currentScore)))) {
      this.finish();
      this.startWord();
    }
  }

  startWord() {
    const unit = this.units[this.wordUnits[this.next]];
    this.open = { text: unit.text, index: this.index + this.next++, start: this.sample / SAMPLE_RATE };
    this.onStart(this.open);
  }

  finish() {
    if (!this.open) return;
    this.onEnd({ ...this.open, end: this.sample / SAMPLE_RATE });
    this.open = null;
  }
}
