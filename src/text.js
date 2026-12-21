const segmenter = new Intl.Segmenter("en", { granularity: "sentence" });

function prepare(text, tokenizer) {
  const display = text.trim();
  let input = display.replace(/^(['"“‘(\[«]*)(\p{L})/u, (_, open, first) => open + first.toUpperCase());
  let syntheticFrom = input.length;
  if (!/[.!?…]["'”’)\]»]*$/u.test(input)) {
    const tail = /[,;:-]+(["'”’)\]»]*)$/u.exec(input);
    if (tail) {
      syntheticFrom = tail.index;
      input = input.slice(0, tail.index) + "." + tail[1];
    } else {
      input += ".";
    }
  }
  return { ids: tokenizer.encode(input), words: display.split(/\s+/u).length, input, display, syntheticFrom };
}

export function* promptChunks(text, tokenizer, maxTokens = 50) {
  const normalized = text.replace(/[–—]/gu, ",").replace(/[‘’]/gu, "'")
    .replace(/\s+/gu, " ").replace(/([.!?…])\s*[,;:]/gu, "$1").trim();
  let buffered = "";
  let ready;
  function* append(piece) {
    const candidate = prepare(buffered + piece, tokenizer);
    if (candidate.ids.length <= maxTokens) {
      buffered += piece;
      ready = candidate;
      return;
    }
    if (buffered) yield ready;
    buffered = "";
    ready = undefined;
    const single = prepare(piece, tokenizer);
    if (single.ids.length <= maxTokens) {
      buffered = piece;
      ready = single;
      return;
    }
    const words = piece.match(/\S+\s*/gu);
    if (words.length > 1) {
      for (const word of words) yield* append(word);
    } else {
      for (let i = 0; i < single.ids.length; i += maxTokens) {
        yield { ...single, ids: single.ids.slice(i, i + maxTokens), skipAlignment: i !== 0 };
      }
    }
  }
  for (const { segment } of segmenter.segment(normalized)) yield* append(segment);
  if (buffered) yield ready;
}
