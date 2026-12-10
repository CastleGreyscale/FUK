// How long a prompt each model family takes, in text-encoder tokens, for the
// prompt panel's length readout. Keyed by models.json `pipeline`.
//
//   trained — the length the model was trained on. Longer still runs, but the
//             model never saw prompts like it and results drift.
//   max     — where the vendored DiffSynth pipeline truncates; tokens past it
//             are dropped without an error.
//
// Numbers are for the prompt text alone: each pipeline wraps the prompt in a
// system template, and where that template counts against the cap it has been
// taken off here. Check the pipeline source when DiffSynth is bumped:
//   qwen    pipelines/qwen_image.py  encode_prompt: max_length=4096+drop_idx;
//           its warning there says training used prompts up to 512 tokens
//   qwen21  pipelines/qwen_image_21.py  max_text_positions = 8192
//   flux2   pipelines/flux2_image.py  max_sequence_length=512, which includes
//           the system message (FLUX.2 dev) or chat template (klein)
//   krea2   pipelines/krea2.py  encode_prompt: 512 after the template prefix,
//           less 5 for the template suffix
//   wan     pipelines/wan_video.py  umT5 tokenizer seq_len=512
// A family not listed gets a plain count with no limit.
export const PROMPT_LIMITS = {
  qwen:   { trained: 512, max: 4096, label: 'Qwen-Image' },
  qwen21: { max: 8192, label: 'Qwen-Image 2.1' },
  flux2:  { max: 470, label: 'FLUX.2' },
  krea2:  { max: 507, label: 'Krea 2' },
  wan:    { max: 512, label: 'Wan 2.2' },
};

// These tokenizers average about 4 characters per token on English prose, so
// this is an estimate. The readout says so, and warns a little early to make
// up for it.
const CHARS_PER_TOKEN = 4;
const NEAR_MAX = 0.85;

export function estimateTokens(text) {
  return Math.ceil((text || '').length / CHARS_PER_TOKEN);
}

// → { chars, tokens, limit, level, message }. level is 'ok', 'near'
// (getting close to the hard cap), 'long' (past the training length) or
// 'over' (past the hard cap: text gets dropped).
export function assessPromptLength(text, pipeline) {
  const chars = (text || '').length;
  const tokens = estimateTokens(text);
  const limit = PROMPT_LIMITS[pipeline] || null;
  let level = 'ok';
  let message = null;
  if (limit) {
    if (tokens > limit.max) {
      level = 'over';
      message = `About ${tokens} tokens: ${limit.label} keeps only the first ${limit.max}, so the end of this prompt is dropped.`;
    } else if (limit.trained && tokens > limit.trained) {
      level = 'long';
      message = `About ${tokens} tokens: past the ${limit.trained} ${limit.label} was trained on. It still runs, but results get less predictable.`;
    } else if (!limit.trained && tokens > limit.max * NEAR_MAX) {
      level = 'near';
      message = `About ${tokens} tokens: close to the ${limit.max} ${limit.label} keeps. Anything past that is dropped.`;
    }
  }
  return { chars, tokens, limit, level, message };
}
