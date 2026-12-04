/* "Shared helpers for the GUI" */

export const DOMAINS = ['nl', 'code', 'noisy_nl', 'noisy_code', 'mixed']
export const GRID_TOKENIZERS = ['byte_level_bpe', 'wordpiece', 'unigram', 'word_level']

export const DOMAIN_NAMES: Record<string, string> = {
  nl: 'NL', code: 'Code', noisy_nl: 'Noisy NL', noisy_code: 'Noisy Code', mixed: 'Mixed',
}
export const TOKENIZER_NAMES: Record<string, string> = {
  bpe: 'BPE', byte_level_bpe: 'Byte-Level BPE', wordpiece: 'WordPiece', unigram: 'Unigram', word_level: 'Word-Level',
}

/* "Parameter count of language_model/model.py's GPT: tied input/output embeddings, learned position
   embeddings, and per block a fused QKV + output projection, a 4x MLP and two LayerNorms.
   Matches the real models exactly (8000 vocab, 256 context, 6 x 384 -> 13,817,856)" */
export function estimateParams(vocab: number, context: number, nLayer: number, nEmbd: number): number {
  const C = nEmbd
  const perBlock = 12 * C * C + 13 * C
  return vocab * C + context * C + nLayer * perBlock + 2 * C
}

export function formatCount(n: number): string {
  if (n >= 1e6) return `${(n / 1e6).toFixed(1)}M`
  if (n >= 1e3) return `${(n / 1e3).toFixed(0)}K`
  return String(n)
}

/* "Colour for bits per character: the report's subword models sit around 2.3-2.8, so this maps
   2.2 (green) to 3.0 (red). Lower is better" */
export function bpcColor(bpc: number): string {
  const t = Math.max(0, Math.min(1, (3.0 - bpc) / 0.8))
  return `hsl(${Math.round(t * 148)}deg 65% 52%)`
}

/* "Word-Level's BPC is flattered by text it maps to [UNK]; flag anything above 5% of characters" */
export const UNK_WARNING_RATE = 0.05
