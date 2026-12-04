import { useEffect, useState } from 'react'
import { DOMAINS, GRID_TOKENIZERS, DOMAIN_NAMES, TOKENIZER_NAMES, UNK_WARNING_RATE } from '../utils'

/* "Replaces the old alert() dump of results.json with a table of the report's 20 language models" */

type Row = Record<string, number | string | undefined>
type Results = Record<string, Record<string, Row>>

const METRICS: Array<{ key: string; label: string; lowerIsBetter: boolean; pct?: boolean; note: string }> = [
  { key: 'bits_per_char',          label: 'Bits per character',          lowerIsBetter: true,
    note: 'The main comparison metric: cost of encoding each character of the test text, the same for every tokenizer.' },
  { key: 'bits_per_char_excl_unk', label: 'Bits per character, [UNK] excluded', lowerIsBetter: true,
    note: 'Scores only the text each tokenizer can represent - read it together with the [UNK] rate.' },
  { key: 'bits_per_byte',          label: 'Bits per byte',               lowerIsBetter: true,
    note: 'Like bits per character, but per UTF-8 byte.' },
  { key: 'unk_char_rate',          label: '[UNK] share of characters',   lowerIsBetter: true, pct: true,
    note: 'Share of the test text that falls on [UNK] tokens and is never spelled out.' },
  { key: 'top1_accuracy',          label: 'Top-1 next-token accuracy',   lowerIsBetter: false, pct: true,
    note: 'Per token, so only comparable within one tokenizer.' },
  { key: 'perplexity',             label: 'Perplexity (per token)',      lowerIsBetter: true,
    note: 'Per token, so NOT comparable across tokenizers - a token is a different amount of text for each.' },
]

export default function ResultsModal({ onClose }: { onClose: () => void }) {
  const [results, setResults] = useState<Results | null>(null)
  const [error, setError] = useState('')
  const [metricKey, setMetricKey] = useState('bits_per_char')

  useEffect(() => {
    fetch('/api/results')
      .then(r => r.json())
      .then(setResults)
      .catch(err => setError(String(err)))
  }, [])

  const metric = METRICS.find(m => m.key === metricKey)!
  const fmt = (v: number) => metric.pct ? `${(v * 100).toFixed(2)}%` : v.toFixed(3)

  /* "best cell per domain, among the subword tokenizers - Word-Level is left out because its score
     depends on the text it drops" */
  const bestFor = (domain: string) => {
    const row = results?.[domain] ?? {}
    const vals = GRID_TOKENIZERS.filter(t => t !== 'word_level')
      .map(t => ({ t, v: row[t]?.[metricKey] as number | undefined }))
      .filter(x => typeof x.v === 'number') as Array<{ t: string; v: number }>
    if (!vals.length) return null
    return vals.reduce((a, b) => (metric.lowerIsBetter ? b.v < a.v : b.v > a.v) ? b : a).t
  }

  return (
    <div className="modal-backdrop" onClick={onClose}>
      <div className="modal" onClick={e => e.stopPropagation()}>
        <div className="modal-header">
          <h3>Language model results</h3>
          <button className="btn btn-ghost" style={{ padding: '2px 8px' }} onClick={onClose}>✕</button>
        </div>
        <div className="modal-body">
          <div className="field" style={{ maxWidth: 320 }}>
            <label>Metric</label>
            <select value={metricKey} onChange={e => setMetricKey(e.target.value)}>
              {METRICS.map(m => <option key={m.key} value={m.key}>{m.label}</option>)}
            </select>
          </div>
          <p className="modal-note">{metric.note}</p>

          {error && <p style={{ color: 'var(--red)' }}>{error}</p>}
          {results && Object.keys(results).length === 0 && (
            <p className="modal-note">No results.json yet - run <code>make evaluate-lm</code>.</p>
          )}
          {results && Object.keys(results).length > 0 && (
            <table className="results-table">
              <thead>
                <tr>
                  <th>Domain</th>
                  {GRID_TOKENIZERS.map(t => <th key={t}>{TOKENIZER_NAMES[t]}</th>)}
                </tr>
              </thead>
              <tbody>
                {DOMAINS.filter(d => results[d]).map(d => {
                  const best = bestFor(d)
                  return (
                    <tr key={d}>
                      <td className="results-domain">{DOMAIN_NAMES[d]}</td>
                      {GRID_TOKENIZERS.map(t => {
                        const row = results[d][t]
                        const v = row?.[metricKey]
                        const unk = (row?.unk_char_rate as number) ?? 0
                        return (
                          <td key={t} className={t === best ? 'results-best' : ''}>
                            {typeof v === 'number' ? fmt(v) : '-'}
                            {unk > UNK_WARNING_RATE && metricKey !== 'unk_char_rate' && (
                              <span className="unk-flag" title={`${(unk * 100).toFixed(1)}% of the test characters are [UNK]`}>
                                [UNK] {(unk * 100).toFixed(0)}%
                              </span>
                            )}
                          </td>
                        )
                      })}
                    </tr>
                  )
                })}
              </tbody>
            </table>
          )}
          <p className="modal-note" style={{ marginTop: 10 }}>
            Highlighted: best subword tokenizer in each domain. Word-Level is not ranked, because a large
            share of its text is replaced by [UNK].
          </p>
        </div>
      </div>
    </div>
  )
}
