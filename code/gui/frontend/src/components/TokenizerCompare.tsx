import { useEffect, useState } from 'react'
import { DOMAINS, DOMAIN_NAMES } from '../utils'

/* "Type any text and see how each trained tokenizer splits it - the same comparison as the
   tokenization examples in the report, but live" */

interface Piece { text: string; unk: boolean }
interface TokResult {
  tokenizer: string; label: string; error?: string;
  pieces?: Piece[]; nTokens?: number; nUnk?: number; charsPerToken?: number | null;
}

const EXAMPLES: Record<string, string> = {
  nl: 'The tokenizer was unbelievably helpful.',
  code: 'def calculate_sum(values):\n    return sum(values)',
}

/* "make whitespace visible, otherwise a token that is only a space or a newline looks empty" */
function show(text: string) {
  return text.replace(/ /g, '␣').replace(/\n/g, '↵').replace(/\t/g, '⇥')
}

export default function TokenizerCompare({ onClose }: { onClose: () => void }) {
  const [text, setText] = useState(EXAMPLES.nl)
  const [domain, setDomain] = useState('nl')
  const [source, setSource] = useState<'main' | 'gui'>('main')
  const [results, setResults] = useState<TokResult[] | null>(null)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')

  const run = async () => {
    setBusy(true); setError('')
    try {
      const res = await fetch('/api/tokenize', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ text, domain, source }),
      })
      if (!res.ok) throw new Error(await res.text())
      setResults((await res.json()).results)
    } catch (err) {
      setError(String(err))
    } finally {
      setBusy(false)
    }
  }

  /* "tokenize the example straight away, so the window opens with a comparison already showing" */
  /* "and again whenever the domain or tokenizer set changes, otherwise the old results stay under the new choice" */
  useEffect(() => { run() }, [domain, source])  // eslint-disable-line react-hooks/exhaustive-deps

  return (
    <div className="modal-backdrop" onClick={onClose}>
      <div className="modal modal-wide" onClick={e => e.stopPropagation()}>
        <div className="modal-header">
          <h3>Compare tokenizers</h3>
          <button className="btn btn-ghost" style={{ padding: '2px 8px' }} onClick={onClose}>✕</button>
        </div>
        <div className="modal-body">
          <div style={{ display: 'flex', gap: 10 }}>
            <div className="field" style={{ flex: 1 }}>
              <label>Tokenizers trained on</label>
              <select value={domain} onChange={e => {
                const d = e.target.value
                setDomain(d)
                /* "swap in a matching example, unless the user has typed their own text" */
                if (Object.values(EXAMPLES).includes(text)) setText(d.includes('code') ? EXAMPLES.code : EXAMPLES.nl)
              }}>
                {DOMAINS.map(d => <option key={d} value={d}>{DOMAIN_NAMES[d]}</option>)}
              </select>
            </div>
            <div className="field" style={{ flex: 1 }}>
              <label>Tokenizer set</label>
              <select value={source} onChange={e => setSource(e.target.value as 'main' | 'gui')}>
                <option value="main">Report tokenizers (vocab 8,000)</option>
                <option value="gui">Trained in the GUI</option>
              </select>
            </div>
          </div>
          <div className="field">
            <label>Text</label>
            <textarea className="compare-input" value={text} rows={4} onChange={e => setText(e.target.value)} />
          </div>
          <button className="btn btn-cyan" disabled={busy || !text} onClick={run} style={{ marginBottom: 14 }}>
            {busy ? 'Tokenizing…' : 'Tokenize'}
          </button>
          {error && <p style={{ color: 'var(--red)', fontSize: 11 }}>{error}</p>}

          {results?.map(r => (
            <div key={r.tokenizer} className="compare-row">
              <div className="compare-head">
                <span className="compare-name">{r.label}</span>
                {!r.error && (
                  <span className="compare-stats">
                    {r.nTokens} tokens · {r.charsPerToken ?? '-'} chars/token
                    {(r.nUnk ?? 0) > 0 && <span className="unk-flag">{r.nUnk} [UNK]</span>}
                  </span>
                )}
              </div>
              {r.error
                ? <div className="modal-note">{r.error}</div>
                : (
                  <div className="token-chips">
                    {r.pieces!.map((p, i) => (
                      <span key={i} className={`token-chip${p.unk ? ' unk' : ''}${i % 2 ? ' alt' : ''}`}>{show(p.text)}</span>
                    ))}
                  </div>
                )}
            </div>
          ))}
        </div>
      </div>
    </div>
  )
}
