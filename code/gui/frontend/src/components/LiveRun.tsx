import { useEffect, useRef, useState } from 'react'
import { DOMAINS, GRID_TOKENIZERS, DOMAIN_NAMES, TOKENIZER_NAMES, formatCount } from '../utils'
import Icon from './Icon'
import NumberInput from './NumberInput'

/* "Live run: type text, then watch it become bytes, the bytes become tokens, the tokens go through one of the
   report's language models, and the model produce its next tokens one at a time. Everything is computed by
   the real tokenizer and checkpoint on the back end (/api/generate); the front end only animates the steps" */

interface Piece { id: number; text: string; unk: boolean; bytes: number[] }
interface Step extends Piece { prob: number; ms: number; top: Array<Piece & { prob: number }> }
interface RunResult {
  error?: string;
  domain: string; tokenizer: string; source: 'main' | 'gui'; label: string;
  textBytes: number[]; nBytes: number;
  input: Piece[]; truncated: boolean; contextLen: number; tokenizeMs: number;
  model: { nLayer: number; nHead: number; nEmbd: number; nParams: number };
  steps: Step[]; continuation: string;
}

const EXAMPLES: Record<string, string> = {
  nl: 'The capital of France is',
  code: 'def calculate_sum(values):\n    total = 0\n    for v in values:\n        total',
}

/* "show whitespace inside chips, otherwise a space or newline token looks empty" */
const show = (t: string) => t.replace(/ /g, '␣').replace(/\n/g, '↵').replace(/\t/g, '⇥')
const hex = (b: number) => b.toString(16).padStart(2, '0').toUpperCase()
/* "confidence colour: low probability red, high green" */
const probColor = (p: number) => `hsl(${Math.round(Math.min(1, p / 0.6) * 140)}deg 70% 58%)`

type Phase = 'idle' | 'loading' | 'bytes' | 'tokens' | 'model' | 'generate' | 'done'

export default function LiveRun({ onClose, initialDomain, initialTokenizer, initialSource }: {
  onClose: () => void; initialDomain?: string; initialTokenizer?: string; initialSource?: 'main' | 'gui'
}) {
  const [domain, setDomain] = useState(initialDomain ?? 'nl')
  const [tokenizer, setTokenizer] = useState(initialTokenizer ?? 'byte_level_bpe')
  /* "main" runs one of the report's models, "gui" a model trained in the GUI */
  const [source, setSource] = useState<'main' | 'gui'>(initialSource ?? 'main')
  const [guiModels, setGuiModels] = useState<Array<{ domain: string; tokenizer: string }>>([])
  const [text, setText] = useState(EXAMPLES[(initialDomain ?? 'nl').includes('code') ? 'code' : 'nl'])
  const [nTokens, setNTokens] = useState(8)
  const [mode, setMode] = useState<'greedy' | 'sample'>('greedy')
  const [result, setResult] = useState<RunResult | null>(null)
  /* "the text the shown result was made from, so editing the box afterwards doesn't change the output line" */
  const [ranText, setRanText] = useState('')
  const [error, setError] = useState('')
  const [phase, setPhase] = useState<Phase>('idle')
  const [shownBytes, setShownBytes] = useState(0)
  const [shownTokens, setShownTokens] = useState(0)
  const [shownSteps, setShownSteps] = useState(0)
  const [selectedStep, setSelectedStep] = useState(0)
  const timer = useRef<number | null>(null)

  const clearTimer = () => { if (timer.current) { window.clearInterval(timer.current); timer.current = null } }
  useEffect(() => clearTimer, [])

  /* models trained in the GUI are listed next to the report's ones */
  useEffect(() => {
    fetch('/api/checkpoints?source=gui').then(r => r.json()).then(setGuiModels).catch(() => setGuiModels([]))
  }, [])
  const guiForDomain = guiModels.filter(m => m.domain === domain)

  /* "?view=live&run=1 starts a run as soon as the window opens" */
  useEffect(() => {
    const params = new URLSearchParams(window.location.search)
    if (params.get('run') !== '1') return
    /* used once: the window is remounted every time it opens and must not run again on its own */
    params.delete('run')
    window.history.replaceState(null, '', `${window.location.pathname}?${params}`)
    run()
  }, [])  // eslint-disable-line react-hooks/exhaustive-deps

  /* "each phase reveals its items on a timer, then hands over to the next phase" */
  useEffect(() => {
    if (!result) return
    clearTimer()
    if (phase === 'bytes') {
      const total = result.textBytes.length
      const perTick = Math.max(1, Math.ceil(total / 60))
      timer.current = window.setInterval(() => {
        setShownBytes(n => {
          if (n + perTick >= total) { clearTimer(); window.setTimeout(() => setPhase('tokens'), 250); return total }
          return n + perTick
        })
      }, 16)
    } else if (phase === 'tokens') {
      const total = result.input.length
      const interval = Math.max(18, Math.min(110, 2200 / total))
      timer.current = window.setInterval(() => {
        setShownTokens(n => {
          if (n + 1 >= total) { clearTimer(); window.setTimeout(() => setPhase('model'), 300); return total }
          return n + 1
        })
      }, interval)
    } else if (phase === 'model') {
      timer.current = window.setTimeout(() => setPhase('generate'), 900) as unknown as number
    } else if (phase === 'generate') {
      const total = result.steps.length
      timer.current = window.setInterval(() => {
        setShownSteps(n => {
          setSelectedStep(n)
          if (n + 1 >= total) { clearTimer(); window.setTimeout(() => setPhase('done'), 200); return total }
          return n + 1
        })
      }, 420)
    }
  }, [phase, result])

  const animate = () => {
    setShownBytes(0); setShownTokens(0); setShownSteps(0); setSelectedStep(0)
    setPhase('bytes')
  }

  const run = async () => {
    clearTimer()
    setError(''); setPhase('loading'); setResult(null)
    try {
      const res = await fetch('/api/generate', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ domain, tokenizer, source, text, nTokens, mode, temperature: 0.8, topK: 20, seed: Date.now() % 100000 }),
      })
      const data: RunResult = await res.json()
      if (!res.ok || data.error) throw new Error(data.error ?? res.statusText)
      setResult(data)
      setRanText(text)
      animate()
    } catch (err) {
      setError(String(err)); setPhase('idle')
    }
  }

  const reached = (p: Phase) => {
    const order: Phase[] = ['bytes', 'tokens', 'model', 'generate', 'done']
    return order.indexOf(phase) >= order.indexOf(p)
  }
  const step = result?.steps[selectedStep]

  return (
    <div className="modal-backdrop" onClick={onClose}>
      <div className="modal modal-xl" onClick={e => e.stopPropagation()}>
        <div className="modal-header">
          <h3 style={{ display: 'flex', alignItems: 'center', gap: 10 }}>
            <span className="live-mark"><Icon name="play" size={13} /></span> Live run
          </h3>
          <button className="btn btn-ghost" style={{ padding: '2px 8px' }} onClick={onClose}><Icon name="x" size={14} /></button>
        </div>

        <div className="modal-body live-body">
          {/* ---- controls ---- */}
          <div className="live-controls">
            <div className="field">
              <label>Domain</label>
              <select value={domain} onChange={e => {
                const d = e.target.value
                setDomain(d)
                /* your own models are per domain, so fall back to a report model if there isn't one here */
                if (source === 'gui' && !guiModels.some(m => m.domain === d && m.tokenizer === tokenizer)) setSource('main')
                if (Object.values(EXAMPLES).includes(text)) setText(EXAMPLES[d.includes('code') ? 'code' : 'nl'])
              }}>
                {DOMAINS.map(d => <option key={d} value={d}>{DOMAIN_NAMES[d]}</option>)}
              </select>
            </div>
            <div className="field">
              <label>Tokeniser + model</label>
              <select value={`${source}:${tokenizer}`} onChange={e => {
                const [s, t] = e.target.value.split(':')
                setSource(s as 'main' | 'gui'); setTokenizer(t)
              }}>
                <optgroup label="Report models">
                  {GRID_TOKENIZERS.map(t => <option key={t} value={`main:${t}`}>{TOKENIZER_NAMES[t]}</option>)}
                </optgroup>
                {guiForDomain.length > 0 && (
                  <optgroup label="Your models">
                    {guiForDomain.map(m => <option key={m.tokenizer} value={`gui:${m.tokenizer}`}>{TOKENIZER_NAMES[m.tokenizer] ?? m.tokenizer} (yours)</option>)}
                  </optgroup>
                )}
              </select>
            </div>
            <div className="field">
              <label>Next tokens</label>
              <NumberInput value={nTokens} min={1} max={40} integer onChange={setNTokens} />
            </div>
            <div className="field">
              <label>Decoding</label>
              <select value={mode} onChange={e => setMode(e.target.value as 'greedy' | 'sample')}>
                <option value="greedy">Greedy (most likely)</option>
                <option value="sample">Sample (T = 0.8, top 20)</option>
              </select>
            </div>
          </div>
          <div className="field">
            <label>Input text</label>
            <textarea className="compare-input" rows={3} value={text} onChange={e => setText(e.target.value)} />
          </div>
          <div style={{ display: 'flex', gap: 8, marginBottom: 18 }}>
            <button className="btn btn-cyan" disabled={!text || phase === 'loading'} onClick={run}>
              <Icon name="play" size={13} /> {phase === 'loading' ? 'Running…' : 'Run'}
            </button>
            {result && phase === 'done' && (
              <button className="btn btn-ghost" onClick={animate}><Icon name="spark" size={13} /> Replay</button>
            )}
          </div>
          {error && <p style={{ color: 'var(--red)', fontSize: 11, marginBottom: 12 }}>{error}</p>}

          {result && (
            <div className="live-pipeline">
              {/* ---- 1. bytes ---- */}
              <div className={`live-stage${reached('bytes') ? ' on' : ''}`}>
                <div className="live-stage-head">
                  <span className="live-num" style={{ background: '#2dd4bf' }}>1</span>
                  <span className="live-title">Text → UTF-8 bytes</span>
                  <span className="live-meta">{result.nBytes} bytes</span>
                </div>
                <div className="live-row">
                  {result.textBytes.slice(0, shownBytes).map((b, i) => (
                    <span key={i} className="byte-chip" title={JSON.stringify(String.fromCharCode(b))}>{hex(b)}</span>
                  ))}
                  {result.nBytes > result.textBytes.length && shownBytes >= result.textBytes.length && (
                    <span className="live-meta">+{result.nBytes - result.textBytes.length} more</span>
                  )}
                </div>
              </div>

              {/* ---- 2. tokens ---- */}
              <div className={`live-stage${reached('tokens') ? ' on' : ''}`}>
                <div className="live-stage-head">
                  <span className="live-num" style={{ background: '#a78bfa' }}>2</span>
                  <span className="live-title">{result.label} tokeniser → token IDs</span>
                  <span className="live-meta">
                    {result.input.length} tokens · {(result.nBytes / result.input.length).toFixed(2)} bytes/token · {result.tokenizeMs.toFixed(1)} ms
                  </span>
                </div>
                <div className="live-row">
                  {result.input.slice(0, shownTokens).map((p, i) => (
                    <span key={i} className={`live-token${p.unk ? ' unk' : ''}${i % 2 ? ' alt' : ''}`}>
                      <span className="live-token-text">{show(p.text)}</span>
                      <span className="live-token-id">{p.id}</span>
                    </span>
                  ))}
                </div>
                {result.truncated && reached('model') && (
                  <p className="live-meta" style={{ marginTop: 6 }}>Only the last {result.contextLen} tokens fit in the model's context.</p>
                )}
              </div>

              {/* ---- 3. model ---- */}
              <div className={`live-stage${reached('model') ? ' on' : ''}`}>
                <div className="live-stage-head">
                  <span className="live-num" style={{ background: '#f59e0b' }}>3</span>
                  <span className="live-title">Language model</span>
                  <span className="live-meta">causal self-attention over the last {Math.min(result.input.length, result.contextLen)} tokens</span>
                </div>
                <div className={`live-model${phase === 'model' || phase === 'generate' ? ' thinking' : ''}`}>
                  {Array.from({ length: result.model.nLayer }).map((_, i) => (
                    <div key={i} className="live-layer" style={{ animationDelay: `${i * 90}ms` }}>
                      <span>layer {i + 1}</span>
                    </div>
                  ))}
                  <div className="live-model-info">
                    <div className="live-model-name">GPT · {TOKENIZER_NAMES[result.tokenizer] ?? result.tokenizer} · {DOMAIN_NAMES[result.domain]}{result.source === 'gui' ? ' · your model' : ''}</div>
                    <div className="live-meta">
                      {result.model.nLayer} layer{result.model.nLayer === 1 ? '' : 's'} · {result.model.nHead} head{result.model.nHead === 1 ? '' : 's'} · {result.model.nEmbd} dims · {formatCount(result.model.nParams)} parameters
                    </div>
                  </div>
                </div>
              </div>

              {/* ---- 4. generated tokens ---- */}
              <div className={`live-stage${reached('generate') ? ' on' : ''}`}>
                <div className="live-stage-head">
                  <span className="live-num" style={{ background: 'linear-gradient(135deg,#67e8f9,#c084fc)' }}>4</span>
                  <span className="live-title">Next tokens, one at a time</span>
                  <span className="live-meta">
                    {mode === 'greedy' ? 'most likely token each step' : 'sampled from the top 20'}
                    {result.steps.length > 0 && ` · ${(result.steps.reduce((a, s) => a + s.ms, 0) / result.steps.length).toFixed(1)} ms/token`}
                  </span>
                </div>
                <div className="live-row">
                  {result.steps.slice(0, shownSteps).map((s, i) => (
                    <button key={i} className={`live-gen${i === selectedStep ? ' selected' : ''}${s.unk ? ' unk' : ''}`}
                      onClick={() => setSelectedStep(i)} title="Show the model's top candidates at this step">
                      <span className="live-token-text">{show(s.text)}</span>
                      <span className="live-prob" style={{ color: probColor(s.prob) }}>{(s.prob * 100).toFixed(0)}%</span>
                    </button>
                  ))}
                </div>
                {step && shownSteps > 0 && (
                  <div className="live-candidates">
                    <div className="live-meta" style={{ marginBottom: 6 }}>Top candidates at step {selectedStep + 1}</div>
                    {step.top.map((c, i) => (
                      <div key={i} className={`cand-row${c.id === step.id ? ' chosen' : ''}`}>
                        <span className="cand-text">{show(c.text)}</span>
                        <div className="cand-bar-track">
                          <div className="cand-bar" style={{ width: `${Math.max(2, c.prob * 100)}%`, background: probColor(c.prob) }} />
                        </div>
                        <span className="cand-prob">{(c.prob * 100).toFixed(1)}%</span>
                      </div>
                    ))}
                  </div>
                )}
              </div>

              {/* ---- 5. output ---- */}
              <div className={`live-stage${phase === 'done' ? ' on' : ''}`}>
                <div className="live-stage-head">
                  <span className="live-num" style={{ background: '#34d399' }}>5</span>
                  <span className="live-title">Output</span>
                </div>
                {phase === 'done' && (
                  <div className="live-output">
                    <span>{ranText}</span><span className="live-continuation">{result.continuation}</span>
                  </div>
                )}
              </div>
            </div>
          )}
        </div>
      </div>
    </div>
  )
}
