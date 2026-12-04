import { Node } from 'reactflow'
import { useState, useEffect, useRef } from 'react'
import { DataNodeData, TokenizerNodeData, ModelNodeData, UploadedDataNodeData } from '../types'
import { LineChart, Line, XAxis, YAxis, Tooltip, ResponsiveContainer } from 'recharts'
import { estimateParams, formatCount, bpcColor, UNK_WARNING_RATE, DOMAIN_NAMES, TOKENIZER_NAMES } from '../utils'
import NumberInput from './NumberInput'

interface Props {
  node: Node | null;
  onClose: () => void;
  onUpdateData: (id: string, data: Record<string, unknown>) => void;
  onTrain: (node: Node) => void;
  onStop: () => void;
  onLiveRun: (domain: string, tokenizer: string, source?: 'main' | 'gui') => void;
  trainingLog: string[];
  trainingStatus: string;
  /* "nodes wired into the selected node, used to check a report model is fed by the tokeniser it was trained with" */
  incoming: Node[];
}

export default function SidePanel({ node, onClose, onUpdateData, onTrain, onStop, onLiveRun, trainingLog, trainingStatus, incoming }: Props) {
  const logRef = useRef<HTMLDivElement>(null)

  useEffect(() => {
    if (logRef.current) {
      logRef.current.scrollTop = logRef.current.scrollHeight
    }
  }, [trainingLog])

  if (!node) return null

  const type = node.type

  return (
    <div className="side-panel">
      <div className="side-panel-header">
        <h3>{(node.data as { label?: string }).label ?? 'Node'}</h3>
        <button className="btn btn-ghost" style={{ padding: '2px 8px' }} onClick={onClose}>✕</button>
      </div>

      <div className="side-panel-body">
        {type === 'dataNode' && <DataSettings node={node} onUpdate={onUpdateData} />}
        {type === 'uploadedDataNode' && <UploadedDataSettings node={node} onUpdate={onUpdateData} />}
        {type === 'tokenizerNode' && (node.data as TokenizerNodeData).pretrained && <PretrainedTokenizerInfo node={node} />}
        {type === 'modelNode' && (node.data as ModelNodeData).pretrained && <PretrainedModelInfo node={node} incoming={incoming} onLiveRun={onLiveRun} />}
        {type === 'tokenizerNode' && !(node.data as TokenizerNodeData).pretrained && <TokenizerSettings node={node} onUpdate={onUpdateData} onTrain={onTrain} onStop={onStop} trainingLog={trainingLog} trainingStatus={trainingStatus} logRef={logRef} />}
        {type === 'modelNode' && !(node.data as ModelNodeData).pretrained && <ModelSettings node={node} incoming={incoming} onLiveRun={onLiveRun} onUpdate={onUpdateData} onTrain={onTrain} onStop={onStop} trainingLog={trainingLog} trainingStatus={trainingStatus} logRef={logRef} />}
      </div>
    </div>
  )
}

/* ---- Shared helpers ---- */

/** Numeric text input without browser spinner arrows. Local state lets the
 *  user clear the field completely and retype without the number being snapped. */
function DataAmountInput({ value, onChange }: { value: number; onChange: (v: number) => void }) {
  const [text, setText] = useState(value === 0 ? '' : String(value))

  /* keep in sync if the parent value changes (e.g. different node selected) */
  useEffect(() => { setText(value === 0 ? '' : String(value)) }, [value])

  return (
    <input
      type="text"
      inputMode="decimal"
      value={text}
      placeholder="All"
      style={{ flex: 1 }}
      onChange={e => {
        const raw = e.target.value.replace(/[^0-9.]/g, '')
        setText(raw)
        const num = parseFloat(raw)
        onChange(isNaN(num) ? 0 : num)
      }}
    />
  )
}

/** Generic horizontal progress bar */
function ProgressBar({ percent, label }: { percent: number; label: string }) {
  return (
    <div style={{ marginBottom: 12 }}>
      <div style={{ display: 'flex', justifyContent: 'space-between', marginBottom: 5 }}>
        <span style={{ fontSize: 10, fontWeight: 600, color: 'var(--text-dim)', textTransform: 'uppercase', letterSpacing: '.08em' }}>
          {label}
        </span>
        <span style={{ fontSize: 10, color: 'var(--text-dim)', fontVariantNumeric: 'tabular-nums' }}>
          {Math.min(100, Math.round(percent))}%
        </span>
      </div>
      <div style={{ height: 4, background: 'var(--border)', borderRadius: 2, overflow: 'hidden' }}>
        <div style={{
          height: '100%',
          width: `${Math.min(100, percent)}%`,
          background: 'var(--cyan)',
          borderRadius: 2,
          transition: 'width .4s ease',
          boxShadow: '0 0 8px var(--cyan-glow)',
        }} />
      </div>
    </div>
  )
}

/* "counts finished tokenizers. The old [N/5] parser assumed all five tokenizers were trained in order;
   now only the node's own tokenizer is trained, so the step number no longer means progress" */
function countFinishedTokenizers(logs: string[]) {
  return logs.filter(line => /Saved →|SKIPPED/.test(line)).length
}

/* "Stop button shown while a job is running" */
function StopButton({ onStop }: { onStop: () => void }) {
  return (
    <button className="btn btn-red" style={{ width: '100%', marginBottom: 12 }} onClick={onStop}>
      Stop
    </button>
  )
}

/** Parse "Epoch X/N" lines from LM training output */
function parseEpochProgress(logs: string[]) {
  let current = 0, total = 0
  for (const line of logs) {
    const m = line.match(/Epoch\s+(\d+)\s*\/\s*(\d+)/)
    if (m) { current = parseInt(m[1]); total = parseInt(m[2]) }
  }
  return { current, total, percent: total > 0 ? (current / total) * 100 : 0 }
}

/* ---- Settings panels ---- */

function DataSettings({ node, onUpdate }: { node: Node; onUpdate: Props['onUpdateData'] }) {
  const d = node.data as DataNodeData
  const set = (k: string, v: unknown) => onUpdate(node.id, { ...d, [k]: v })

  const DOMAIN_LABELS: Record<string, string> = {
    nl: 'Natural Language', code: 'Code', mixed: 'Mixed (NL + Code)',
  }

  return (
    <>
      {/* domain is fixed  - drag a new node from the left panel to change it */}
      <div className="metric-row" style={{ marginBottom: 12 }}>
        <span className="metric-label">Domain</span>
        <span className="metric-value">{DOMAIN_LABELS[d.domain] ?? d.domain}</span>
      </div>
      <p style={{ fontSize: 10, color: 'var(--text-dim)', marginBottom: 12 }}>
        To use a different domain, drag a new data node from the left panel.
      </p>
      {/* "the Split selector was removed: training always reads the train split and the scripts
          ignored this setting, so choosing Validation or Test had no effect" */}
      <div className="field">
        <label>Data Amount</label>
        <div style={{ display: 'flex', gap: 6 }}>
          <DataAmountInput value={d.dataAmount ?? 0} onChange={v => set('dataAmount', v)} />
          {/* toggle between megabytes and raw characters */}
          <select
            value={d.dataUnit ?? 'MB'}
            style={{ width: 70 }}
            onChange={e => set('dataUnit', e.target.value)}
          >
            <option value="MB">MB</option>
            <option value="chars">chars</option>
          </select>
        </div>
        <span style={{ fontSize: 10, color: 'var(--text-dim)', marginTop: 4, display: 'block' }}>
          Leave blank to use all available data.
        </span>
      </div>
      <div className="field">
        <label>
          <input type="checkbox" checked={d.noisy}
            onChange={e => onUpdate(node.id, { ...d, noisy: e.target.checked, noiseLevel: e.target.checked ? 'medium' : 'clean' })}
            style={{ width: 'auto', marginRight: 6 }} />
          Apply Noise
        </label>
      </div>
      {/* "only the medium level is generated and read by the pipeline, so Low and High are no longer offered" */}
      {d.noisy && (
        <div className="metric-row" style={{ marginBottom: 12 }}>
          <span className="metric-label">Noise level</span>
          <span className="metric-value">Medium (3% of words)</span>
        </div>
      )}
    </>
  )
}

function formatBytes(n: number): string {
  if (n >= 1024 * 1024) return `${(n / (1024 * 1024)).toFixed(1)}MB`
  if (n >= 1024) return `${(n / 1024).toFixed(1)}KB`
  return `${n}B`
}

function UploadedDataSettings({ node, onUpdate }: { node: Node; onUpdate: Props['onUpdateData'] }) {
  const d = node.data as UploadedDataNodeData
  const fileInputRef = useRef<HTMLInputElement>(null)
  const [busy, setBusy] = useState(false)

  const DOMAIN_LABELS: Record<string, string> = {
    nl: 'Natural Language', code: 'Code', mixed: 'Mixed (NL + Code)',
  }

  /* re-cleans everything currently on disk for this node and returns the fresh file list */
  const uploadFiles = async (files: FileList) => {
    const form = new FormData()
    form.append('domain', d.domain)
    Array.from(files).forEach(f => form.append('files', f))

    setBusy(true)
    onUpdate(node.id, { ...d, status: 'uploading' })
    try {
      const res = await fetch(`/api/uploads/${node.id}`, { method: 'POST', body: form })
      if (!res.ok) throw new Error(await res.text())
      const meta = await res.json()
      onUpdate(node.id, { ...d, files: meta.files, corpusBytes: meta.corpusBytes, status: 'done' })
    } catch (err) {
      onUpdate(node.id, { ...d, status: 'error', error: String(err) })
    } finally {
      setBusy(false)
    }
  }

  const removeFile = async (name: string) => {
    setBusy(true)
    try {
      const res = await fetch(`/api/uploads/${node.id}/${encodeURIComponent(name)}?domain=${d.domain}`, { method: 'DELETE' })
      if (!res.ok) throw new Error(await res.text())
      const meta = await res.json()
      onUpdate(node.id, { ...d, files: meta.files, corpusBytes: meta.corpusBytes, status: 'done' })
    } catch (err) {
      onUpdate(node.id, { ...d, status: 'error', error: String(err) })
    } finally {
      setBusy(false)
    }
  }

  return (
    <>
      <div className="metric-row" style={{ marginBottom: 12 }}>
        <span className="metric-label">Domain</span>
        <span className="metric-value">{DOMAIN_LABELS[d.domain] ?? d.domain}</span>
      </div>
      <p style={{ fontSize: 10, color: 'var(--text-dim)', marginBottom: 12 }}>
        To use a different domain, drag a new upload node from the left panel.
        Files are cleaned the same way as the main corpus before use.
      </p>

      <input
        ref={fileInputRef}
        type="file"
        multiple
        style={{ display: 'none' }}
        onChange={e => { if (e.target.files?.length) uploadFiles(e.target.files); e.target.value = '' }}
      />
      <button
        className="btn btn-cyan"
        style={{ width: '100%', marginBottom: 12 }}
        disabled={busy}
        onClick={() => fileInputRef.current?.click()}
      >
        {busy ? 'Uploading…' : 'Add Files'}
      </button>

      {d.status === 'error' && (
        <p style={{ fontSize: 10, color: 'var(--red)', marginBottom: 12 }}>{d.error}</p>
      )}

      {(d.files?.length ?? 0) > 0 && (
        <>
          <div className="metric-row" style={{ marginBottom: 8 }}>
            <span className="metric-label">Corpus size</span>
            <span className="metric-value">{formatBytes(d.corpusBytes ?? 0)}</span>
          </div>
          <div className="field">
            <label>Files ({d.files.filter(f => f.accepted).length}/{d.files.length} kept)</label>
            <div className="log-box" style={{ maxHeight: 220 }}>
              {d.files.map(f => (
                <div key={f.name} style={{ display: 'flex', justifyContent: 'space-between', gap: 6, padding: '3px 0' }}>
                  <span style={{ color: f.accepted ? 'var(--green)' : 'var(--red)', flexShrink: 0 }}>
                    {f.accepted ? '✓' : '✕'}
                  </span>
                  <span style={{ flex: 1, overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap' }} title={f.reason}>
                    {f.name}
                  </span>
                  <button
                    className="btn btn-ghost"
                    style={{ padding: '0 6px', fontSize: 10 }}
                    disabled={busy}
                    onClick={() => removeFile(f.name)}
                  >
                    ✕
                  </button>
                </div>
              ))}
            </div>
          </div>
        </>
      )}
    </>
  )
}

/* ---- Report (pre-trained) nodes: read-only, nothing to train ---- */

function InfoRow({ label, value }: { label: string; value: string }) {
  return (
    <div className="metric-row">
      <span className="metric-label">{label}</span>
      <span className="metric-value">{value}</span>
    </div>
  )
}

/* "type a sentence and see how this one tokeniser splits it - for showing a tokeniser live in the demo" */
function TryTokenizer({ tokenizer, domain }: { tokenizer: string; domain: string }) {
  const [text, setText] = useState(domain.includes('code') ? 'def calculate_sum(values):\n    return sum(values)' : 'The tokenizer was unbelievably helpful.')
  const [result, setResult] = useState<{ pieces: Array<{ text: string; unk: boolean }>; nTokens: number; charsPerToken: number | null } | null>(null)
  const [error, setError] = useState('')

  const run = async () => {
    setError('')
    try {
      const res = await fetch('/api/tokenize', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ text, domain, source: 'main', tokenizers: [tokenizer] }),
      })
      const r = (await res.json()).results[0]
      if (r.error) setError(r.error)
      else setResult(r)
    } catch (err) {
      setError(String(err))
    }
  }

  return (
    <div className="field">
      <label>Try it</label>
      <textarea className="compare-input" rows={3} value={text} onChange={e => setText(e.target.value)} />
      <button className="btn btn-cyan" style={{ width: '100%', margin: '6px 0 8px' }} disabled={!text} onClick={run}>
        Tokenize
      </button>
      {error && <p style={{ fontSize: 10, color: 'var(--red)' }}>{error}</p>}
      {result && (
        <>
          <p style={{ fontSize: 10, color: 'var(--text-dim)', marginBottom: 6 }}>
            {result.nTokens} tokens · {result.charsPerToken ?? '-'} chars/token
          </p>
          <div className="token-chips">
            {result.pieces.map((p, i) => (
              <span key={i} className={`token-chip${p.unk ? ' unk' : ''}${i % 2 ? ' alt' : ''}`}>
                {p.text.replace(/ /g, '␣').replace(/\n/g, '↵')}
              </span>
            ))}
          </div>
        </>
      )}
    </div>
  )
}

function PretrainedTokenizerInfo({ node }: { node: Node }) {
  const d = node.data as TokenizerNodeData
  const m = d.intrinsic ?? {}
  const pct = (v: number | null | undefined) => v == null ? '-' : `${(v * 100).toFixed(1)}%`
  return (
    <>
      <p style={{ fontSize: 10, color: 'var(--text-dim)', marginBottom: 10 }}>
        One of the report's tokenisers, already trained. Metrics are measured on the {DOMAIN_NAMES[d.trainedDomain ?? ''] ?? d.trainedDomain} test text.
      </p>
      <InfoRow label="Tokeniser" value={TOKENIZER_NAMES[d.tokenizerType] ?? d.tokenizerType} />
      <InfoRow label="Trained on" value={DOMAIN_NAMES[d.trainedDomain ?? ''] ?? String(d.trainedDomain)} />
      <InfoRow label="Vocabulary" value={d.vocabSize.toLocaleString()} />
      {m.compression_rate != null && <InfoRow label="Characters per token" value={m.compression_rate.toFixed(2)} />}
      {m.fertility_tokens_per_word != null && <InfoRow label="Tokens per word" value={m.fertility_tokens_per_word.toFixed(2)} />}
      <InfoRow label="[UNK] rate" value={m.oov_rate == null ? 'none (byte-level)' : pct(m.oov_rate)} />
      {m.vocab_utilisation != null && <InfoRow label="Vocabulary used" value={pct(m.vocab_utilisation)} />}
      {m.detok_exact_match_rate != null && <InfoRow label="Exact round-trip" value={pct(m.detok_exact_match_rate)} />}
      {m.encode_mb_per_s != null && <InfoRow label="Encoding speed" value={`${m.encode_mb_per_s.toFixed(2)} MB/s`} />}
      <div style={{ height: 12 }} />
      <TryTokenizer tokenizer={d.tokenizerType} domain={d.trainedDomain ?? 'nl'} />
    </>
  )
}

function PretrainedModelInfo({ node, incoming, onLiveRun }: { node: Node; incoming: Node[]; onLiveRun: Props['onLiveRun'] }) {
  const d = node.data as ModelNodeData
  const test = d.results?.test
  /* "a report model only works with the tokeniser it was trained with, so warn if a different one is wired in" */
  const wiredTok = incoming.find(n => n.type === 'tokenizerNode')?.data as TokenizerNodeData | undefined
  const mismatch = wiredTok && (wiredTok.tokenizerType !== d.tokenizer || (wiredTok.trainedDomain && wiredTok.trainedDomain !== d.domain))

  return (
    <>
      <p style={{ fontSize: 10, color: 'var(--text-dim)', marginBottom: 10 }}>
        One of the report's 20 language models, already trained. Test results are on the first 10M characters of the test file.
      </p>
      {mismatch && (
        <p style={{ fontSize: 10, color: '#fb923c', marginBottom: 10 }}>
          This model was trained with {TOKENIZER_NAMES[d.tokenizer ?? ''] ?? d.tokenizer} on {DOMAIN_NAMES[d.domain ?? ''] ?? d.domain},
          but the wired tokeniser is {TOKENIZER_NAMES[wiredTok!.tokenizerType]}{wiredTok!.trainedDomain ? ` on ${DOMAIN_NAMES[wiredTok!.trainedDomain] ?? wiredTok!.trainedDomain}` : ''}.
        </p>
      )}
      {/* "run this exact model on your own text" */}
      <button className="btn btn-cyan" style={{ width: '100%', justifyContent: 'center', marginBottom: 12 }}
        onClick={() => onLiveRun(d.domain ?? 'nl', d.tokenizer ?? 'byte_level_bpe')}>
        ▶ Live run this model
      </button>
      <InfoRow label="Domain" value={DOMAIN_NAMES[d.domain ?? ''] ?? String(d.domain)} />
      <InfoRow label="Tokeniser" value={TOKENIZER_NAMES[d.tokenizer ?? ''] ?? String(d.tokenizer)} />
      <InfoRow label="Layers / heads / width" value={`${d.nLayer} / ${d.nHead} / ${d.nEmbd}`} />
      <InfoRow label="Context" value={`${d.contextLen} tokens`} />
      <InfoRow label="Parameters" value={d.nParams ? d.nParams.toLocaleString() : formatCount(estimateParams(8000, d.contextLen, d.nLayer, d.nEmbd))} />
      <InfoRow label="Epochs (early stopped)" value={String(d.epochs)} />

      {test && (
        <>
          <div className="sp-section-label">Test results</div>
          <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 8, marginBottom: 8 }}>
            <div className="metric-card">
              <div className="metric-card-label">Bits / char</div>
              <div className="metric-card-value" style={{ color: bpcColor(test.bits_per_char) }}>{test.bits_per_char.toFixed(3)}</div>
            </div>
            <div className="metric-card">
              <div className="metric-card-label">[UNK] chars</div>
              <div className="metric-card-value" style={{ fontSize: 18, color: (test.unk_char_rate ?? 0) > UNK_WARNING_RATE ? '#fb923c' : undefined }}>
                {((test.unk_char_rate ?? 0) * 100).toFixed(1)}%
              </div>
            </div>
          </div>
          {test.bits_per_char_excl_unk != null && <InfoRow label="Bits / char, [UNK] excluded" value={test.bits_per_char_excl_unk.toFixed(3)} />}
          {test.bits_per_byte != null && <InfoRow label="Bits / byte" value={test.bits_per_byte.toFixed(3)} />}
          {test.top1_accuracy != null && <InfoRow label="Top-1 accuracy (per token)" value={`${(test.top1_accuracy * 100).toFixed(1)}%`} />}
          {test.tokens_per_char != null && <InfoRow label="Tokens / char" value={test.tokens_per_char.toFixed(3)} />}
          <InfoRow label="Perplexity (per token)" value={test.perplexity.toFixed(1)} />
          {(test.unk_char_rate ?? 0) > UNK_WARNING_RATE && (
            <p style={{ fontSize: 10, color: '#fb923c', margin: '8px 0' }}>
              This tokeniser replaces {((test.unk_char_rate ?? 0) * 100).toFixed(0)}% of the text with [UNK], which lowers
              its bits per character without modelling that text.
            </p>
          )}
        </>
      )}

      {(d.results?.history?.length ?? 0) > 0 && (
        <div className="field" style={{ marginTop: 12 }}>
          <label>Loss per epoch (per token)</label>
          <div style={{ height: 120 }}>
            <ResponsiveContainer width="100%" height="100%">
              <LineChart data={d.results!.history}>
                <XAxis dataKey="epoch" tick={{ fontSize: 9, fill: 'var(--text-dim)' }} />
                <YAxis tick={{ fontSize: 9, fill: 'var(--text-dim)' }} width={30} />
                <Tooltip contentStyle={{ background: 'var(--panel)', border: '1px solid var(--border)', fontSize: 10, borderRadius: 6 }} />
                <Line type="monotone" dataKey="train_loss" stroke="var(--blue)"  dot={false} strokeWidth={1.5} name="Train" />
                <Line type="monotone" dataKey="val_loss"   stroke="var(--green)" dot={false} strokeWidth={1.5} name="Val" />
              </LineChart>
            </ResponsiveContainer>
          </div>
        </div>
      )}
    </>
  )
}

function TokenizerSettings({ node, onUpdate, onTrain, onStop, trainingLog, trainingStatus, logRef }: {
  node: Node; onUpdate: Props['onUpdateData']; onTrain: Props['onTrain']; onStop: Props['onStop'];
  trainingLog: string[]; trainingStatus: string; logRef: React.RefObject<HTMLDivElement>
}) {
  const d = node.data as TokenizerNodeData
  const set = (k: string, v: unknown) => onUpdate(node.id, { ...d, [k]: v })
  const running = d.status === 'running'

  return (
    <>
      <div className="field">
        <label>Tokeniser Type</label>
        <select value={d.tokenizerType} onChange={e => set('tokenizerType', e.target.value)}>
          <option value="bpe">BPE</option>
          <option value="byte_level_bpe">Byte-Level BPE</option>
          <option value="wordpiece">WordPiece</option>
          <option value="unigram">Unigram</option>
          <option value="word_level">Word-Level</option>
        </select>
      </div>
      <div className="field">
        <label>Vocab Size</label>
        <NumberInput value={d.vocabSize} min={1000} max={50000} step={1000} integer
          onChange={v => set('vocabSize', v)} />
        <span style={{ fontSize: 10, color: 'var(--text-dim)', marginTop: 4, display: 'block' }}>
          The report's tokenizers use 8,000.
        </span>
      </div>
      {d.trainedDomain && (
        <div className="metric-row" style={{ marginBottom: 12 }}>
          <span className="metric-label">Last trained on</span>
          <span className="metric-value">{d.trainedDomain}</span>
        </div>
      )}
      <p style={{ fontSize: 10, color: 'var(--text-dim)', marginBottom: 12 }}>
        Trains this tokeniser on the domain of the data node wired into it, or on all five domains if none is connected.
      </p>
      {running
        ? <StopButton onStop={onStop} />
        : (
          <button className="btn btn-green" style={{ width: '100%', marginBottom: 12 }} onClick={() => onTrain(node)}>
            Train Tokeniser
          </button>
        )}
      {running && (() => {
        const done = countFinishedTokenizers(trainingLog)
        return (
          <p style={{ fontSize: 10, color: 'var(--text-dim)', marginBottom: 12 }}>
            {done > 0 ? `${done} domain${done === 1 ? '' : 's'} finished…` : 'Training…'}
          </p>
        )
      })()}
      {trainingLog.length > 0 && (
        <div className="field">
          <label>Log</label>
          <div className="log-box" ref={logRef}>{trainingLog.join('\n')}</div>
        </div>
      )}
    </>
  )
}

function ModelSettings({ node, incoming, onLiveRun, onUpdate, onTrain, onStop, trainingLog, logRef }: {
  node: Node; incoming: Node[]; onLiveRun: Props['onLiveRun']; onUpdate: Props['onUpdateData']; onTrain: Props['onTrain']; onStop: Props['onStop'];
  trainingLog: string[]; trainingStatus?: string; logRef: React.RefObject<HTMLDivElement>
}) {
  const d = node.data as ModelNodeData
  /* "a stored parameter count belongs to the last trained architecture, so it is dropped once a setting changes" */
  const set = (k: string, v: unknown) => onUpdate(node.id, { ...d, [k]: v, nParams: undefined })
  const running = d.status === 'running'
  const isClassifier = d.modelType === 'classifier'
  /* "the estimate uses the vocabulary of the wired tokeniser, the report's 8,000 if none is wired" */
  const vocab = (incoming.find(n => n.type === 'tokenizerNode')?.data as TokenizerNodeData | undefined)?.vocabSize ?? 8000
  const params = estimateParams(vocab, d.contextLen, d.nLayer, d.nEmbd)
  const headsInvalid = !isClassifier && d.nHead > 0 && d.nEmbd % d.nHead !== 0
  /* a GPT model needs a data node and a tokenizer node wired into it before it can train */
  const hasData = !!d.domain || incoming.some(n => n.type === 'dataNode' || n.type === 'uploadedDataNode')
  const hasTokenizer = !!d.tokenizer || incoming.some(n => n.type === 'tokenizerNode')
  const missingInputs = !isClassifier && (!hasData || !hasTokenizer)
  const test = d.results?.test
  const numField = (label: string, k: keyof ModelNodeData & string, min: number, max: number, step: number) => (
    <div className="field" key={k}>
      <label>{label}</label>
      <NumberInput value={d[k] as number} min={min} max={max} step={step} integer
        onChange={v => set(k, v)} />
    </div>
  )

  return (
    <>
      {d.domain && (
        <div className="metric-row">
          <span className="metric-label">Domain</span>
          <span className="metric-value">{d.domain}</span>
        </div>
      )}
      {d.tokenizer && (
        <div className="metric-row" style={{ marginBottom: 12 }}>
          <span className="metric-label">Tokeniser</span>
          <span className="metric-value">{d.tokenizer?.replace(/_/g, ' ')}</span>
        </div>
      )}
      {isClassifier ? (
        <>
          {/* "the classifier has no layers or context - only its own settings are shown" */}
          <p style={{ fontSize: 10, color: 'var(--text-dim)', marginBottom: 12 }}>
            TF-IDF features from each GUI tokeniser, then logistic regression deciding NL vs code.
          </p>
          {numField('Documents per class', 'maxDocs', 50, 5000, 50)}
          {numField('Epochs', 'epochs', 10, 2000, 10)}
          <div className="field">
            <label>Learning Rate</label>
            <NumberInput value={d.lr} min={0.01} max={5} step={0.05}
              onChange={v => set('lr', v)} />
          </div>
        </>
      ) : (
        <>
          {numField('Epochs', 'epochs', 1, 50, 1)}
          {numField('Batch Size', 'batchSize', 8, 256, 8)}
          {numField('Context Length', 'contextLen', 64, 1024, 64)}
          {numField('Layers', 'nLayer', 1, 12, 1)}
          {numField('Heads', 'nHead', 1, 12, 1)}
          {numField('Embed Dim', 'nEmbd', 32, 512, 32)}
          <div className="field">
            <label>Learning Rate</label>
            <NumberInput value={d.lr} min={1e-5} max={1e-2} step={1e-5}
              onChange={v => set('lr', v)} />
          </div>
          {/* "live parameter count, so the effect of each setting on model size is visible" */}
          <div className="metric-row" style={{ marginBottom: 6 }}>
            <span className="metric-label">Parameters (vocab {vocab.toLocaleString()})</span>
            <span className="metric-value">{formatCount(d.nParams ?? params)}</span>
          </div>
          {headsInvalid && (
            <p style={{ fontSize: 10, color: 'var(--red)', marginBottom: 8 }}>
              Embed Dim must be divisible by Heads.
            </p>
          )}
        </>
      )}
      {running
        ? <StopButton onStop={onStop} />
        : (
          <>
            {missingInputs && (
              <p style={{ fontSize: 10, color: 'var(--red)', marginBottom: 4 }}>
                Connect a {!hasData && !hasTokenizer ? 'data node and a tokenizer node' : !hasData ? 'data node' : 'tokenizer node'} to train this model.
              </p>
            )}
            <button className="btn btn-green" style={{ width: '100%', margin: '6px 0 12px' }}
              disabled={headsInvalid || missingInputs} onClick={() => onTrain(node)}>
              {isClassifier ? 'Train Classifier' : 'Train Model'}
            </button>
            {/* "once trained, run this model on your own text like the report's models" */}
            {!isClassifier && d.status === 'done' && d.domain && d.tokenizer && (
              <button className="btn btn-cyan" style={{ width: '100%', justifyContent: 'center', marginBottom: 12 }}
                onClick={() => onLiveRun(d.domain!, d.tokenizer!, 'gui')}>
                ▶ Live run this model
              </button>
            )}
          </>
        )}
      {running && !isClassifier && (() => {
        const { current, total, percent } = parseEpochProgress(trainingLog)
        return (
          <ProgressBar
            percent={percent}
            label={total > 0 ? `Epoch ${current} / ${total}` : 'Starting…'}
          />
        )
      })()}

      {d.results && (
        <>
          {/* "test-set bits per character comes first when it exists, because it is the metric that can be
              compared across tokenizers; validation loss and perplexity are per token" */}
          {test && (
            <>
              <div className="sp-section-label">Test results</div>
              <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 8, marginBottom: 8 }}>
                <div className="metric-card">
                  <div className="metric-card-label">Bits / char</div>
                  <div className="metric-card-value" style={{ color: bpcColor(test.bits_per_char) }}>
                    {test.bits_per_char.toFixed(3)}
                  </div>
                </div>
                <div className="metric-card">
                  <div className="metric-card-label">[UNK] chars</div>
                  <div className="metric-card-value" style={{ fontSize: 18, color: (test.unk_char_rate ?? 0) > UNK_WARNING_RATE ? '#fb923c' : undefined }}>
                    {((test.unk_char_rate ?? 0) * 100).toFixed(1)}%
                  </div>
                </div>
              </div>
              {test.bits_per_char_excl_unk != null && (
                <div className="metric-row"><span className="metric-label">Bits / char, [UNK] excluded</span>
                  <span className="metric-value">{test.bits_per_char_excl_unk.toFixed(3)}</span></div>
              )}
              {test.top1_accuracy != null && (
                <div className="metric-row"><span className="metric-label">Top-1 accuracy (per token)</span>
                  <span className="metric-value">{(test.top1_accuracy * 100).toFixed(1)}%</span></div>
              )}
              {test.tokens_per_char != null && (
                <div className="metric-row" style={{ marginBottom: 8 }}><span className="metric-label">Tokens / char</span>
                  <span className="metric-value">{test.tokens_per_char.toFixed(3)}</span></div>
              )}
              {(test.unk_char_rate ?? 0) > UNK_WARNING_RATE && (
                <p style={{ fontSize: 10, color: '#fb923c', marginBottom: 8 }}>
                  This tokeniser replaces {((test.unk_char_rate ?? 0) * 100).toFixed(0)}% of the text with [UNK], which
                  lowers its bits per character without modelling that text.
                </p>
              )}
            </>
          )}
          <div className="sp-section-label">Validation (per token)</div>
          <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 8, marginBottom: 6 }}>
            <div className="metric-card">
              <div className="metric-card-label">Val Loss</div>
              <div className="metric-card-value">{d.results.bestValLoss.toFixed(3)}</div>
            </div>
            <div className="metric-card">
              <div className="metric-card-label">Perplexity</div>
              <div className="metric-card-value" style={{ fontSize: 18 }}>{d.results.perplexity.toFixed(1)}</div>
            </div>
          </div>
          <p style={{ fontSize: 10, color: 'var(--text-dim)', marginBottom: 12 }}>
            Per-token numbers only compare models that share a tokeniser.
          </p>
          {d.results.history.length > 0 && (
            <div className="field">
              <label>Loss Curve</label>
              <div style={{ height: 120 }}>
                <ResponsiveContainer width="100%" height="100%">
                  <LineChart data={d.results.history}>
                    <XAxis dataKey="epoch" tick={{ fontSize: 9, fill: 'var(--text-dim)' }} />
                    <YAxis tick={{ fontSize: 9, fill: 'var(--text-dim)' }} width={30} />
                    <Tooltip contentStyle={{ background: 'var(--panel)', border: '1px solid var(--border)', fontSize: 10, borderRadius: 6 }} />
                    <Line type="monotone" dataKey="train_loss" stroke="var(--blue)"  dot={false} strokeWidth={1.5} name="Train" />
                    <Line type="monotone" dataKey="val_loss"   stroke="var(--green)" dot={false} strokeWidth={1.5} name="Val" />
                  </LineChart>
                </ResponsiveContainer>
              </div>
            </div>
          )}
        </>
      )}

      {trainingLog.length > 0 && (
        <div className="field">
          <label>Log</label>
          <div className="log-box" ref={logRef}>{trainingLog.join('\n')}</div>
        </div>
      )}
    </>
  )
}
