import { DragEvent, useEffect, useState } from 'react'
import { DOMAINS, DOMAIN_NAMES } from '../utils'
import { TestResults } from '../types'
import Icon from './Icon'

const SECTIONS = [
  {
    section: 'Data',
    category: 'data',
    color: 'var(--data)',
    items: [
      { icon: 'text', label: 'NL Data',    sub: 'Natural Language',  defaults: { domain: 'nl',    noisy: false, noiseLevel: 'clean',  split: 'train', dataAmount: 0, dataUnit: 'MB' } },
      { icon: 'code', label: 'Code Data',  sub: 'Source code corpus',defaults: { domain: 'code',  noisy: false, noiseLevel: 'clean',  split: 'train', dataAmount: 0, dataUnit: 'MB' } },
      { icon: 'mix', label: 'Mixed Data', sub: 'NL + Code combined', defaults: { domain: 'mixed', noisy: false, noiseLevel: 'clean',  split: 'train', dataAmount: 0, dataUnit: 'MB' } },
      { icon: 'noise', label: 'Noisy NL',   sub: 'With typos/noise',  defaults: { domain: 'nl',    noisy: true,  noiseLevel: 'medium', split: 'train', dataAmount: 0, dataUnit: 'MB' } },
      { icon: 'noise', label: 'Noisy Code', sub: 'With typos/noise',  defaults: { domain: 'code',  noisy: true,  noiseLevel: 'medium', split: 'train', dataAmount: 0, dataUnit: 'MB' } },
    ],
    nodeType: 'dataNode',
  },
  {
    section: 'Uploaded Data',
    category: 'data',
    color: 'var(--data)',
    items: [
      { icon: 'upload', label: 'Upload NL',    sub: 'Your own text files',   defaults: { domain: 'nl',    files: [], corpusBytes: 0, status: 'idle' } },
      { icon: 'upload', label: 'Upload Code',  sub: 'Your own source files', defaults: { domain: 'code',  files: [], corpusBytes: 0, status: 'idle' } },
      { icon: 'upload', label: 'Upload Mixed', sub: 'Text + code together',  defaults: { domain: 'mixed', files: [], corpusBytes: 0, status: 'idle' } },
    ],
    nodeType: 'uploadedDataNode',
    startCollapsed: true,
  },
  {
    section: 'Tokenisers',
    category: 'tok',
    color: 'var(--tok)',
    items: [
      { icon: 'token', label: 'BPE',            sub: 'Byte-pair encoding',   defaults: { tokenizerType: 'bpe',            vocabSize: 8000, status: 'idle' } },
      { icon: 'token', label: 'Byte-Level BPE', sub: 'Byte-level BPE',       defaults: { tokenizerType: 'byte_level_bpe', vocabSize: 8000, status: 'idle' } },
      { icon: 'token', label: 'WordPiece',      sub: 'Subword units',         defaults: { tokenizerType: 'wordpiece',      vocabSize: 8000, status: 'idle' } },
      { icon: 'token', label: 'Unigram',        sub: 'Unigram language model',defaults: { tokenizerType: 'unigram',        vocabSize: 8000, status: 'idle' } },
      { icon: 'token', label: 'Word-Level',     sub: 'Whole-word splits',     defaults: { tokenizerType: 'word_level',     vocabSize: 8000, status: 'idle' } },
    ],
    nodeType: 'tokenizerNode',
  },
  {
    section: 'Models',
    category: 'model',
    color: 'var(--model)',
    items: [
      { icon: 'model', label: 'GPT-nano LM',  sub: '≈1.9M params · causal decoder', defaults: { modelType: 'gpt',        status: 'idle', epochs: 5, batchSize: 32, contextLen: 256, nLayer: 4, nHead: 4, nEmbd: 128, lr: 3e-4 } },
      { icon: 'classify', label: 'Classifier',   sub: 'NL vs Code · TF-IDF',   defaults: { modelType: 'classifier', status: 'idle', epochs: 300, maxDocs: 500, batchSize: 32, contextLen: 256, nLayer: 2, nHead: 2, nEmbd: 64, lr: 0.5 } },
    ],
    nodeType: 'modelNode',
  },
]

/* "section header that folds its items away, so the palette fits on screen" */
function SectionHeader({ label, color, count, collapsed, onToggle }: {
  label: string; color: string; count?: number; collapsed: boolean; onToggle: () => void
}) {
  return (
    <div className={`node-panel-header${collapsed ? ' collapsed' : ''}`} onClick={onToggle}>
      <div className="node-panel-header-dot" style={{ background: color }} />
      <span className="node-panel-header-label" style={{ color }}>{label}</span>
      {count != null && <span className="node-panel-count">{count}</span>}
      <Icon name="chevron" size={13} className="chev" />
    </div>
  )
}

function onDragStart(e: DragEvent, nodeType: string, defaults: object, label: string) {
  e.dataTransfer.setData('nodeType', nodeType)
  e.dataTransfer.setData('nodeDefaults', JSON.stringify({ ...defaults, label }))
  e.dataTransfer.effectAllowed = 'move'
}

/* "the report's trained tokenizers and models, fetched from /api/pretrained so a demo can use them without
   training anything. A domain picker keeps each section to four items instead of twenty" */
interface PretrainedTok { domain: string; tokenizer: string; label: string; vocabSize: number; intrinsic: Record<string, number | null> }
interface PretrainedModel { domain: string; tokenizer: string; label: string; metrics: Record<string, unknown>; test?: TestResults | null }

function PretrainedSections() {
  const [data, setData] = useState<{ tokenizers: PretrainedTok[]; models: PretrainedModel[] } | null>(null)
  const [domain, setDomain] = useState('nl')
  const [error, setError] = useState(false)
  const [open, setOpen] = useState({ tok: true, model: true })

  useEffect(() => {
    fetch('/api/pretrained').then(r => r.json()).then(setData).catch(() => setError(true))
  }, [])

  if (error) return <div className="palette-sub" style={{ padding: '0 12px 12px' }}>Backend not reachable - start it to load the report's models.</div>
  if (!data) return null

  const toks = data.tokenizers.filter(t => t.domain === domain)
  const models = data.models.filter(m => m.domain === domain)

  const tokDefaults = (t: PretrainedTok) => ({
    tokenizerType: t.tokenizer, vocabSize: t.vocabSize, status: 'done',
    trainedDomain: t.domain, pretrained: true, intrinsic: t.intrinsic,
  })
  const modelDefaults = (m: PretrainedModel) => {
    const cfg = (m.metrics.config as Record<string, number> | undefined) ?? {}
    const history = (m.metrics.history as Array<{ epoch: number; train_loss: number; val_loss: number }>) ?? []
    return {
      modelType: 'gpt', status: 'done', pretrained: true, domain: m.domain, tokenizer: m.tokenizer,
      epochs: history.length, batchSize: 128, lr: 3e-4,
      contextLen: cfg.context_len ?? 256, nLayer: cfg.n_layer ?? 6, nHead: cfg.n_head ?? 6, nEmbd: cfg.n_embd ?? 384,
      nParams: m.metrics.n_params,
      results: {
        bestValLoss: (m.metrics.best_val_loss as number) ?? 0,
        perplexity: (m.metrics.best_val_ppl as number) ?? 0,
        history, test: m.test ?? undefined,
      },
    }
  }

  return (
    <>
      <div className="node-panel-section">
        <div className="node-panel-divider" style={{ marginTop: 10 }}>Pre-trained (report)</div>
        <div className="field" style={{ padding: '0 10px', marginBottom: 8 }}>
          <select value={domain} onChange={e => setDomain(e.target.value)}>
            {DOMAINS.map(d => <option key={d} value={d}>{DOMAIN_NAMES[d]} domain</option>)}
          </select>
        </div>
      </div>
      <div className="node-panel-section">
        <SectionHeader label="Trained Tokenisers" color="var(--tok)" count={toks.length}
          collapsed={!open.tok} onToggle={() => setOpen(o => ({ ...o, tok: !o.tok }))} />
        {open.tok && toks.map(t => (
          <div key={t.tokenizer} className="node-palette-item item-tok" draggable
            onDragStart={e => onDragStart(e, 'tokenizerNode', tokDefaults(t), `${t.label} · ${DOMAIN_NAMES[t.domain]}`)}>
            <span className="palette-icon"><Icon name="token" size={15} /></span>
            <div className="palette-text">
              <div className="palette-name">{t.label}</div>
              <div className="palette-sub">
                {t.intrinsic.compression_rate != null ? `${t.intrinsic.compression_rate.toFixed(2)} chars/token` : `vocab ${t.vocabSize}`}
              </div>
            </div>
          </div>
        ))}
      </div>
      <div className="node-panel-section">
        <SectionHeader label="Trained Models" color="var(--model)" count={models.length}
          collapsed={!open.model} onToggle={() => setOpen(o => ({ ...o, model: !o.model }))} />
        {open.model && models.map(m => (
          <div key={m.tokenizer} className="node-palette-item item-model" draggable
            onDragStart={e => onDragStart(e, 'modelNode', modelDefaults(m), `GPT · ${m.label}`)}>
            <span className="palette-icon"><Icon name="model" size={15} /></span>
            <div className="palette-text">
              <div className="palette-name">GPT · {m.label}</div>
              <div className="palette-sub">
                {m.test ? `${m.test.bits_per_char.toFixed(3)} bits/char` : 'no test results'}
              </div>
            </div>
          </div>
        ))}
      </div>
    </>
  )
}

export default function NodePanel() {
  /* "which of the build-your-own sections are folded away; Uploaded Data starts folded" */
  const [collapsed, setCollapsed] = useState<Record<string, boolean>>(
    Object.fromEntries(SECTIONS.map(sec => [sec.section, !!sec.startCollapsed]))
  )
  return (
    <div className="node-panel">
      <PretrainedSections />
      <div className="node-panel-divider">Build your own</div>
      {SECTIONS.map(({ section, category, color, items, nodeType }) => (
        <div key={section} className="node-panel-section">
          <SectionHeader label={section} color={color} count={items.length} collapsed={collapsed[section]}
            onToggle={() => setCollapsed(c => ({ ...c, [section]: !c[section] }))} />
          {!collapsed[section] && items.map(({ icon, label, sub, defaults }) => (
            <div
              key={label}
              className={`node-palette-item item-${category}`}
              draggable
              onDragStart={e => onDragStart(e, nodeType, defaults, label)}
            >
              <span className="palette-icon"><Icon name={icon} size={15} /></span>
              <div className="palette-text">
                <div className="palette-name">{label}</div>
                {sub && <div className="palette-sub">{sub}</div>}
              </div>
            </div>
          ))}
        </div>
      ))}
    </div>
  )
}
