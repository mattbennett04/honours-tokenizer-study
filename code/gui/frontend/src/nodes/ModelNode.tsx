import { Handle, Position, NodeProps } from 'reactflow'
import { ModelNodeData } from '../types'
import { bpcColor, UNK_WARNING_RATE } from '../utils'
import Icon from '../components/Icon'

const STATUS: Record<string, { cls: string; label: string; dot: string }> = {
  idle:    { cls: 'badge-grey',  label: 'Untrained', dot: 'var(--text-dim)' },
  running: { cls: 'badge-blue',  label: 'Training',  dot: 'var(--blue)' },
  done:    { cls: 'badge-green', label: 'Trained',   dot: 'var(--green)' },
  error:   { cls: 'badge-red',   label: 'Error',     dot: 'var(--red)' },
}

/* "the headline number used to be perplexity on a 30-200 colour scale, but the real models sit at 300-900
   and perplexity can't be compared across tokenizers. Bits per character (from the test set) is shown
   when it exists, and the bar maps 2.2-3.0 BPC onto green-red" */
function bpcBarWidth(bpc: number) {
  return `${Math.max(0.05, Math.min(1, (3.0 - bpc) / 0.8)) * 100}%`
}

/* Tiny SVG sparkline from loss history */
function Sparkline({ history }: { history: Array<{ epoch: number; val_loss: number }> }) {
  if (history.length < 2) return null
  const losses = history.map(h => h.val_loss)
  const lo = Math.min(...losses)
  const hi = Math.max(...losses) + 0.001
  const W = 130, H = 24
  const pts = history.map((h, i) => {
    const x = (i / (history.length - 1)) * W
    const y = H - ((h.val_loss - lo) / (hi - lo)) * (H - 4) - 2
    return `${x},${y}`
  }).join(' ')
  const lastX = W, lastY = H - ((losses[losses.length - 1] - lo) / (hi - lo)) * (H - 4) - 2

  return (
    <svg className="node-sparkline" viewBox={`0 0 ${W} ${H}`} preserveAspectRatio="none">
      {/* area fill */}
      <polyline
        points={`0,${H} ${pts} ${lastX},${H}`}
        fill="rgba(52,211,153,.08)"
        stroke="none"
      />
      {/* line */}
      <polyline
        points={pts}
        fill="none"
        stroke="var(--green)"
        strokeWidth="1.5"
        strokeLinecap="round"
        strokeLinejoin="round"
      />
      {/* endpoint dot */}
      <circle cx={lastX} cy={lastY} r="2.5" fill="var(--green)" />
    </svg>
  )
}

export default function ModelNode({ data, selected }: NodeProps<ModelNodeData>) {
  const s   = STATUS[data.status] ?? STATUS.idle
  const icon = data.modelType === 'gpt' ? 'model' : 'classify'
  const isRunning = data.status === 'running'
  const isTrained = data.status === 'done'
  const ppl = data.results?.perplexity
  const test = data.results?.test
  const unkHeavy = (test?.unk_char_rate ?? 0) > UNK_WARNING_RATE

  return (
    <div className={`rf-node node-model${selected ? ' selected' : ''}${isRunning ? ' running' : ''}${isTrained ? ' trained' : ''}`}>
      <Handle type="target" position={Position.Left} id="in" />
      <div className="node-category-label">
        {data.modelType === 'gpt' ? 'Language Model' : 'Classifier'}
      </div>
      <div className="node-header">
        <span className="node-icon"><Icon name={icon} size={14} /></span>
        <span className="node-title">{data.label}</span>
      </div>
      {(data.domain || data.tokenizer) && (
        <div className="node-subtitle" style={{ marginTop: 2 }}>
          {[data.domain, data.tokenizer?.replace(/_/g, ' ')].filter(Boolean).join(' · ')}
        </div>
      )}

      {test && (
        <>
          <div style={{ display: 'flex', alignItems: 'baseline', gap: 4, marginTop: 7, fontVariantNumeric: 'tabular-nums' }}>
            <span style={{ fontSize: 16, fontWeight: 700, color: unkHeavy ? '#fb923c' : bpcColor(test.bits_per_char), lineHeight: 1 }}>
              {test.bits_per_char.toFixed(3)}
            </span>
            <span style={{ fontSize: 9, color: 'var(--text-dim)', letterSpacing: '.05em', textTransform: 'uppercase' }}>bits/char</span>
            {unkHeavy && <span className="unk-flag" title="Share of test characters that are [UNK]">[UNK] {((test.unk_char_rate ?? 0) * 100).toFixed(0)}%</span>}
          </div>
          <div className="ppl-bar-track">
            <div className="ppl-bar-fill" style={{ width: bpcBarWidth(test.bits_per_char), background: unkHeavy ? '#fb923c' : bpcColor(test.bits_per_char) }} />
          </div>
        </>
      )}
      {!test && ppl != null && (
        <div style={{ display: 'flex', alignItems: 'baseline', gap: 4, marginTop: 7, fontVariantNumeric: 'tabular-nums' }}>
          <span style={{ fontSize: 14, fontWeight: 700, lineHeight: 1 }}>{data.results!.bestValLoss.toFixed(3)}</span>
          <span style={{ fontSize: 9, color: 'var(--text-dim)', letterSpacing: '.05em', textTransform: 'uppercase' }}>val loss / token</span>
        </div>
      )}
      {ppl != null && (
        <>
          {data.results?.history && data.results.history.length > 0 && (
            <Sparkline history={data.results.history} />
          )}
        </>
      )}

      <span className={`node-badge ${s.cls}`} style={{ marginTop: ppl != null ? 4 : 6 }}>
        <span className="badge-dot" style={{ background: s.dot }} />
        {data.pretrained ? 'Report model' : s.label}
      </span>
    </div>
  )
}
