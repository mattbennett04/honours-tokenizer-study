import { Handle, Position, NodeProps } from 'reactflow'
import { TokenizerNodeData } from '../types'
import { DOMAIN_NAMES } from '../utils'
import Icon from '../components/Icon'

const STATUS: Record<string, { cls: string; label: string; dot: string }> = {
  idle:    { cls: 'badge-grey',  label: 'Untrained', dot: 'var(--text-dim)' },
  running: { cls: 'badge-blue',  label: 'Training',  dot: 'var(--blue)' },
  done:    { cls: 'badge-green', label: 'Trained',   dot: 'var(--green)' },
  error:   { cls: 'badge-red',   label: 'Error',     dot: 'var(--red)' },
}

const TOK_ABBR: Record<string, string> = {
  bpe:            'BPE',
  byte_level_bpe: 'BLBPE',
  wordpiece:      'WP',
  unigram:        'UNI',
  word_level:     'WORD',
}

export default function TokenizerNode({ data, selected }: NodeProps<TokenizerNodeData>) {
  const s = STATUS[data.status] ?? STATUS.idle
  const isRunning = data.status === 'running'
  const isTrained = data.status === 'done'

  return (
    <div className={`rf-node node-tok${selected ? ' selected' : ''}${isRunning ? ' running' : ''}${isTrained ? ' trained' : ''}`}>
      <Handle type="target" position={Position.Left} id="in" />
      <div className="node-category-label">Tokeniser</div>
      <div className="node-header">
        <span className="node-icon"><Icon name="token" size={14} /></span>
        <span className="node-title">{data.label}</span>
        <span style={{ marginLeft: 'auto', fontSize: 9, fontWeight: 700, color: 'var(--tok)', letterSpacing: '.06em' }}>
          {TOK_ABBR[data.tokenizerType]}
        </span>
      </div>
      <div className="node-subtitle">{data.tokenizerType.replace(/_/g, ' ')}</div>
      <div className="node-subtitle" style={{ fontVariantNumeric: 'tabular-nums' }}>
        Vocab {data.vocabSize.toLocaleString()}
        {/* "which domain a trained tokeniser learned its vocabulary from" */}
        {data.trainedDomain && <> · {DOMAIN_NAMES[data.trainedDomain] ?? data.trainedDomain}</>}
      </div>
      <span className={`node-badge ${s.cls}`}>
        <span className="badge-dot" style={{ background: s.dot }} />
        {data.pretrained ? 'Report' : s.label}
      </span>
      <Handle type="source" position={Position.Right} id="out" />
    </div>
  )
}
