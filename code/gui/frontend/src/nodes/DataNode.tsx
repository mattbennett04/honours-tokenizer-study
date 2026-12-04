import { Handle, Position, NodeProps } from 'reactflow'
import { DataNodeData } from '../types'
import Icon from '../components/Icon'

const DOMAIN_ICONS: Record<string, string> = {
  nl: 'text', code: 'code', mixed: 'mix',
}

const DOMAIN_LABELS: Record<string, string> = {
  nl: 'Natural Language', code: 'Code', mixed: 'Mixed (NL + Code)',
}

export default function DataNode({ data, selected }: NodeProps<DataNodeData>) {
  const noiseLabel = data.noisy ? `${data.noiseLevel} noise` : 'clean'
  const amountLabel = data.dataAmount && data.dataAmount > 0
    ? `${data.dataAmount}${data.dataUnit ?? 'MB'}`
    : 'all data'

  return (
    <div className={`rf-node node-data${selected ? ' selected' : ''}`} style={{ minWidth: 170 }}>
      <div className="node-category-label">Data Source</div>
      <div className="node-header">
        <span className="node-icon"><Icon name={data.noisy ? 'noise' : (DOMAIN_ICONS[data.domain] ?? 'text')} size={14} /></span>
        <span className="node-title">{data.label}</span>
      </div>
      <div className="node-subtitle">{DOMAIN_LABELS[data.domain]}</div>
      <div className="node-subtitle" style={{ marginTop: 3 }}>
        <span style={{ color: 'var(--data)', fontWeight: 500 }}>{data.split.toUpperCase()}</span>
        {' · '}{noiseLabel}{' · '}{amountLabel}
      </div>
      <Handle type="source" position={Position.Right} id="out" />
    </div>
  )
}
