import { Handle, Position, NodeProps } from 'reactflow'
import { UploadedDataNodeData } from '../types'
import Icon from '../components/Icon'


const DOMAIN_LABELS: Record<string, string> = {
  nl: 'Natural Language', code: 'Code', mixed: 'Mixed (NL + Code)',
}

function formatBytes(n: number): string {
  if (n >= 1024 * 1024) return `${(n / (1024 * 1024)).toFixed(1)}MB`
  if (n >= 1024) return `${(n / 1024).toFixed(1)}KB`
  return `${n}B`
}

export default function UploadedDataNode({ data, selected }: NodeProps<UploadedDataNodeData>) {
  const accepted = data.files?.filter(f => f.accepted).length ?? 0
  const total = data.files?.length ?? 0

  return (
    <div className={`rf-node node-data${selected ? ' selected' : ''}`} style={{ minWidth: 180 }}>
      <div className="node-category-label">Uploaded Data</div>
      <div className="node-header">
        <span className="node-icon"><Icon name="upload" size={14} /></span>
        <span className="node-title">{data.label}</span>
      </div>
      <div className="node-subtitle">{DOMAIN_LABELS[data.domain]}</div>
      <div className="node-subtitle" style={{ marginTop: 3 }}>
        {total === 0
          ? 'No files yet, click to upload'
          : `${accepted}/${total} file${total === 1 ? '' : 's'} · ${formatBytes(data.corpusBytes ?? 0)}`}
      </div>
      <Handle type="source" position={Position.Right} id="out" />
    </div>
  )
}
