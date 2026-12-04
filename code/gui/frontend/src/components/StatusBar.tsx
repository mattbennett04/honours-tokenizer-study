interface Props {
  status: string;
  message: string;
  nodeCount: number;
  edgeCount: number;
}

export default function StatusBar({ status, message, nodeCount, edgeCount }: Props) {
  return (
    <div className="status-bar">
      <div className={`status-dot ${status}`} />
      <span className={`status-msg ${status}`}>
        {message || 'Ready'}
      </span>
      <span className="status-chip">{nodeCount} node{nodeCount !== 1 ? 's' : ''}</span>
      <span className="status-chip">{edgeCount} wire{edgeCount !== 1 ? 's' : ''}</span>
    </div>
  )
}
