import { EdgeProps, getBezierPath, BaseEdge } from 'reactflow'

interface AnimatedEdgeData {
  animated?: boolean;
  /* "colour of the node the wire comes from (set in App.tsx)" */
  color?: string;
}

export default function AnimatedEdge({
  id, sourceX, sourceY, targetX, targetY,
  sourcePosition, targetPosition, data, selected,
}: EdgeProps<AnimatedEdgeData>) {
  const [edgePath] = getBezierPath({ sourceX, sourceY, sourcePosition, targetX, targetY, targetPosition })
  const isAnimated = data?.animated
  const color = data?.color ?? '#67e8f9'

  return (
    <>
      {/* "soft glow under every wire in its source colour, stronger when selected or running" */}
      <path
        d={edgePath}
        fill="none"
        stroke={color}
        strokeOpacity={isAnimated || selected ? 0.35 : 0.12}
        strokeWidth={isAnimated || selected ? 8 : 6}
        strokeLinecap="round"
        style={{ filter: 'blur(3px)', transition: 'stroke-opacity .3s' }}
      />

      {/* base wire  - slightly brighter when active */}
      <BaseEdge
        id={id}
        path={edgePath}
        style={{
          stroke: color,
          strokeOpacity: isAnimated || selected ? 0.95 : 0.55,
          strokeWidth: selected ? 2.5 : 2,
          transition: 'stroke-opacity .3s',
        }}
      />

      {/* flowing dash overlay  - only when animated */}
      {isAnimated && (
        <path
          d={edgePath}
          fill="none"
          stroke="#e0fbff"
          strokeWidth={1.5}
          strokeDasharray="10 14"
          strokeLinecap="round"
          className="edge-flow-1"
          style={{ filter: `drop-shadow(0 0 4px ${color})` }}
        />
      )}

      {/* second dash train offset  - gives depth to the flow */}
      {isAnimated && (
        <path
          d={edgePath}
          fill="none"
          stroke={color}
          strokeOpacity={0.6}
          strokeWidth={1}
          strokeDasharray="4 20"
          strokeLinecap="round"
          className="edge-flow-2"
        />
      )}
    </>
  )
}
