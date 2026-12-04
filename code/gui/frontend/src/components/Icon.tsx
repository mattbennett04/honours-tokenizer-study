/* "Small inline SVG icon set, replacing the emoji used before - emoji render differently on every
   system and don't take the accent colours. Stroke icons in the Feather/Lucide style, 24x24 grid" */

const PATHS: Record<string, string> = {
  text:     'M4 6h16M4 12h16M4 18h10',
  code:     'M16 18l6-6-6-6M8 6l-6 6 6 6',
  mix:      'M16 3h5v5M4 20L21 3M21 16v5h-5M15 15l6 6M4 4l5 5',
  noise:    'M2 12h3l2-6 4 12 3-9 2 3h6',
  upload:   'M21 15v4a2 2 0 01-2 2H5a2 2 0 01-2-2v-4M17 8l-5-5-5 5M12 3v12',
  token:    'M12 2l9 5v10l-9 5-9-5V7z M12 22V12 M21 7l-9 5-9-5',
  model:    'M9 3h6v4H9zM4 10h16v11H4zM8 14h.01M12 14h.01M16 14h.01M8 18h8',
  chip:     'M9 9h6v6H9zM9 1v3M15 1v3M9 20v3M15 20v3M20 9h3M20 14h3M1 9h3M1 14h3M4 4h16v16H4z',
  classify: 'M3 3h7v7H3zM14 3h7v7h-7zM14 14h7v7h-7zM3 14h7v7H3z',
  chart:    'M3 3v18h18M7 16l4-5 3 3 5-6',
  compare:  'M8 6h13M8 12h13M8 18h13M3 6h.01M3 12h.01M3 18h.01',
  trash:    'M3 6h18M8 6V4h8v2M19 6l-1 14H6L5 6',
  download: 'M21 15v4a2 2 0 01-2 2H5a2 2 0 01-2-2v-4M7 10l5 5 5-5M12 15V3',
  play:     'M6 4l14 8-14 8z',
  stop:     'M6 6h12v12H6z',
  check:    'M20 6L9 17l-5-5',
  chevron:  'M6 9l6 6 6-6',
  spark:    'M12 2v4M12 18v4M4.9 4.9l2.8 2.8M16.3 16.3l2.8 2.8M2 12h4M18 12h4M4.9 19.1l2.8-2.8M16.3 7.7l2.8-2.8',
  layers:   'M12 2l10 5-10 5L2 7zM2 17l10 5 10-5M2 12l10 5 10-5',
  x:        'M18 6L6 18M6 6l12 12',
}

export default function Icon({ name, size = 16, className, style }: {
  name: keyof typeof PATHS | string; size?: number; className?: string; style?: React.CSSProperties
}) {
  return (
    <svg width={size} height={size} viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth={1.9}
      strokeLinecap="round" strokeLinejoin="round" className={className} style={style} aria-hidden="true">
      <path d={PATHS[name] ?? PATHS.spark} />
    </svg>
  )
}
