import { useEffect, useState } from 'react'

/* a number box you can clear and retype: the text is kept while typing, only valid numbers are passed on,
   and leaving the box puts it back in range (or back to the last value if it was left empty) */
export default function NumberInput({ value, onChange, min, max, step, integer = false }: {
  value: number; onChange: (v: number) => void; min?: number; max?: number; step?: number; integer?: boolean
}) {
  const [text, setText] = useState(String(value))

  const parse = (s: string) => integer ? parseInt(s) : parseFloat(s)
  const inRange = (v: number) => (min === undefined || v >= min) && (max === undefined || v <= max)

  /* keep the box in step when the value is changed from outside, but don't touch what is being typed */
  useEffect(() => { if (parse(text) !== value) setText(String(value)) }, [value])

  const clamp = (v: number) => {
    if (min !== undefined && v < min) v = min
    if (max !== undefined && v > max) v = max
    return integer ? Math.round(v) : v
  }

  return (
    <input type="number" value={text} min={min} max={max} step={step}
      onChange={e => {
        setText(e.target.value)
        /* only pass on numbers that are already allowed, so typing 8000 isn't cut short at the 8 */
        const v = parse(e.target.value)
        if (!Number.isNaN(v) && inRange(v)) onChange(integer ? Math.round(v) : v)
      }}
      onBlur={() => {
        const v = parse(text)
        const fixed = Number.isNaN(v) ? value : clamp(v)
        setText(String(fixed))
        if (fixed !== value) onChange(fixed)
      }} />
  )
}
