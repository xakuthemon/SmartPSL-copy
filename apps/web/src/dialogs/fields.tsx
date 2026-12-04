/** Small form controls shared by the calculation dialogs. */
export function Num({ value, onChange, min, max, step, width = 110 }: { value: number; onChange: (v: number) => void; min?: number; max?: number; step?: number; width?: number }) {
  return (
    <input
      type="number"
      className="input"
      style={{ width }}
      value={Number.isFinite(value) ? value : ''}
      min={min}
      max={max}
      step={step}
      onChange={(e) => onChange(e.target.value === '' ? NaN : Number(e.target.value))}
    />
  );
}

export function Radio<T extends string>({ value, options, onChange, name }: { value: T; options: [T, string][]; onChange: (v: T) => void; name: string }) {
  return (
    <div className="radio-group">
      {options.map(([v, label]) => (
        <label key={v}>
          <input type="radio" name={name} checked={value === v} onChange={() => onChange(v)} /> {label}
        </label>
      ))}
    </div>
  );
}
