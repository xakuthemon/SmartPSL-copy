import { useState } from 'react';
import { Handle, Position, type NodeProps } from '@xyflow/react';
import type { ConstructNodeT, IndicatorNodeT, NoteNodeT, TermNodeT } from './graph';

/** Construct = ellipse. One full-size handle lets the connect tool start or end a path anywhere on it. */
export function ConstructNode({ data, selected }: NodeProps<ConstructNodeT>) {
  const { c, value } = data;
  const hoc = c.kind === 'hoc';
  const empty = hoc ? (c.factors?.length ?? 0) < 2 : c.indicators.length === 0;
  return (
    <div
      className={`construct ${hoc ? 'hoc' : ''} ${selected ? 'selected' : ''} ${empty ? 'empty' : ''}`}
      title={`${c.name} — ${hoc ? 'higher-order construct, ' : ''}${c.mode === 'A' ? 'reflective (Mode A)' : 'formative (Mode B)'}${c.notes ? `\n${c.notes}` : ''}`}
    >
      <Handle type="source" position={Position.Top} className="full source" />
      {hoc && <span className="hoc-tag">HOC</span>}
      <span className="cname">{c.name}</span>
      {value !== null && <span className="cval">{value}</span>}
    </div>
  );
}

/** Interaction or quadratic term: rounded box with the term's constituents. */
export function TermNode({ data, selected }: NodeProps<TermNodeT>) {
  const { c, detail } = data;
  const method = c.method === 'productIndicator' ? 'product indicator' : c.method === 'orthogonalizing' ? 'orthogonalizing' : 'two-stage';
  return (
    <div
      className={`term ${c.kind === 'quadratic' ? 'quadratic' : 'interaction'} ${selected ? 'selected' : ''}`}
      title={`${c.name} — ${c.kind === 'quadratic' ? 'quadratic effect' : 'moderating effect'} (${method})${c.notes ? `\n${c.notes}` : ''}`}
    >
      <Handle type="source" position={Position.Top} className="full source" />
      <span className="cname">{c.name}</span>
      {detail && detail !== c.name && <span className="tdetail">{detail}</span>}
    </div>
  );
}

/** Indicator = rectangle. Its handle only anchors the measurement-model arrow. */
export function IndicatorNode({ data, selected }: NodeProps<IndicatorNodeT>) {
  return (
    <div className={`indicator ${selected ? 'selected' : ''}`} title={data.name}>
      <Handle type="source" position={Position.Top} className="full ind" isConnectable={false} />
      <span>{data.name}</span>
    </div>
  );
}

/** Comment: double-click to edit the text in place. */
export function NoteNode({ id, data, selected }: NodeProps<NoteNodeT>) {
  const [editing, setEditing] = useState(false);
  return (
    <div className={`note ${selected ? 'selected' : ''}`} onDoubleClick={() => data.editable && setEditing(true)}>
      {editing ? (
        <textarea
          className="nodrag nowheel"
          autoFocus
          defaultValue={data.text}
          onBlur={(e) => {
            setEditing(false);
            if (e.currentTarget.value !== data.text) data.onCommit?.(id, e.currentTarget.value);
          }}
          onKeyDown={(e) => {
            if (e.key === 'Escape') {
              e.currentTarget.value = data.text;
              e.currentTarget.blur();
            }
            e.stopPropagation();
          }}
        />
      ) : (
        data.text || <span className="faint">Double-click to write a comment</span>
      )}
    </div>
  );
}
