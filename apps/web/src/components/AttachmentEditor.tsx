/**
 * Compact FV-07 attachment editor. Geometric solid only.
 */

import { useState } from "react";

import type { AttachmentShape, AttachmentType } from "../viewer/fv07Attachment";
import {
  displayedStatus,
  type AttachmentEditorState,
  type AttachmentRecord,
} from "../viewer/fv07Attachment";

interface AttachmentEditorProps {
  state: AttachmentEditorState;
  onArm: (armed: boolean) => void;
  onSelect: (lineageId: string) => void;
  onType: (attachmentType: AttachmentType) => void;
  onDraft: (shape: AttachmentShape) => void;
  onApply: (shape: AttachmentShape) => void;
  onRemove: () => void;
  onUndo: () => void;
  onRedo: () => void;
  onCopy: () => void;
  onPaste: () => void;
}

export function AttachmentEditor({
  state,
  onArm,
  onSelect,
  onType,
  onDraft,
  onApply,
  onRemove,
  onUndo,
  onRedo,
  onCopy,
  onPaste,
}: AttachmentEditorProps): JSX.Element {
  const selected = state.records.find((item) => item.lineageId === state.selectedLineageId) ?? null;
  const status = selected ? displayedStatus(selected, state.observedSetupVersionId) : "NOT_AVAILABLE";
  const stale = status === "STALE";
  const type = selected?.attachmentType ?? state.draftType;
  const source = selected?.shape ?? state.draftShape;
  const recordKey = selected?.attachmentId ?? "draft";
  const [bufferKey, setBufferKey] = useState(recordKey);
  const [buffer, setBuffer] = useState<AttachmentShape>(source);
  if (bufferKey !== recordKey) {
    setBufferKey(recordKey);
    setBuffer(source);
  }

  function updateBuffer(patch: Partial<AttachmentShape>): void {
    const next = { ...buffer, ...patch };
    setBuffer(next);
    onDraft(next);
  }

  return (
    <div className="attachment-editor" data-testid="fv07-attachment-editor">
      <span className="eyebrow">Attachment</span>
      <strong data-testid="fv07-truth">
        {selected ? `${selected.truthClass} · ${status}` : "NOT_AVAILABLE"}
      </strong>
      <button
        className="secondary-button"
        type="button"
        data-testid="fv07-place"
        aria-pressed={state.placeArmed}
        onClick={() => onArm(!state.placeArmed)}
      >
        {state.placeArmed ? "Click a tooth surface" : "Place on surface"}
      </button>
      <label>
        Type
        <select
          data-testid="fv07-type"
          value={type}
          disabled={stale}
          onChange={(event) => onType(event.target.value as AttachmentType)}
        >
          <option value="rectangular">Rectangular</option>
          <option value="ellipsoid">Ellipsoid</option>
        </select>
      </label>
      <NumberField testId="fv07-width" label="Width" value={buffer.width} disabled={stale} onCommit={(value) => updateBuffer({ width: value })} />
      <NumberField testId="fv07-height" label="Height" value={buffer.height} disabled={stale} onCommit={(value) => updateBuffer({ height: value })} />
      <NumberField testId="fv07-depth" label="Depth" value={buffer.depth} disabled={stale} onCommit={(value) => updateBuffer({ depth: value })} />
      <NumberField testId="fv07-yaw" label="Yaw" value={buffer.yawRadians} disabled={stale} onCommit={(value) => updateBuffer({ yawRadians: value })} />
      <NumberField testId="fv07-tilt" label="Tilt" value={buffer.tiltRadians} disabled={stale} onCommit={(value) => updateBuffer({ tiltRadians: value })} />
      <button className="secondary-button" type="button" data-testid="fv07-apply" disabled={stale || !selected} onClick={() => onApply(buffer)}>
        Apply
      </button>
      <button className="secondary-button" type="button" data-testid="fv07-remove" disabled={!selected} onClick={onRemove}>
        Remove
      </button>
      <button className="secondary-button" type="button" data-testid="fv07-undo" disabled={state.undoStack.length === 0} onClick={onUndo}>
        Undo
      </button>
      <button className="secondary-button" type="button" data-testid="fv07-redo" disabled={state.redoStack.length === 0} onClick={onRedo}>
        Redo
      </button>
      <button className="secondary-button" type="button" data-testid="fv07-copy" disabled={!selected} onClick={onCopy}>
        Copy
      </button>
      <button className="secondary-button" type="button" data-testid="fv07-paste" disabled={!state.clipboard} onClick={onPaste}>
        Paste
      </button>
      <ul data-testid="fv07-list">
        {state.records.map((record) => (
          <li key={record.lineageId}>
            <button type="button" data-testid={`fv07-select-${record.lineageId}`} onClick={() => onSelect(record.lineageId)}>
              {recordLabel(record, state.observedSetupVersionId)}
            </button>
          </li>
        ))}
      </ul>
      <small data-testid="fv07-note">
        {selected
          ? `v${selected.version} · setup ${selected.setupVersionId} · ${selected.source} · geometric surface frame`
          : "No attachment solid. A status flag is not geometry."}
        {" "}
        Not a prescription. Not occlusion. Clinical axes are not available.
        {state.lastRefusal ? ` ${state.lastRefusal}` : ""}
      </small>
    </div>
  );
}

function NumberField({
  testId,
  label,
  value,
  disabled,
  onCommit,
}: {
  testId: string;
  label: string;
  value: number;
  disabled: boolean;
  onCommit: (value: number) => void;
}): JSX.Element {
  return (
    <label>
      {label}
      <input
        data-testid={testId}
        type="number"
        step="0.1"
        disabled={disabled}
        value={Number.isFinite(value) ? value : ""}
        onChange={(event) => onCommit(Number(event.target.value))}
      />
    </label>
  );
}

function recordLabel(record: AttachmentRecord, setupVersionId: string): string {
  const status = displayedStatus(record, setupVersionId);
  return `${record.attachmentType} · ${status} · ${record.toothInstanceId}`;
}
