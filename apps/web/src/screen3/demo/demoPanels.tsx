/**
 * Demo IPR, attachment, and review controls.
 * Nothing here is a clinical measurement or a prescription.
 */

import type {
  AttachmentTransformMode,
  DemoAttachment,
  DemoIprMark,
  AttachmentShape,
} from "./demoOverlays";

const SHAPES: AttachmentShape[] = ["rectangular", "beveled", "ellipsoid"];
const AMOUNTS = [0.2, 0.3, 0.4, 0.5];

export function DemoIprPanel({
  pairLabel,
  canMark,
  blockedReason = null,
  marks,
  onMark,
  onAmount,
  onRemove,
  editable = false,
}: {
  pairLabel: string | null;
  canMark: boolean;
  blockedReason?: string | null;
  marks: readonly DemoIprMark[];
  onMark: () => void;
  onAmount: (id: string, amountMm: number) => void;
  onRemove: (id: string) => void;
  /** Clinical plan: edit the amount, and skip the simulation notice. */
  editable?: boolean;
}): JSX.Element {
  return (
    <div className="s3-demo-panel" data-testid="demo-ipr-panel">
      <p className="cad-tool-status">
        {editable
          ? "IPR shows where teeth overlap. Change the amount, or remove a mark."
          : "Select a measured contact. The marker is a simulated preview, not a reduction."}
      </p>
      <button type="button" className="cad-tool-btn" disabled={!canMark} onClick={onMark}>
        {canMark && pairLabel ? `Mark ${pairLabel}` : blockedReason ?? "Select two teeth"}
      </button>
      <ul className="s3-demo-list">
        {marks.map((mark) => (
          <li key={mark.id}>
            <span>{mark.label}</span>
            <span className="s3-demo-amounts">
              {editable ? (
                <input
                  type="number"
                  min={0}
                  max={2}
                  step={0.1}
                  aria-label={`${mark.label} amount`}
                  data-testid="screen3-ipr-amount"
                  value={Number((mark.amountMm ?? 0).toFixed(1))}
                  onChange={(event) => {
                    const next = Number(event.target.value);
                    if (Number.isFinite(next)) onAmount(mark.id, Math.min(2, Math.max(0, next)));
                  }}
                />
              ) : null}
              {AMOUNTS.map((amount) => (
                <button
                  key={amount}
                  type="button"
                  className={`cad-tool-btn${(mark.amountMm ?? 0) === amount ? " is-active" : ""}`}
                  onClick={() => onAmount(mark.id, amount)}
                >
                  {amount.toFixed(1)}
                </button>
              ))}
            </span>
            <button type="button" className="cad-tool-btn" onClick={() => onRemove(mark.id)}>
              Remove
            </button>
          </li>
        ))}
      </ul>
      {editable ? null : (
        <p className="s3-demo-warning">SIMULATED PREVIEW — NOT A CLINICAL PRESCRIPTION</p>
      )}
    </div>
  );
}

export function AttachmentEditorPanel({
  toothLabel,
  canPlace,
  shape,
  onShape,
  onPlace,
  attachments,
  onNudge,
  onTurn,
  onRemove,
  selectedId,
  onSelect,
  mode = "translate",
  onMode,
  simulatedPreview = true,
}: {
  toothLabel: string | null;
  canPlace: boolean;
  shape: AttachmentShape;
  onShape: (shape: AttachmentShape) => void;
  onPlace: () => void;
  attachments: readonly DemoAttachment[];
  onNudge: (id: string, axis: 0 | 1 | 2, delta: number) => void;
  onTurn: (id: string, delta: number) => void;
  onRemove: (id: string) => void;
  selectedId?: string | null;
  onSelect?: (id: string) => void;
  mode?: AttachmentTransformMode;
  onMode?: (mode: AttachmentTransformMode) => void;
  simulatedPreview?: boolean;
}): JSX.Element {
  return (
    <div className="s3-demo-panel" data-testid="demo-attachment-panel">
      <p className="cad-tool-status">
        {toothLabel
          ? `Place on ${toothLabel}. Click an attachment on the scan to select it; the Move, Rotate, or Scale gizmo opens automatically.`
          : "Select one tooth before placing an attachment."}
      </p>
      <span className="cad-tool-status">New attachment shape</span>
      <div className="s3-demo-amounts">
        {SHAPES.map((item) => (
          <button
            key={item}
            type="button"
            className={`cad-tool-btn${shape === item ? " is-active" : ""}`}
            onClick={() => onShape(item)}
          >
            {item}
          </button>
        ))}
      </div>
      <button type="button" className="cad-tool-btn" disabled={!canPlace} onClick={onPlace}>
        Place attachment
      </button>
      {attachments.length > 0 ? (
        <div className="s3-flyout-actions" role="group" aria-label="Attachment transform mode">
          {([ ["translate", "Move"], ["rotate", "Rotate"], ["scale", "Scale"] ] as const).map(([value, label]) => (
            <button
              key={value}
              type="button"
              className={`cad-tool-btn${mode === value ? " is-active" : ""}`}
              aria-pressed={mode === value}
              disabled={!selectedId}
              onClick={() => onMode?.(value)}
            >
              {label}
            </button>
          ))}
          <span className="cad-tool-status">
            {selectedId ? "Drag the on-scan handle for precise placement." : "Select an attachment to edit it."}
          </span>
        </div>
      ) : null}
      <ul className="s3-demo-list">
        {attachments.map((item) => (
          <li
            key={item.id}
            className={selectedId === item.id ? "is-selected" : ""}
            data-attachment-id={item.id}
          >
            <button
              type="button"
              className="text-button"
              data-testid={`screen3-attachment-select-${item.id}`}
              aria-pressed={selectedId === item.id}
              onClick={() => onSelect?.(item.id)}
            >
              {item.label} · {item.shape} · {selectedId === item.id ? "Selected" : "Select"}
            </button>
            <span className="s3-demo-amounts">
              <button type="button" className="cad-tool-btn" disabled={selectedId != null && selectedId !== item.id} onClick={() => onNudge(item.id, 0, -0.25)}>−X</button>
              <button type="button" className="cad-tool-btn" disabled={selectedId != null && selectedId !== item.id} onClick={() => onNudge(item.id, 0, 0.25)}>+X</button>
              <button type="button" className="cad-tool-btn" disabled={selectedId != null && selectedId !== item.id} onClick={() => onNudge(item.id, 1, -0.25)}>−Y</button>
              <button type="button" className="cad-tool-btn" disabled={selectedId != null && selectedId !== item.id} onClick={() => onNudge(item.id, 1, 0.25)}>+Y</button>
              <button type="button" className="cad-tool-btn" disabled={selectedId != null && selectedId !== item.id} onClick={() => onNudge(item.id, 2, -0.25)}>−Z</button>
              <button type="button" className="cad-tool-btn" disabled={selectedId != null && selectedId !== item.id} onClick={() => onNudge(item.id, 2, 0.25)}>+Z</button>
              <button type="button" className="cad-tool-btn" disabled={selectedId != null && selectedId !== item.id} onClick={() => onTurn(item.id, -5)}>−5°</button>
              <button type="button" className="cad-tool-btn" disabled={selectedId != null && selectedId !== item.id} onClick={() => onTurn(item.id, 5)}>+5°</button>
            </span>
            <button type="button" className="cad-tool-btn" onClick={() => onRemove(item.id)}>
              Remove
            </button>
          </li>
        ))}
      </ul>
      <p className="s3-demo-note">Attachments follow their tooth through staging. Placement is a reviewable setup feature and is not a clinical prescription.</p>
      <p className="s3-demo-warning">
        {simulatedPreview
          ? "SIMULATED PREVIEW · NOT A TREATMENT PLAN"
          : "REQUIRES DOCTOR REVIEW · NOT APPROVED FOR MANUFACTURING"}
      </p>
    </div>
  );
}

/** Compatibility name used by the isolated demo route. */
export const DemoAttachmentPanel = AttachmentEditorPanel;

export function DemoReview({
  upperCount,
  lowerCount,
  movingTeeth,
  stageIndex,
  stageCount,
  shells,
  ipr,
  attachments,
}: {
  upperCount: number;
  lowerCount: number;
  movingTeeth: number;
  stageIndex: number;
  stageCount: number;
  shells?: { upper?: string; lower?: string; upperSource?: string; lowerSource?: string };
  ipr: readonly DemoIprMark[];
  attachments: readonly DemoAttachment[];
}): JSX.Element {
  return (
    <div className="s3-demo-panel" data-testid="demo-review">
      <p className="s3-demo-warning">NOT CLINICALLY VALIDATED</p>
      <dl className="s3-demo-review">
        <div>
          <dt>Upper shell</dt>
          <dd>{shells?.upper ?? "Not checked"}</dd>
        </div>
        <div>
          <dt>Lower shell</dt>
          <dd>{shells?.lower ?? "Not checked"}</dd>
        </div>
        <div>
          <dt>Upper source</dt>
          <dd>{shells?.upperSource ?? "Not checked"}</dd>
        </div>
        <div>
          <dt>Lower source</dt>
          <dd>{shells?.lowerSource ?? "Not checked"}</dd>
        </div>
        <div>
          <dt>Upper arch</dt>
          <dd>{upperCount} tooth instances</dd>
        </div>
        <div>
          <dt>Lower arch</dt>
          <dd>{lowerCount} tooth instances</dd>
        </div>
        <div>
          <dt>Demo movements</dt>
          <dd>{movingTeeth === 0 ? "None" : `${movingTeeth} preview ${movingTeeth === 1 ? "tooth" : "teeth"}`}</dd>
        </div>
        <div>
          <dt>Stage</dt>
          <dd>
            {stageIndex} of {Math.max(stageCount - 1, 0)}
          </dd>
        </div>
        <div>
          <dt>Simulated IPR</dt>
          <dd>{ipr.length === 0 ? "None" : ipr.map((mark) => `${mark.label} ${(mark.amountMm ?? 0).toFixed(1)} mm`).join(", ")}</dd>
        </div>
        <div>
          <dt>Simulated attachments</dt>
          <dd>
            {attachments.length === 0
              ? "None"
              : attachments.map((item) => `${item.label} ${item.shape}`).join(", ")}
          </dd>
        </div>
      </dl>
      <p className="s3-demo-note">Presentation summary. Not a treatment plan and not a clinical acceptance.</p>
    </div>
  );
}
