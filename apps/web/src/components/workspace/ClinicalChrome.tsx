import type { ReactNode } from "react";
import type {
  FeedbackModel,
  InspectorModel,
  SegmentationReviewModel,
  ToolItem,
  ToothReviewLabel,
  UnavailableToolNote,
} from "../../interaction/model";
import type { WidgetModel } from "../../interaction/widgets";

export function SegmentationReviewStrip({
  model,
  patientReference,
  compact = false,
}: {
  model: SegmentationReviewModel;
  patientReference: string | null;
  /** When true, the header status owns the narrative and this strip keeps evidence only. */
  compact?: boolean;
}): JSX.Element {
  const caseLabel = patientReference?.trim() || "No case";
  return (
    <section
      className="segmentation-review-strip"
      data-testid="segmentation-review-strip"
      data-segmentation-kind={model.kind}
      aria-label="Segmentation review"
    >
      <div className="segmentation-review-primary">
        <span className="eyebrow">Segmentation review</span>
        <strong data-testid="analysis-segmentation-state">{model.headline}</strong>
        {compact ? null : (
          <p data-testid="segmentation-review-summary-line">
            {model.instanceCountLabel} instances · Upper {model.upperCountLabel} / Lower{" "}
            {model.lowerCountLabel} · Identity requires review · No FDI assigned
          </p>
        )}
      </div>
      <dl className="segmentation-review-facts">
        <div>
          <dt>Case</dt>
          <dd>{caseLabel}</dd>
        </div>
        <div>
          <dt>Identity</dt>
          <dd data-testid="unresolved-identity-count">{model.unresolvedIdentityLabel}</dd>
        </div>
        <div>
          <dt>Status</dt>
          <dd data-testid="segmentation-provenance">{model.provenanceLabel}</dd>
        </div>
      </dl>
      {compact ? null : (
        <p className="segmentation-review-next">
          <span className="eyebrow">Review</span> {model.nextStep}
        </p>
      )}
      <p className="segmentation-review-limit" data-testid="missing-tooth-statement">
        {model.missingToothStatement}
      </p>
      <details className="segmentation-technical-details" data-testid="segmentation-strip-technical">
        <summary>Technical details</summary>
        {model.runtimeBlocker ? (
          <p className="segmentation-review-blocker" data-testid="segmentation-runtime-blocker">
            {model.runtimeBlocker}
          </p>
        ) : null}
        <p data-testid="segmentation-strip-what">{model.whatHappened}</p>
        <dl>
          <div>
            <dt>Instances</dt>
            <dd data-testid="analysis-tooth-count">{model.instanceCountLabel}</dd>
          </div>
          <div>
            <dt>Upper / Lower</dt>
            <dd>
              {model.upperCountLabel} / {model.lowerCountLabel}
            </dd>
          </div>
          {model.confidenceLabel ? (
            <div>
              <dt>Confidence</dt>
              <dd>{model.confidenceLabel}</dd>
            </div>
          ) : null}
          {model.advanced.map((row) => (
            <div key={row.label}>
              <dt>{row.label}</dt>
              <dd>{row.value}</dd>
            </div>
          ))}
        </dl>
      </details>
    </section>
  );
}

export function DentalArchMap({
  entries,
  kind,
  selectedKeys,
  hoveredKey,
  onSelect,
  onHover,
}: {
  entries: readonly ToothReviewLabel[];
  kind: SegmentationReviewModel["kind"];
  selectedKeys: readonly string[];
  hoveredKey: string | null;
  onSelect: (toothRef: string, additive: boolean) => void;
  onHover: (toothRef: string | null) => void;
}): JSX.Element {
  const blocked =
    kind === "blocked_by_environment" || kind === "failed" || kind === "not_available" || kind === "not_run";
  const upper = entries.filter((entry) => entry.arch === "upper");
  const lower = entries.filter((entry) => entry.arch === "lower");
  const other = entries.filter((entry) => entry.arch == null);

  return (
    <div
      className="dental-arch-map"
      data-testid="dental-arch-map"
      data-map-state={blocked ? "unavailable" : entries.length === 0 ? "empty" : "ready"}
      onMouseLeave={() => onHover(null)}
    >
      <span className="eyebrow">Dental map</span>
      {blocked ? (
        <p data-testid="dental-map-unavailable">
          Segmentation is {kind.replaceAll("_", " ")}. This is not zero teeth.
        </p>
      ) : entries.length === 0 ? (
        <p>No persisted tooth instances.</p>
      ) : (
        <>
          <p className="dental-map-note">Persisted instances only. Empty space is not a missing tooth.</p>
          <ArchRow
            label="Upper"
            entries={upper}
            selectedKeys={selectedKeys}
            hoveredKey={hoveredKey}
            onSelect={onSelect}
            onHover={onHover}
          />
          <ArchRow
            label="Lower"
            entries={lower}
            selectedKeys={selectedKeys}
            hoveredKey={hoveredKey}
            onSelect={onSelect}
            onHover={onHover}
          />
          {other.length > 0 ? (
            <ArchRow
              label="Arch not set"
              entries={other}
              selectedKeys={selectedKeys}
              hoveredKey={hoveredKey}
              onSelect={onSelect}
              onHover={onHover}
            />
          ) : null}
        </>
      )}
    </div>
  );
}

function ArchRow({
  label,
  entries,
  selectedKeys,
  hoveredKey,
  onSelect,
  onHover,
}: {
  label: string;
  entries: readonly ToothReviewLabel[];
  selectedKeys: readonly string[];
  hoveredKey: string | null;
  onSelect: (toothRef: string, additive: boolean) => void;
  onHover: (toothRef: string | null) => void;
}): JSX.Element {
  return (
    <div className="dental-arch-row">
      <span>{label}</span>
      <div role="listbox" aria-label={`${label} teeth`} aria-multiselectable="true">
        {entries.length === 0 ? <small>None persisted</small> : null}
        {entries.map((entry) => {
          const selected = selectedKeys.includes(entry.toothRef);
          const hovered = hoveredKey === entry.toothRef;
          return (
            <button
              key={entry.toothRef}
              type="button"
              role="option"
              aria-selected={selected}
              className={`dental-map-item${selected ? " is-selected" : ""}${hovered ? " is-hovered" : ""}${entry.unresolved ? " is-unresolved" : ""}${entry.fixture ? " is-fixture" : ""}`}
              data-testid={`dental-map-${entry.toothRef}`}
              data-tooth-ref={entry.toothRef}
              data-fixture={entry.fixture ? "true" : "false"}
              title={
                entry.fixture
                  ? `${entry.toothRef} · fixture / test-only · identity not patient inference`
                  : entry.unresolved
                    ? `${entry.toothRef} · identity not resolved`
                    : entry.text
              }
              onMouseEnter={() => onHover(entry.toothRef)}
              onFocus={() => onHover(entry.toothRef)}
              onClick={(event) => onSelect(entry.toothRef, event.shiftKey || event.metaKey || event.ctrlKey)}
            >
              {entry.text}
            </button>
          );
        })}
      </div>
    </div>
  );
}

function ToolButton({ tool, onTool }: { tool: ToolItem; onTool: (id: string) => void }): JSX.Element {
  const availability = tool.availability ?? (tool.available ? "available" : "unavailable");
  const executable = availability === "available" || availability === "requires_review" || availability === "stale";
  return (
    <button
      type="button"
      className={tool.active ? "viewer-tool is-active" : "viewer-tool"}
      disabled={!executable}
      title={`${tool.reason}${tool.shortcut ? ` Shortcut ${tool.shortcut}.` : ""}`}
      aria-keyshortcuts={tool.shortcut}
      data-testid={`tool-${tool.id}`}
      data-availability={availability}
      onClick={() => onTool(tool.id)}
    >
      {tool.label}
    </button>
  );
}

export function ContextualWorkspaceToolbar({
  tools,
  advanced = [],
  unavailable,
  selectionCount,
  onTool,
  extra,
  context,
}: {
  tools: readonly ToolItem[];
  advanced?: readonly ToolItem[];
  unavailable: readonly UnavailableToolNote[];
  /** Selection identity lives on the selection widget, so this count is not rendered. */
  selectionCount?: number;
  onTool: (id: string) => void;
  extra?: ReactNode;
  context?: string;
}): JSX.Element {
  void selectionCount;
  return (
    <div
      className="contextual-workspace-toolbar"
      data-testid="contextual-toolbar"
      data-toolbar-context={context}
      role="toolbar"
      aria-label="Viewport tools"
    >
      {tools.map((tool) => (
        <ToolButton key={tool.id} tool={tool} onTool={onTool} />
      ))}
      {extra}
      {advanced.length > 0 ? (
        <details className="toolbar-advanced" data-testid="toolbar-advanced">
          <summary>More</summary>
          <div className="toolbar-advanced-tools">
            {advanced.map((tool) => (
              <ToolButton key={tool.id} tool={tool} onTool={onTool} />
            ))}
          </div>
        </details>
      ) : null}
      {unavailable.length > 0 ? (
        <details className="toolbar-unavailable" data-testid="toolbar-unavailable">
          <summary>Unavailable</summary>
          <ul>
            {unavailable.map((note) => (
              <li key={note.id} data-availability={note.availability ?? "unavailable"} data-tool-id={note.id}>
                <strong>{note.label}.</strong> {note.reason}
              </li>
            ))}
          </ul>
        </details>
      ) : null}
    </div>
  );
}

export function AdaptiveInspector({
  model,
  minimized,
  onToggle,
}: {
  model: InspectorModel;
  minimized: boolean;
  onToggle: () => void;
}): JSX.Element {
  return (
    <section
      className={`adaptive-inspector${minimized ? " is-minimized" : ""}`}
      data-testid="adaptive-inspector"
      data-inspector-mode={model.mode}
      data-inspector-workspace={model.workspace ?? ""}
    >
      <header>
        <span className="eyebrow">Inspector</span>
        <button type="button" className="text-button" onClick={onToggle} data-testid="inspector-toggle">
          {minimized ? "Show" : "Hide"}
        </button>
      </header>
      {minimized ? null : (
        <>
          <h2>{model.title}</h2>
          {model.rows.map((row) => (
            <div
              className="cad-stat-row"
              key={row.label}
              data-testid={row.testId}
              data-readiness-surface={row.testId === "inspector-readiness" ? "primary" : undefined}
            >
              <span>{row.label}</span>
              <strong>{row.value}</strong>
            </div>
          ))}
          {model.actions.length > 0 ? (
            <p className="inspector-actions" data-testid="inspector-actions">
              {model.actions.join(" · ")}
            </p>
          ) : null}
          {model.limitations.length > 0 ? (
            <ul className="inspector-limitations">
              {model.limitations.map((item) => (
                <li key={item}>{item}</li>
              ))}
            </ul>
          ) : null}
          {model.recovery ? (
            <dl className="inspector-recovery" data-testid="failure-recovery">
              <div>
                <dt>Source data</dt>
                <dd>{model.recovery.sourceData}</dd>
              </div>
              <div>
                <dt>Retry</dt>
                <dd>{model.recovery.retry}</dd>
              </div>
              <div>
                <dt>Now</dt>
                <dd>{model.recovery.now}</dd>
              </div>
              <div>
                <dt>Other steps</dt>
                <dd>{model.recovery.otherSteps}</dd>
              </div>
            </dl>
          ) : null}
          {model.advanced.length > 0 ? (
            <details data-testid="inspector-advanced">
              <summary>Advanced details</summary>
              {model.advanced.map((row) => (
                <div className="cad-stat-row" key={row.label}>
                  <span>{row.label}</span>
                  <strong>{row.value}</strong>
                </div>
              ))}
            </details>
          ) : null}
        </>
      )}
    </section>
  );
}

export function PrimaryStatus({
  feedback,
  compact = false,
}: {
  feedback: FeedbackModel;
  /** Hide the long sentence when the processing overlay already shows it. */
  compact?: boolean;
}): JSX.Element {
  return (
    <div
      className={`primary-status is-${feedback.state}`}
      data-testid="primary-status"
      data-status-surface="primary"
      data-feedback-state={feedback.state}
      data-progress-mode={feedback.progressMode}
    >
      <strong>
        {feedback.state === "requires_review"
          ? "Needs review"
          : feedback.state === "not_available"
            ? "Unavailable"
            : feedback.state.replaceAll("_", " ")}
      </strong>
      {feedback.distinction ? <span>{feedback.distinction}</span> : null}
      {compact ? null : feedback.phaseLabel ? <span>{feedback.phaseLabel}</span> : null}
      {compact ? null : <span>{feedback.whatHappened}</span>}
      {compact ? null : feedback.elapsedLabel ? <span>{feedback.elapsedLabel}</span> : null}
      {feedback.state === "processing" && !compact ? (
        <span data-testid="remaining-time">{feedback.remainingNote}</span>
      ) : null}
      {feedback.progressMode === "indeterminate" && !compact ? <span>Progress indeterminate</span> : null}
      {feedback.benchmarkNote ? <span>{feedback.benchmarkNote}</span> : null}
    </div>
  );
}

export function WorkflowOrientation({
  where,
  now,
  next,
}: {
  where: string;
  now: string;
  next: string;
}): JSX.Element {
  return (
    <p className="workflow-orientation" data-testid="workflow-orientation">
      <span data-testid="workflow-where">{where}</span>
      <span>{now}</span>
      <span data-testid="workflow-next">{next}</span>
    </p>
  );
}

export function SmartWidgets({ models }: { models: readonly WidgetModel[] }): JSX.Element | null {
  if (models.length === 0) return null;
  return (
    <div className="smart-widget-row" data-testid="smart-widgets">
      {models.map((model) => (
        <div key={model.id} className="smart-widget" data-testid={model.testId} data-widget={model.id}>
          <span className="eyebrow">{model.eyebrow}</span>
          <strong>{model.value}</strong>
          {model.detail ? <span>{model.detail}</span> : null}
        </div>
      ))}
    </div>
  );
}

export function SelectionWidget({
  label,
  count,
}: {
  label: string | null;
  count: number;
}): JSX.Element | null {
  if (count === 0) return null;
  return (
    <div className="smart-widget" data-testid="selection-widget">
      <span className="eyebrow">{count === 1 ? "Selected tooth" : "Selection"}</span>
      <strong>{label ?? `${count} teeth`}</strong>
    </div>
  );
}
