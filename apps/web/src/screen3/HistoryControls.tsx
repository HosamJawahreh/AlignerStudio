/**
 * Screen 3 history (blueprint §9.10, §12): undo, redo, compare and restore.
 *
 * - The version list, the head and undo/redo availability are the server's history
 *   document; there is no client-side stack. Undo, redo and restore are server mutations
 *   with the head as `base_version_id`, and each appends a new immutable version.
 * - A 409 `version_conflict` re-reads the server state and is reported, never retried.
 * - Compare shows the server's per-tooth pose delta, and only while the compared pair
 *   still ends at the head.
 * - Mod+Z / Mod+Shift+Z call undo / redo, except while typing in a field.
 * - `compact` renders only the undo/redo pair for the top bar. Version identities stay in
 *   data attributes; the list shows an ordinal, the operation and the time.
 */

import { useEffect, useState } from "react";
import { clinicalMessage, operationLabel, timeLabel } from "./clinicalText";
import {
  mutationsAllowed,
  usePlanningState,
  type MutationOutcome,
  type PlanningStore,
} from "./planningStore";
import type { VersionView } from "./types";

export interface HistoryControlsProps {
  planning: PlanningStore;
  /** Bind Mod+Z / Mod+Shift+Z on the window. */
  keyboard?: boolean;
  /** Only the undo/redo pair (top bar). */
  compact?: boolean;
  /** Show the undo/redo pair in the full panel. */
  undoRedo?: boolean;
  className?: string;
}

interface Notice {
  kind: "ok" | "error";
  code: string;
  text: string;
}

function noticeFor(outcome: MutationOutcome): Notice {
  switch (outcome.status) {
    case "committed":
      return {
        kind: "ok",
        code: outcome.idempotent ? "idempotent" : "committed",
        text: `${operationLabel(outcome.version.operation)} saved.`,
      };
    case "conflict":
      return { kind: "error", code: "version_conflict", text: clinicalMessage("version_conflict") };
    case "rejected":
      return { kind: "error", code: outcome.error.code, text: clinicalMessage(outcome.error.code) };
    case "refused":
      return { kind: "error", code: outcome.reason, text: clinicalMessage(outcome.reason) };
    default:
      return { kind: "ok", code: outcome.status, text: "" };
  }
}

function typingTarget(target: EventTarget | null): boolean {
  if (!(target instanceof HTMLElement)) return false;
  return (
    target.isContentEditable ||
    target instanceof HTMLInputElement ||
    target instanceof HTMLTextAreaElement ||
    target instanceof HTMLSelectElement
  );
}

function VersionRow({
  version,
  ordinal,
  busy,
  allowed,
  confirming,
  onCompare,
  onRestore,
  onConfirm,
  onCancel,
}: {
  version: VersionView;
  ordinal: number;
  busy: boolean;
  allowed: boolean;
  confirming: boolean;
  onCompare: () => void;
  onRestore: () => void;
  onConfirm: () => void;
  onCancel: () => void;
}) {
  return (
    <li
      className={`s3-version ${version.is_head ? "is-head" : ""}`}
      data-testid="history-version"
      data-version-id={version.version_id}
      data-operation={version.operation}
      data-head={version.is_head ? "true" : "false"}
    >
      <span className="s3-version-ordinal">{ordinal}</span>
      <span className="s3-version-label">{operationLabel(version.operation)}</span>
      <time className="s3-muted" dateTime={version.created_at}>
        {timeLabel(version.created_at)}
      </time>
      {version.is_head ? (
        <span className="s3-chip" data-testid="history-head-badge">
          Current
        </span>
      ) : confirming ? (
        <span className="s3-version-actions" data-testid="history-restore-prompt">
          <button
            type="button"
            className="text-button"
            data-testid="history-restore-confirm"
            disabled={busy || !allowed}
            onClick={onConfirm}
          >
            Restore
          </button>
          <button
            type="button"
            className="text-button"
            data-testid="history-restore-cancel"
            onClick={onCancel}
          >
            Cancel
          </button>
        </span>
      ) : (
        <span className="s3-version-actions">
          <button
            type="button"
            className="text-button"
            data-testid="history-compare"
            disabled={busy}
            onClick={onCompare}
          >
            Compare
          </button>
          <button
            type="button"
            className="text-button"
            data-testid="history-restore"
            disabled={busy || !allowed}
            onClick={onRestore}
          >
            Restore…
          </button>
        </span>
      )}
    </li>
  );
}

export function HistoryControls({
  planning,
  keyboard = true,
  compact = false,
  undoRedo = true,
  className,
}: HistoryControlsProps) {
  const history = usePlanningState(planning, (state) => state.history);
  const plan = usePlanningState(planning, (state) => state.plan);
  const comparison = usePlanningState(planning, (state) => state.comparison);
  const mutating = usePlanningState(planning, (state) => state.mutating);
  const allowed = usePlanningState(planning, mutationsAllowed);
  const [notice, setNotice] = useState<Notice | null>(null);
  const [confirming, setConfirming] = useState<string | null>(null);
  const [requested, setRequested] = useState<{ a: string; b: string } | null>(null);
  const [comparing, setComparing] = useState(false);

  const busy = mutating !== null;
  const head = history?.head_version_id ?? null;
  const canUndo = allowed && !busy && history?.undo_available === true;
  const canRedo = allowed && !busy && history?.redo_available === true;

  const run = async (action: () => Promise<MutationOutcome>) => {
    setConfirming(null);
    setNotice(noticeFor(await action()));
  };

  useEffect(() => {
    if (!keyboard) return;
    const onKey = (event: KeyboardEvent) => {
      if (!(event.ctrlKey || event.metaKey) || event.altKey) return;
      if (event.key.toLowerCase() !== "z" || typingTarget(event.target)) return;
      event.preventDefault();
      if (event.shiftKey) {
        if (canRedo) void run(() => planning.redo());
      } else if (canUndo) {
        void run(() => planning.undo());
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  });

  const buttons = (
    <div className="s3-undo-redo">
      <button
        type="button"
        className="text-button"
        data-testid="history-undo"
        disabled={!canUndo}
        title="Undo (Ctrl+Z)"
        aria-label="Undo"
        aria-keyshortcuts="Control+Z Meta+Z"
        onClick={() => void run(() => planning.undo())}
      >
        Undo
      </button>
      <button
        type="button"
        className="text-button"
        data-testid="history-redo"
        disabled={!canRedo}
        title="Redo (Ctrl+Shift+Z)"
        aria-label="Redo"
        aria-keyshortcuts="Control+Shift+Z Meta+Shift+Z"
        onClick={() => void run(() => planning.redo())}
      >
        Redo
      </button>
    </div>
  );
  const noticeLine = notice ? (
    <p
      className={`s3-notice ${notice.kind === "error" ? "is-error" : ""}`}
      role={notice.kind === "error" ? "alert" : "status"}
      data-testid="history-notice"
      data-code={notice.code}
    >
      {notice.text}
    </p>
  ) : null;

  if (compact) {
    return (
      <div
        className={`s3-history-compact ${className ?? ""}`.trim()}
        data-testid="history-quick"
        data-state={history && plan ? "ready" : "no_plan"}
      >
        {buttons}
        {notice?.kind === "error" ? noticeLine : null}
      </div>
    );
  }

  if (!history || !plan) {
    return (
      <section
        className={`s3-history ${className ?? ""}`.trim()}
        data-testid="history-controls"
        data-state="no_plan"
      >
        <p className="s3-muted">No plan loaded.</p>
      </section>
    );
  }

  const compare = async (versionId: string) => {
    if (!head) return;
    const pair = { a: versionId, b: head };
    setRequested(pair);
    setComparing(true);
    try {
      const doc = await planning.compare(pair.a, pair.b);
      if (!doc)
        setNotice({
          kind: "error",
          code: planning.getState().lastError?.code ?? "compare_failed",
          text: "Compare failed.",
        });
    } finally {
      setComparing(false);
    }
  };

  const ordinalOf = new Map(history.versions.map((version, index) => [version.version_id, index]));
  const shown =
    requested &&
    comparison &&
    comparison.version_a === requested.a &&
    comparison.version_b === requested.b
      ? comparison
      : null;
  const compareStale = shown !== null && shown.version_b !== head;
  const fdi = new Map(plan.teeth.map((tooth) => [tooth.tooth_ref, tooth.accepted_fdi]));

  return (
    <section
      className={`s3-history ${className ?? ""}`.trim()}
      aria-label="Plan history"
      data-testid="history-controls"
      data-state="ready"
      data-session-id={history.session_id}
    >
      <div className="s3-history-head">
        <span data-testid="history-head" data-version-id={head ?? ""}>
          {history.versions.length} {history.versions.length === 1 ? "change" : "changes"}
        </span>
        {undoRedo ? buttons : null}
      </div>
      {noticeLine}

      <ol className="s3-versions" data-testid="history-versions">
        {[...history.versions].reverse().map((version) => (
          <VersionRow
            key={version.version_id}
            version={version}
            ordinal={ordinalOf.get(version.version_id) ?? 0}
            busy={busy || comparing}
            allowed={allowed}
            confirming={confirming === version.version_id}
            onCompare={() => void compare(version.version_id)}
            onRestore={() => setConfirming(version.version_id)}
            onConfirm={() => void run(() => planning.restore(version.version_id))}
            onCancel={() => setConfirming(null)}
          />
        ))}
      </ol>

      {requested ? (
        <div
          className="s3-compare"
          data-testid="history-compare-panel"
          data-version-a={requested.a}
          data-version-b={requested.b}
        >
          <div className="s3-section-label">
            Change {ordinalOf.get(requested.a) ?? "?"} compared with current
          </div>
          {comparing ? (
            <p className="s3-muted" role="status">
              Comparing…
            </p>
          ) : null}
          {compareStale ? (
            <p className="s3-muted" role="status" data-testid="history-compare-stale">
              The plan changed since this comparison; compare again.
            </p>
          ) : null}
          {shown && !compareStale ? (
            shown.changed_teeth.length === 0 ? (
              <p className="s3-muted" data-testid="history-compare-empty">
                No tooth differs.
              </p>
            ) : (
              <table className="s3-table" data-testid="history-compare-table">
                <thead>
                  <tr>
                    <th>Tooth</th>
                    <th>Move mm</th>
                    <th>Turn °</th>
                  </tr>
                </thead>
                <tbody>
                  {shown.teeth
                    .filter((row) => row.changed)
                    .map((row) => (
                      <tr
                        key={row.tooth_ref}
                        data-testid="history-compare-row"
                        data-tooth-ref={row.tooth_ref}
                        data-role-a={row.role_a}
                        data-role-b={row.role_b}
                      >
                        <td>{fdi.get(row.tooth_ref) ?? "—"}</td>
                        <td>{row.translation_delta_norm_mm?.toFixed(2) ?? "—"}</td>
                        <td
                          data-testid="history-compare-dofs"
                          data-dofs-delta={row.dofs_delta ? JSON.stringify(row.dofs_delta) : ""}
                        >
                          {row.rotation_delta_deg?.toFixed(1) ?? "—"}
                        </td>
                      </tr>
                    ))}
                </tbody>
              </table>
            )
          ) : null}
        </div>
      ) : null}
      <span hidden data-testid="history-provenance" data-review={history.source_review_sha256} />
    </section>
  );
}
