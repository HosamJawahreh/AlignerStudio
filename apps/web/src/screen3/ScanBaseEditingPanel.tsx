import type { ScanBaseEditingContext } from "./types";

export function ScanBaseEditingPanel({ context }: { context: ScanBaseEditingContext | null }) {
  if (!context) {
    return (
      <section data-testid="scan-base-editing">
        <h3>Scan base editing</h3>
        <p role="status">Base editing capability is unavailable for this plan revision.</p>
      </section>
    );
  }

  return (
    <section
      data-testid="scan-base-editing"
      data-session-id={context.session_id}
      data-revision-id={context.revision_id}
      data-geometry-state={context.geometry_state}
    >
      <header className="s3-base-header">
        <div>
          <h3>Scan base tools</h3>
          <p>This plan revision has no editable scan-base surface.</p>
        </div>
        <span className="s3-base-status" data-state="blocked">
          Unavailable
        </span>
      </header>
      <p className="s3-base-blocker" role="status">
        {context.blocker_message}
      </p>
      <div className="s3-base-tool-list" aria-label="Base geometry tools">
        {[
          ["holo", "Holo", "Smooth contour base for a clean, continuous margin"],
          ["horseshoe", "Horseshoe", "Open posterior form with a controlled inner boundary"],
          ["sculpt", "Sculpt", "Local base refinement with a validated surface"],
          ["professional-cut", "Professional cut", "Precise cut plane, angle and retained side"],
        ].map(([id, label, description]) => (
          <div
            className="s3-base-tool"
            key={id}
            data-testid="scan-base-tool"
            data-tool={id}
            aria-disabled="true"
            title="Unavailable until a validated, source-bound base region exists."
          >
            <span className={`s3-base-tool-icon s3-base-tool-icon-${id}`} aria-hidden="true">
              {id === "professional-cut" ? "CUT" : id === "horseshoe" ? "HS" : id === "sculpt" ? "SC" : "HO"}
            </span>
            <div className="s3-base-tool-copy">
              <strong>{label}</strong>
              <span>{description}</span>
            </div>
            <span className="s3-base-tool-state">Locked</span>
          </div>
        ))}
      </div>
      <section className="s3-base-workflow" aria-labelledby="s3-base-workflow-title">
        <h4 id="s3-base-workflow-title">Editing workflow</h4>
        <ol>
          <li data-state={context.base_region_state.toLowerCase()}>
            <span>Identify editable base region</span>
            <strong>Blocked</strong>
          </li>
          <li data-state="unavailable">
            <span>Preview operation on scan</span>
            <strong>Unavailable</strong>
          </li>
          <li data-state="unavailable">
            <span>Validate and apply</span>
            <strong>Unavailable</strong>
          </li>
        </ol>
      </section>
      <p className="s3-base-integrity">
        No preview or edit has been generated. The accepted scan and tooth geometry remain
        unchanged. No base-edit history is recorded.
      </p>
      <details className="s3-base-capability">
        <summary>Capability and geometry status</summary>
        <dl>
          <div>
            <dt>Revision-bound capability reporting</dt>
            <dd data-state={context.capability_reporting_state}>Implemented</dd>
          </div>
          <div>
            <dt>Source base-region identification</dt>
            <dd data-state={context.base_region_state}>Blocked</dd>
          </div>
          <div>
            <dt>Geometry operations</dt>
            <dd data-state={context.geometry_operations_state}>Not implemented</dd>
          </div>
          <div>
            <dt>Geometry validation</dt>
            <dd data-state={context.validation_state}>Not run</dd>
          </div>
        </dl>
        <p>Available operations: none.</p>
        <ul>
          {context.operations.map((operation) => (
            <li
              key={operation.id}
              data-testid="scan-base-operation"
              data-operation={operation.id}
              data-state={operation.state}
            >
              <strong>{operation.label}</strong>
              <span>Blocked · not implemented</span>
            </li>
          ))}
        </ul>
      </details>
    </section>
  );
}
