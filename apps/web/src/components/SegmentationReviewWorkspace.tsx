import { useState } from "react";
import type { SegmentationState } from "@alignerstudio/contracts";
import type { SegmentationReviewRequest } from "./SegmentationReviewForm";
import { reviewIdentity, reviewLayerModel } from "../viewer/fv03Review";
import {
  NO_CANDIDATE_BODY,
  NO_CANDIDATE_SCAN,
  NO_CANDIDATE_TITLE,
  SEGMENTATION_UNAVAILABLE_SCAN,
  SEGMENTATION_UNAVAILABLE_TITLE,
  buildSegmentationReviewPresentation,
  nextMergePartner,
  type SegmentationReviewPresentation,
} from "../viewer/segmentationReviewUx";
import { archIdentityDerived, type CaseToothIdentity } from "../workspace/toothIdentity";

interface SegmentationReviewWorkspaceProps {
  arch: "upper" | "lower";
  segmentation?: SegmentationState | null;
  sourceSha?: string | null;
  preparedSha?: string | null;
  selectedInstanceId?: string | null;
  presentationGingiva?: boolean;
  disabled?: boolean;
  environmentBlocked?: boolean;
  /** Collapsed engineering text for blocked environments. */
  runtimeBlocker?: string | null;
  onUseImportedSegmentation?: (() => void) | null;
  onArch: (arch: "upper" | "lower") => void;
  onReview: (request: SegmentationReviewRequest) => void;
  onSelectInstance: (instanceId: string) => void;
  onPresentationGingiva: (visible: boolean) => void;
  /** Camera focus on the selected tooth. Optional so tests stay stable. */
  onFocusSelection?: ((instanceId: string) => void) | null;
  /** overlay covers the viewport. banner sits beside the scan. */
  layout?: "overlay" | "banner";
  toothIdentity?: CaseToothIdentity | null;
}

function usePresentation(props: SegmentationReviewWorkspaceProps): SegmentationReviewPresentation {
  const presentation = buildSegmentationReviewPresentation({
    segmentation: props.segmentation,
    sourceSha: props.sourceSha,
    preparedSha: props.preparedSha,
    selectedInstanceId: props.selectedInstanceId,
    environmentBlocked: props.environmentBlocked,
  });
  const blocker = props.runtimeBlocker?.trim();
  if (!blocker) return presentation;
  if (presentation.technical.blocker !== "not recorded") return presentation;
  return {
    ...presentation,
    technical: { ...presentation.technical, blocker },
  };
}

export function SegmentationReviewNav(props: SegmentationReviewWorkspaceProps) {
  const presentation = usePresentation(props);
  const { arch, onArch } = props;
  return (
    <section
      className="segmentation-review-nav"
      data-testid="segmentation-review-nav"
      data-review-state={presentation.state}
    >
      <ol className="segmentation-progression" data-testid="segmentation-progression">
        <li data-step="review" className={presentation.workflowStep === "review" ? "is-current" : undefined}>
          Review Segmentation
        </li>
        <li data-step="correct" className={presentation.workflowStep === "correct" ? "is-current" : undefined}>
          Correct
        </li>
        <li data-step="verify" className={presentation.workflowStep === "verify" ? "is-current" : undefined}>
          Verify Segmentation
        </li>
      </ol>
      <p data-testid="segmentation-verification-note">
        Verify Segmentation records doctor review completion. It is not clinical verification.
      </p>
      <div className="cad-quick-actions" role="group" aria-label="Arch">
        {(["upper", "lower"] as const).map((item) => (
          <button
            key={item}
            type="button"
            className={item === arch ? "text-button is-current" : "text-button"}
            data-testid={`segmentation-arch-${item}`}
            onClick={() => onArch(item)}
          >
            {item}
          </button>
        ))}
      </div>
      {props.toothIdentity ? (
        <section className="segmentation-missing-candidates" data-testid="missing-tooth-candidates">
          <h3>Missing-tooth candidates</h3>
          {(["upper", "lower"] as const).map((candidateArch) => {
            const identity = props.toothIdentity?.byArch[candidateArch];
            if (!identity || !archIdentityDerived(identity, candidateArch)) return null;
            const candidates = identity.missing_candidates ?? [];
            return (
              <div key={candidateArch} data-arch={candidateArch}>
                <strong>{candidateArch === "upper" ? "Upper" : "Lower"}</strong>
                {candidates.length === 0 ? (
                  <p>No unassigned FDI positions were reported.</p>
                ) : (
                  <ul>
                    {candidates.map((candidate) => (
                      <li key={candidate.fdi_candidate} data-status={candidate.status}>
                        FDI {candidate.fdi_candidate} ·{" "}
                        {candidate.status === "likely_missing"
                          ? "Likely missing · review required"
                          : candidate.status === "duplicate_or_ambiguous"
                            ? "Ambiguous tooth identity · review required"
                            : "Uncertain · review required"}
                        <small>
                          {candidate.evidence.join("; ")}. {candidate.reasons.join("; ")}
                        </small>
                      </li>
                    ))}
                  </ul>
                )}
              </div>
            );
          })}
          <p>Unobserved positions are not confirmed absent; scan coverage and residual roots are not assessed.</p>
        </section>
      ) : null}
      {presentation.hasCandidate ? <ToothVerificationTable {...props} presentation={presentation} /> : null}
    </section>
  );
}

export function SegmentationReviewSummary({
  presentation,
}: {
  presentation: SegmentationReviewPresentation;
}) {
  if (!presentation.hasCandidate) return null;
  return (
    <div className="segmentation-review-summary" data-testid="segmentation-review-summary">
      <p>{presentation.summary}</p>
      <div className="segmentation-status-chips" data-testid="segmentation-status-chips">
        {presentation.chips.map((chip) => (
          <span key={chip} className="segmentation-chip">
            {chip}
          </span>
        ))}
      </div>
      <p data-testid="segmentation-boundary-status">
        Boundary correction {presentation.boundaryStatus}. {presentation.boundaryBlocker}
      </p>
      {presentation.staleDownstream.length > 0 ? (
        <p data-testid="segmentation-stale-downstream">
          Stale after doctor edit: {presentation.staleDownstream.join(", ")}
        </p>
      ) : null}
    </div>
  );
}

export function SegmentationUnavailableState(props: SegmentationReviewWorkspaceProps) {
  const presentation = usePresentation(props);
  const [open, setOpen] = useState(false);
  if (presentation.hasCandidate) return null;
  const blocked = presentation.state === "ENVIRONMENT_BLOCKED";
  const layout = props.layout ?? "overlay";
  const title =
    layout === "banner"
      ? blocked
        ? "Segmentation unavailable"
        : "No segmentation stored"
      : blocked
        ? SEGMENTATION_UNAVAILABLE_TITLE
        : NO_CANDIDATE_TITLE;
  const body =
    layout === "banner"
      ? blocked
        ? "Segmentation cannot run on this computer."
        : "No segmentation is stored. The viewport is the imported scan."
      : blocked
        ? "Segmentation cannot run on this computer."
        : NO_CANDIDATE_BODY;
  return (
    <div
      className={layout === "banner" ? "segmentation-status-banner" : "segmentation-unavailable"}
      data-testid="segmentation-unavailable"
      data-review-layout={layout}
      data-review-state={presentation.state}
    >
      <h2>{title}</h2>
      <p data-testid="segmentation-primary-explanation">{body}</p>
      {layout === "banner" ? null : (
        <p>{blocked ? SEGMENTATION_UNAVAILABLE_SCAN : NO_CANDIDATE_SCAN}</p>
      )}
      <TechnicalDetails presentation={presentation} open={open} onToggle={setOpen} includeLayers={false} />
    </div>
  );
}

export function SegmentationReviewActions(props: SegmentationReviewWorkspaceProps) {
  const presentation = usePresentation(props);
  const [technicalOpen, setTechnicalOpen] = useState(false);
  const [identityLabel, setIdentityLabel] = useState("");
  const [comment, setComment] = useState("");
  if (!presentation.hasCandidate) return null;
  const instances = props.segmentation?.review?.instances ?? [];
  const selected = instances.find((instance) => instance.instance_id === presentation.selectedId) ?? null;
  const partner = nextMergePartner(instances, presentation.selectedId);
  const selectedIdentity = selected ? reviewIdentity(selected) : null;
  const { disabled = false, onReview, presentationGingiva = false, onPresentationGingiva, onFocusSelection } =
    props;
  return (
    <div className="segmentation-review-actions" data-testid="segmentation-review-actions">
      {selected ? (
        <div className="cad-quick-actions segmentation-actions" data-testid="segmentation-context-actions">
          <span data-testid="segmentation-selected-label">{presentation.selectedIdentity}</span>
          {selectedIdentity?.visualLabel ? (
            <span
              className="segmentation-chip"
              data-testid="segmentation-visual-identity-label"
              data-identity-truth={selectedIdentity.doctorAuthoredTruth}
            >
              {selectedIdentity.visualLabel} · {selectedIdentity.doctorAuthoredTruth}
            </span>
          ) : (
            <span className="segmentation-chip" data-testid="segmentation-visual-identity-absent">
              Identity label NOT_AVAILABLE
            </span>
          )}
          <button
            type="button"
            className="text-button"
            data-testid="segmentation-accept"
            disabled={disabled}
            onClick={() => onReview({ action: "accept", instance_id: selected.instance_id })}
          >
            Accept
          </button>
          <button
            type="button"
            className="text-button"
            data-testid="segmentation-reject"
            disabled={disabled}
            onClick={() => onReview({ action: "reject", instance_id: selected.instance_id })}
          >
            Reject
          </button>
          <button
            type="button"
            className="text-button"
            data-testid="segmentation-remove"
            disabled={disabled || selected.review_state !== "DOCTOR_REJECTED"}
            onClick={() => onReview({ action: "remove", instance_id: selected.instance_id })}
          >
            Remove rejected
          </button>
          <button
            type="button"
            className="text-button"
            data-testid="segmentation-merge"
            disabled={disabled || !partner || selected.review_state === "DOCTOR_REJECTED"}
            onClick={() =>
              partner &&
              onReview({
                action: "merge",
                instance_id: selected.instance_id,
                other_instance_id: partner.instance_id,
              })
            }
          >
            Merge
          </button>
          <button
            type="button"
            className="text-button"
            data-testid="segmentation-isolate"
            disabled={disabled}
            onClick={() => onReview({ action: "isolate", instance_id: selected.instance_id })}
          >
            Isolate
          </button>
          <button
            type="button"
            className="text-button"
            data-testid="segmentation-focus"
            disabled={disabled}
            onClick={() => {
              onReview({ action: "focus", instance_id: selected.instance_id });
              onFocusSelection?.(selected.instance_id);
            }}
          >
            Focus
          </button>
          <button
            type="button"
            className="text-button"
            data-testid="segmentation-show-all"
            disabled={disabled}
            onClick={() => onReview({ action: "show_all" })}
          >
            Show all
          </button>
          <button
            type="button"
            className="text-button"
            data-testid="segmentation-show"
            disabled={disabled}
            onClick={() =>
              onReview({
                action: selected.visible === false ? "show" : "hide",
                instance_id: selected.instance_id,
              })
            }
          >
            {selected.visible === false ? "Show" : "Hide"}
          </button>
          <button
            type="button"
            className="text-button"
            data-testid="segmentation-mark-review"
            disabled={disabled}
            onClick={() => onReview({ action: "mark_review", instance_id: selected.instance_id })}
          >
            Requires review
          </button>
          <button
            type="button"
            className="text-button"
            data-testid="segmentation-declare-missing"
            disabled={disabled || selected.missing_explicit === true}
            onClick={() =>
              onReview({
                action: "declare_missing",
                instance_id: selected.instance_id,
                actor_role: "doctor",
              })
            }
          >
            Mark missing
          </button>
          <button
            type="button"
            className="text-button"
            data-testid="segmentation-clear-missing"
            disabled={disabled || selected.missing_explicit !== true}
            onClick={() =>
              onReview({
                action: "clear_missing",
                instance_id: selected.instance_id,
                actor_role: "doctor",
              })
            }
          >
            Clear missing
          </button>
          <button
            type="button"
            className="text-button"
            data-testid="segmentation-boundary-edit"
            disabled
            title={presentation.boundaryBlocker}
          >
            Boundary edit NOT_AVAILABLE
          </button>
          <label htmlFor="segmentation-doctor-identity">Doctor identity</label>
          <input
            id="segmentation-doctor-identity"
            data-testid="segmentation-doctor-identity"
            value={identityLabel}
            disabled={disabled}
            placeholder="Explicit label or FDI"
            onChange={(event) => setIdentityLabel(event.target.value)}
          />
          <button
            type="button"
            className="text-button"
            data-testid="segmentation-author-identity"
            disabled={disabled || identityLabel.trim().length === 0}
            onClick={() => {
              const trimmed = identityLabel.trim();
              const asFdi = Number(trimmed);
              const payload: SegmentationReviewRequest = {
                action: "author_identity",
                instance_id: selected.instance_id,
                actor_role: "doctor",
              };
              if (Number.isInteger(asFdi) && trimmed === String(asFdi)) {
                payload.fdi = asFdi;
                payload.label = trimmed;
              } else {
                payload.label = trimmed;
              }
              onReview(payload);
            }}
          >
            Record identity
          </button>
          <label htmlFor="segmentation-review-comment">Comment</label>
          <input
            id="segmentation-review-comment"
            data-testid="segmentation-review-comment"
            value={comment}
            disabled={disabled}
            onChange={(event) => setComment(event.target.value)}
          />
          <button
            type="button"
            className="text-button"
            data-testid="segmentation-comment"
            disabled={disabled || comment.trim().length === 0}
            onClick={() =>
              onReview({
                action: "comment",
                instance_id: selected.instance_id,
                comment: comment.trim(),
                actor_role: "doctor",
              })
            }
          >
            Add comment
          </button>
          <label className="segmentation-presentation-toggle">
            <input
              type="checkbox"
              data-testid="segmentation-presentation-gingiva"
              checked={presentationGingiva}
              onChange={(event) => onPresentationGingiva(event.target.checked)}
            />
            Gingiva
            <span className="segmentation-chip">PRESENTATION_ONLY</span>
          </label>
        </div>
      ) : (
        <p data-testid="segmentation-select-prompt">Select an instance.</p>
      )}
      {selected ? null : (
        <TechnicalDetails
          presentation={presentation}
          open={technicalOpen}
          onToggle={setTechnicalOpen}
          includeLayers
          segmentation={props.segmentation}
        />
      )}
    </div>
  );
}

export function SegmentationInstanceInspector(props: SegmentationReviewWorkspaceProps) {
  const presentation = usePresentation(props);
  const [open, setOpen] = useState(false);
  if (!presentation.selectedIdentity) return null;
  return (
    <section className="segmentation-instance-inspector" data-testid="segmentation-instance-inspector">
      <span className="eyebrow">Selected instance</span>
      <h2>{presentation.selectedIdentity}</h2>
      {presentation.selectedVisualLabel ? (
        <p data-testid="segmentation-inspector-visual-label">
          Doctor label {presentation.selectedVisualLabel} · DOCTOR_AUTHORED
        </p>
      ) : (
        <p data-testid="segmentation-inspector-visual-absent">No doctor-authored identity label.</p>
      )}
      {presentation.selectedVerification ? (
        <p data-testid="segmentation-inspector-verification">
          Verification {presentation.selectedVerification}
        </p>
      ) : null}
      {presentation.selectedNotFdi ? (
        <p data-testid="segmentation-identity-fdi-note">{presentation.selectedNotFdi}</p>
      ) : null}
      <TechnicalDetails
        presentation={presentation}
        open={open}
        onToggle={setOpen}
        includeLayers
        segmentation={props.segmentation}
      />
    </section>
  );
}

/** Compact composition used by component tests. The app mounts the pieces in separate columns. */
export function SegmentationReviewWorkspace(props: SegmentationReviewWorkspaceProps) {
  const presentation = usePresentation(props);
  return (
    <section className="segmentation-workspace" data-testid="segmentation-review-workspace" data-review-state={presentation.state}>
      <SegmentationReviewNav {...props} />
      <SegmentationReviewSummary presentation={presentation} />
      <SegmentationUnavailableState {...props} />
      <SegmentationReviewActions {...props} />
      <SegmentationInstanceInspector {...props} />
    </section>
  );
}

function ToothVerificationTable({
  presentation,
  onReview,
  onSelectInstance,
}: SegmentationReviewWorkspaceProps & { presentation: SegmentationReviewPresentation }) {
  return (
    <table className="segmentation-instance-table" data-testid="segmentation-verification-table">
      <thead>
        <tr>
          <th>Instance</th>
          <th>Arch class</th>
          <th>Review</th>
          <th>Verification</th>
          <th>Identity</th>
          <th>Geometry</th>
        </tr>
      </thead>
      <tbody>
        {presentation.rows.map((row) => (
          <tr
            key={row.id}
            data-testid={`segmentation-row-${row.id}`}
            data-selected={row.id === presentation.selectedId ? "true" : "false"}
            data-verification={row.verificationLabel}
            data-identity-truth={row.identityTruth}
            className={row.id === presentation.selectedId ? "is-selected" : undefined}
            onClick={() => {
              onSelectInstance(row.id);
              onReview({ action: "select", instance_id: row.id });
            }}
          >
            <td>
              {row.label}
              {row.visualLabel ? (
                <span className="segmentation-chip" data-testid={`segmentation-row-label-${row.id}`}>
                  {row.visualLabel}
                </span>
              ) : null}
            </td>
            <td>{row.modelClass}</td>
            <td>{row.reviewLabel}</td>
            <td>{row.verificationLabel}</td>
            <td>{row.identityLabel}</td>
            <td>{row.geometryLabel}</td>
          </tr>
        ))}
      </tbody>
    </table>
  );
}

function TechnicalDetails({
  presentation,
  open,
  onToggle,
  includeLayers,
  segmentation,
}: {
  presentation: SegmentationReviewPresentation;
  open: boolean;
  onToggle: (open: boolean) => void;
  includeLayers: boolean;
  segmentation?: SegmentationState | null;
}) {
  const layers = includeLayers ? reviewLayerModel(segmentation?.review?.instances ?? []) : null;
  const technical = presentation.technical;
  return (
    <details
      className="segmentation-technical-details"
      data-testid="segmentation-technical-details"
      open={open}
      onToggle={(event) => onToggle(event.currentTarget.open)}
    >
      <summary>Technical details</summary>
      <dl>
        {technical.blocker !== "not recorded" ? (
          <div>
            <dt>Blocker</dt>
            <dd data-testid="segmentation-blocker">{technical.blocker}</dd>
          </div>
        ) : null}
        <div>
          <dt>Run</dt>
          <dd>{technical.runId}</dd>
        </div>
        <div>
          <dt>Source SHA</dt>
          <dd>{technical.sourceSha}</dd>
        </div>
        <div>
          <dt>Prepared SHA</dt>
          <dd>{technical.preparedSha}</dd>
        </div>
        <div>
          <dt>Execution origin</dt>
          <dd>{technical.executionOrigin}</dd>
        </div>
        <div>
          <dt>Backend</dt>
          <dd>{technical.backend}</dd>
        </div>
        <div>
          <dt>Truth</dt>
          <dd>{technical.truth}</dd>
        </div>
        <div>
          <dt>Model snapshot hash</dt>
          <dd>{technical.snapshotHash}</dd>
        </div>
        <div>
          <dt>Surfaces</dt>
          <dd data-testid="segmentation-surface-status">{technical.surfaceStatus}</dd>
        </div>
        <div>
          <dt>Boundary correction</dt>
          <dd data-testid="segmentation-boundary-technical">{technical.boundaryStatus}</dd>
        </div>
        <div>
          <dt>Boundary blocker</dt>
          <dd data-testid="segmentation-boundary-blocker">{technical.boundaryBlocker}</dd>
        </div>
      </dl>
      <p data-testid="segmentation-validation-note">
        Deterministic geometry validation is separate from semantic identity and clinical accuracy.
        Doctor acceptance is not clinical verification.
      </p>
      {layers ? (
        <div className="segmentation-layers" data-testid="segmentation-layers">
          <span data-layer="source">Source scan · {layers.source.truthClass}</span>
          <span data-layer="model">Model prediction · {layers.modelPrediction.truthClass} · immutable</span>
          <span data-layer="doctor">Doctor-modified · {layers.doctorModified.truthClass}</span>
          <span data-layer="presentation">Presentation · {layers.presentation.truthClass}</span>
        </div>
      ) : null}
      {includeLayers ? (
        <>
          <p data-testid="segmentation-presentation-exclusion">
            Presentation only. Excluded from validation, setup, staging, manufacturing, and export.
          </p>
          <p data-testid="segmentation-split">
            Split is unavailable. Boundary correction is NOT_AVAILABLE without a prepared-mesh face map.
          </p>
          <p data-testid="segmentation-missing">
            Missing teeth are not in this source unless a doctor has explicitly recorded one.
          </p>
        </>
      ) : null}
    </details>
  );
}
