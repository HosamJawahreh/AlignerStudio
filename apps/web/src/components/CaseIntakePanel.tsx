import type { ReactNode } from "react";
import type { IntakeArtifact, PreparationJob, SegmentationJob, SegmentationState } from "@alignerstudio/contracts";
import type { ProcessingStatus } from "../api/client";
import {
  buildArchStatuses,
  buildCaseIntakeReadiness,
  formatCaseStatus,
  formatCompactCaseId,
  formatIntakeProcessingState,
  formatIntakeScanCompactStatus,
  formatIntakeScanPresence,
  type IntakeUploadState,
} from "../caseIntake";
import {
  ScanPreparationForm,
  type PreparationPreview,
  type PreparationRequest,
} from "./ScanPreparationForm";
import { ScanSourceSummary } from "./ScanSourceSummary";
import {
  SegmentationReviewForm,
  type SegmentationReviewRequest,
} from "./SegmentationReviewForm";

interface ArchUploadView {
  filename: string;
  size: number;
  state: IntakeUploadState;
  validation?: { triangle_count: number; is_watertight: boolean; errors: string[] } | null;
  intake?: IntakeArtifact | null;
}

interface CaseIntakePanelProps {
  patientReference: string;
  onPatientReferenceChange: (value: string) => void;
  caseId: string | null;
  caseStatus: string | null;
  archUploads: { upper: ArchUploadView; lower: ArchUploadView };
  fileInputKeys: { upper: number; lower: number };
  scanImportDisabled: boolean;
  isBusy: boolean;
  bothArchesValid: boolean;
  backendTreatment: boolean;
  processingStatus: ProcessingStatus | null;
  onCreateCase: () => void;
  onUpload: (arch: "upper" | "lower", file: File) => void;
  onRemoveMesh: (arch: "upper" | "lower") => void;
  onAnalyzeCase: () => void;
  onReviewTreatmentProposal: () => void;
  /** Open a stored plan. Does not start processing. */
  onOpenTreatmentPlan?: () => void;
  /** Open frozen V1-X doctor-demo case + TreatmentSession via API registry. */
  onOpenV1xDoctorDemo?: () => void;
  onRequestNewCase?: () => void;
  /** When tooth instances already exist, the plan action becomes the primary next step. */
  segmentationReviewed?: boolean;
  /** Wave 5 resolver id. When set, only that action uses the primary button. */
  primaryActionId?: string | null;
  /** Doctor-facing label shared with the header. Defaults to Analyze case. */
  workflowLabel?: string;
  workflowEnabled?: boolean;
  /** False when segmentation evidence is not available for Treatment Setup. */
  treatmentSetupAllowed?: boolean;
  /** Browser-local scan ArrayBuffers currently available for viewing. */
  scanBytesAvailable?: { upper: boolean; lower: boolean };
  preparationPreview?: { arch: "upper" | "lower"; body: PreparationPreview } | null;
  preparationJob?: { arch: "upper" | "lower"; job: PreparationJob } | null;
  onPrepare?: (arch: "upper" | "lower", request: PreparationRequest) => void;
  onDismissPreview?: () => void;
  onCancelPreparationJob?: () => void;
  segmentationJob?: { arch: "upper" | "lower"; job: SegmentationJob } | null;
  onStartSegmentation?: (arch: "upper" | "lower") => void;
  onReviewSegmentation?: (arch: "upper" | "lower", request: SegmentationReviewRequest) => void;
  /** Collapsed secondary: doctor foundation / presentation controls. */
  doctorInputs?: ReactNode;
}

/**
 * Case Intake left rail — active-case scan continuation only.
 * SCREEN 1 Create Case lives in `CreateCaseScreen` (distinct product surface).
 * PRIMARY (active): case · scans · readiness · analyze
 * SECONDARY/TECHNICAL: collapsed disclosures (functionality preserved).
 */
export function CaseIntakePanel({
  patientReference,
  onPatientReferenceChange,
  caseId,
  caseStatus,
  archUploads,
  fileInputKeys,
  scanImportDisabled,
  isBusy,
  bothArchesValid,
  backendTreatment,
  onCreateCase,
  onUpload,
  onRemoveMesh,
  onAnalyzeCase,
  onReviewTreatmentProposal,
  onOpenTreatmentPlan,
  onOpenV1xDoctorDemo,
  onRequestNewCase,
  segmentationReviewed = false,
  primaryActionId = null,
  workflowLabel = "Segment Teeth",
  workflowEnabled = true,
  treatmentSetupAllowed = true,
  scanBytesAvailable = { upper: false, lower: false },
  preparationPreview = null,
  preparationJob = null,
  onPrepare,
  onDismissPreview,
  onCancelPreparationJob,
  segmentationJob = null,
  onStartSegmentation,
  onReviewSegmentation,
  doctorInputs = null,
}: CaseIntakePanelProps): JSX.Element {
  const arches = buildArchStatuses(archUploads);
  const hasCase = caseId !== null;
  const readiness = buildCaseIntakeReadiness({
    hasCase,
    upperState: archUploads.upper.state,
    lowerState: archUploads.lower.state,
  });
  const compactId = formatCompactCaseId(caseId);
  const analyzeDominant =
    !primaryActionId ||
    primaryActionId === "review-segmentation" ||
    primaryActionId === "retry-segmentation";
  const missingPrerequisite = !bothArchesValid
    ? readiness.missing.filter((item) => item !== "Case Information").join(" and ") ||
      readiness.completenessLabel
    : null;

  return (
    <div
      className={`case-intake-panel case-intake-rail case-form ${hasCase ? "is-active-case" : "is-new-case"}`}
      data-testid="case-intake-panel"
      data-case-state={hasCase ? "active" : "create"}
    >
      <div className="case-intake-rail-primary">
        {!hasCase ? (
          <section className="case-intake-block" aria-labelledby="case-intake-create" data-testid="case-intake-case">
            <h3 id="case-intake-create" className="eyebrow">
              Case
            </h3>
            <p className="cad-review-note">Create a case, then import the scans.</p>
            <label htmlFor="patient-reference">Patient reference</label>
            <input
              id="patient-reference"
              value={patientReference}
              onChange={(event) => onPatientReferenceChange(event.target.value)}
              placeholder="P-0001"
            />
            <button
              className="primary-button"
              onClick={onCreateCase}
              disabled={isBusy}
              aria-label="Create case"
              data-testid="create-case-primary"
            >
              Create Case
            </button>
            {onOpenV1xDoctorDemo ? (
              <button
                type="button"
                className="secondary-button"
                onClick={onOpenV1xDoctorDemo}
                disabled={isBusy}
                aria-label="Open V1-X doctor demo"
                data-testid="open-v1x-doctor-demo"
              >
                Open V1-X doctor demo
              </button>
            ) : null}
          </section>
        ) : (
          <section className="case-intake-block" aria-labelledby="case-intake-case" data-testid="case-intake-case">
            <h3 id="case-intake-case" className="eyebrow">
              Case
            </h3>
            <strong className="case-intake-patient" data-testid="case-intake-patient">
              {patientReference.trim() || (compactId ? `Case ${compactId}` : "Case")}
            </strong>
            {compactId ? (
              <span className="case-intake-id" data-testid="active-case-id" title={caseId ?? undefined}>
                {compactId}
              </span>
            ) : null}
            {onRequestNewCase ? (
              <button
                type="button"
                className="text-button case-intake-new-case"
                onClick={onRequestNewCase}
                disabled={isBusy}
                data-testid="secondary-new-case"
              >
                Start another case…
              </button>
            ) : null}
            {onOpenV1xDoctorDemo ? (
              <button
                type="button"
                className="secondary-button"
                onClick={onOpenV1xDoctorDemo}
                disabled={isBusy}
                aria-label="Open V1-X doctor demo"
                data-testid="open-v1x-doctor-demo"
              >
                Open V1-X doctor demo
              </button>
            ) : null}
          </section>
        )}

        <section className="case-intake-block" aria-labelledby="case-intake-scans" data-testid="case-intake-scans">
          <h3 id="case-intake-scans" className="eyebrow">
            Scans
          </h3>
          {arches.map((arch) => {
            const upload = archUploads[arch.arch];
            const bytesAvailable = scanBytesAvailable[arch.arch];
            const hasSource = Boolean(upload.intake || upload.filename);
            const status = formatIntakeScanCompactStatus({
              state: upload.state,
              bytesAvailable,
              hasSourceRecord: hasSource,
            });
            const statusClass = status.toLowerCase();
            return (
              <div
                className={`scan-rail-card is-${statusClass}`}
                key={arch.arch}
                data-testid={`${arch.arch}-scan-card`}
              >
                <div className="scan-rail-card-head">
                  <strong>{arch.arch === "upper" ? "Upper" : "Lower"}</strong>
                  <span
                    className={`scan-rail-status is-${statusClass}`}
                    data-testid={`${arch.arch}-scan-status`}
                  >
                    {status === "Ready" ? "✓ Ready" : status}
                  </span>
                </div>
                <span
                  className="scan-rail-file"
                  data-testid={`${arch.arch}-scan-presence`}
                  data-bytes-available={bytesAvailable ? "true" : "false"}
                >
                  {upload.state === "empty"
                    ? "No scan imported"
                    : upload.filename || "Recorded source"}
                </span>
                <label className="scan-rail-import" htmlFor={`${arch.arch}-stl`}>
                  <span>{upload.state === "empty" ? "Import" : "Replace"}</span>
                  <input
                    id={`${arch.arch}-stl`}
                    key={fileInputKeys[arch.arch]}
                    type="file"
                    accept=".stl,.ply,.obj"
                    disabled={scanImportDisabled}
                    aria-label={`${arch.label} scan`}
                    onChange={(event) => {
                      const file = event.target.files?.[0];
                      if (file) onUpload(arch.arch, file);
                    }}
                  />
                </label>
              </div>
            );
          })}
          <p className="case-intake-readiness" data-testid="scan-readiness">
            {readiness.completenessLabel}
          </p>
        </section>
      </div>

      {hasCase ? (
        <section
          className="case-intake-block case-intake-next"
          aria-labelledby="case-intake-next-actions"
          data-testid="case-intake-next"
        >
          <h3 id="case-intake-next-actions" className="eyebrow">
            Next
          </h3>
          {workflowEnabled ? (
            <button
              aria-label={workflowLabel}
              className={analyzeDominant ? "primary-button" : "secondary-button"}
              onClick={onAnalyzeCase}
              disabled={!bothArchesValid}
              data-testid={analyzeDominant ? "primary-next-action" : "case-intake-analyze"}
              title="Run segmentation review for the imported scans. This does not assign clinical FDI."
            >
              {workflowLabel}
            </button>
          ) : (
            <p className="cad-review-note" data-testid="scan-workflow-state-panel">
              {workflowLabel}
            </p>
          )}
          {!bothArchesValid ? (
            <p className="case-intake-prereq" data-testid="analyze-prerequisite">
              {missingPrerequisite
                ? `Import ${missingPrerequisite} before Analyze.`
                : "Import both arches before Analyze."}
            </p>
          ) : null}
          {treatmentSetupAllowed || backendTreatment ? (
            <button
              aria-label={backendTreatment ? "Open Treatment Plan" : "Generate Treatment Setup"}
              className={
                primaryActionId &&
                (backendTreatment
                  ? primaryActionId === "open-treatment-plan"
                  : primaryActionId === "create-treatment-plan")
                  ? "primary-button"
                  : "secondary-button"
              }
              onClick={backendTreatment ? onOpenTreatmentPlan : onReviewTreatmentProposal}
              disabled={
                !bothArchesValid ||
                isBusy ||
                !treatmentSetupAllowed ||
                (backendTreatment && !onOpenTreatmentPlan)
              }
              data-testid={
                primaryActionId &&
                (backendTreatment
                  ? primaryActionId === "open-treatment-plan"
                  : primaryActionId === "create-treatment-plan")
                  ? "primary-next-action"
                  : "create-treatment-plan"
              }
              title={
                backendTreatment
                  ? "Opens the stored treatment plan. This does not rebuild it."
                  : "Creates a treatment plan. This does not run by itself when you open treatment setup."
              }
            >
              {backendTreatment ? "Open Treatment Plan" : "Create Treatment Plan"}
            </button>
          ) : (
            <p className="case-intake-prereq" data-testid="treatment-setup-blocked">
              Treatment Setup needs segmentation.
            </p>
          )}
        </section>
      ) : null}

      {hasCase ? (
        <div className="case-intake-disclosures" data-testid="case-intake-disclosures">
          <details className="case-intake-disclosure" data-testid="case-intake-details">
            <summary>Details</summary>
            <p className="cad-review-note" data-testid="crown-stl-limitation">
              STL, PLY, or OBJ. These files do not establish bite, occlusion, roots, or FDI.
            </p>
            {caseStatus ? (
              <div className="cad-stat-row">
                <span>Lifecycle</span>
                <strong>{formatCaseStatus(caseStatus)}</strong>
              </div>
            ) : null}
            {arches.map((arch) => {
              const upload = archUploads[arch.arch];
              if (upload.state === "empty") return null;
              return (
                <div className="case-intake-detail-arch" key={`detail-${arch.arch}`}>
                  <span>{arch.label}</span>
                  <button
                    type="button"
                    className="text-button"
                    onClick={() => onRemoveMesh(arch.arch)}
                    disabled={isBusy || backendTreatment}
                  >
                    Remove {arch.arch}
                  </button>
                </div>
              );
            })}
          </details>

          {doctorInputs ? (
            <details className="case-intake-disclosure" data-testid="case-intake-doctor-inputs">
              <summary>Doctor inputs</summary>
              {doctorInputs}
            </details>
          ) : null}

          <details className="case-intake-disclosure" data-testid="case-intake-review">
            <summary>Review</summary>
            <p className="cad-review-note" data-testid="analyze-consequence">
              Analyze runs segmentation on the imported scans. It does not assign FDI, occlusion, or a
              treatment plan.
            </p>
            {segmentationReviewed ? (
              <p className="cad-review-note">Segmentation review data is already stored for this case.</p>
            ) : null}
            {!treatmentSetupAllowed && !backendTreatment ? (
              <p className="cad-review-note">
                Treatment Setup stays unavailable until segmentation evidence is stored.
              </p>
            ) : null}
          </details>

          <details className="case-intake-disclosure" data-testid="case-intake-technical">
            <summary>Technical details</summary>
            {arches.map((arch) => {
              const upload = archUploads[arch.arch];
              const validation = upload.validation;
              const bytesAvailable = scanBytesAvailable[arch.arch];
              const presence = formatIntakeScanPresence({
                state: upload.state,
                size: upload.size,
                bytesAvailable,
                hasSourceRecord: Boolean(upload.intake || upload.filename),
              });
              if (upload.state === "empty") return null;
              return (
                <div className="case-intake-technical-arch" key={`tech-${arch.arch}`}>
                  <strong>{arch.label}</strong>
                  <small>
                    {presence.detail ? `${presence.detail} · ${presence.label}` : presence.label}
                  </small>
                  {upload.intake ? <ScanSourceSummary arch={arch.arch} intake={upload.intake} /> : null}
                  <small data-testid={`${arch.arch}-intake-quality`}>
                    {upload.intake
                      ? `${upload.intake.format ?? "mesh"} · ${upload.intake.vertex_count ?? "?"} vertices · ${upload.intake.face_count ?? "?"} faces · ${upload.intake.readiness ?? "unmeasured"}`
                      : validation
                        ? `${validation.triangle_count} triangles · ${validation.is_watertight ? "closed mesh" : "not watertight"}`
                        : "Mesh quality is not available yet."}
                    {upload.intake?.arch?.truth ? ` · arch ${upload.intake.arch.truth}` : ""} Source and
                    prepared hashes are shown above.
                  </small>
                  {upload.intake?.warnings?.length ? (
                    <small>{upload.intake.warnings.join(", ")}</small>
                  ) : null}
                  {upload.intake ? <small>Occlusion is not inferred. FDI is not assigned.</small> : null}
                  {upload.intake && onPrepare && onDismissPreview ? (
                    <ScanPreparationForm
                      arch={arch.arch}
                      preparation={upload.intake.preparation}
                      sourceVertexCount={upload.intake.vertex_count}
                      sourceFaceCount={upload.intake.face_count}
                      preview={
                        preparationPreview?.arch === arch.arch ? preparationPreview.body : null
                      }
                      activeJob={preparationJob?.arch === arch.arch ? preparationJob.job : null}
                      disabled={isBusy}
                      onPrepare={onPrepare}
                      onDismissPreview={onDismissPreview}
                      onCancelJob={onCancelPreparationJob}
                    />
                  ) : null}
                  {upload.intake?.preparation && onStartSegmentation && onReviewSegmentation ? (
                    <SegmentationReviewForm
                      arch={arch.arch}
                      readiness={upload.intake.preparation.readiness}
                      segmentation={upload.intake.segmentation as SegmentationState | null | undefined}
                      job={segmentationJob?.arch === arch.arch ? segmentationJob.job : null}
                      disabled={isBusy}
                      onStart={() => onStartSegmentation(arch.arch)}
                      onReview={(request) => onReviewSegmentation(arch.arch, request)}
                    />
                  ) : null}
                  {validation?.errors.length ? <small>{validation.errors.join(" ")}</small> : null}
                </div>
              );
            })}
          </details>
        </div>
      ) : null}
    </div>
  );
}

interface CaseIntakeInspectorProps {
  caseId: string | null;
  patientReference: string;
  caseStatus: string | null;
  archUploads: { upper: ArchUploadView; lower: ArchUploadView };
  processingStatus: ProcessingStatus | null;
  scanBytesAvailable?: { upper: boolean; lower: boolean };
}

/** Case Intake right inspector — compact mirror of rail state. */
export function CaseIntakeInspector({
  caseId,
  patientReference,
  caseStatus,
  archUploads,
  processingStatus,
  scanBytesAvailable = { upper: false, lower: false },
}: CaseIntakeInspectorProps): JSX.Element {
  const readiness = buildCaseIntakeReadiness({
    hasCase: caseId !== null,
    upperState: archUploads.upper.state,
    lowerState: archUploads.lower.state,
  });
  const processing = formatIntakeProcessingState(processingStatus);
  const upperStatus = formatIntakeScanCompactStatus({
    state: archUploads.upper.state,
    bytesAvailable: scanBytesAvailable.upper,
    hasSourceRecord: Boolean(archUploads.upper.intake || archUploads.upper.filename),
  });
  const lowerStatus = formatIntakeScanCompactStatus({
    state: archUploads.lower.state,
    bytesAvailable: scanBytesAvailable.lower,
    hasSourceRecord: Boolean(archUploads.lower.intake || archUploads.lower.filename),
  });
  const compactId = formatCompactCaseId(caseId);

  return (
    <div className="cad-inspector-section" data-testid="case-intake-inspector">
      <span className="eyebrow">Case</span>
      <h2>{caseId ? patientReference || "Active case" : "Create a case"}</h2>
      {compactId ? (
        <div className="cad-stat-row">
          <span>ID</span>
          <strong title={caseId ?? undefined}>{compactId}</strong>
        </div>
      ) : (
        <div className="cad-stat-row">
          <span>Case</span>
          <strong>Not created</strong>
        </div>
      )}
      <div className="cad-stat-row">
        <span>Upper</span>
        <strong data-testid="inspector-upper-scan-presence">{upperStatus}</strong>
      </div>
      <div className="cad-stat-row">
        <span>Lower</span>
        <strong data-testid="inspector-lower-scan-presence">{lowerStatus}</strong>
      </div>
      <div className="cad-stat-row" data-readiness-surface="primary" data-testid="case-readiness-home">
        <span>Readiness</span>
        <strong>{readiness.completenessLabel}</strong>
      </div>
      <div className="cad-stat-row">
        <span>Lifecycle</span>
        <strong>{formatCaseStatus(caseStatus)}</strong>
      </div>
      {processing.detail && processing.label !== "Idle" ? (
        <small className="cad-review-note">Processing is reported in the status line.</small>
      ) : null}
    </div>
  );
}
