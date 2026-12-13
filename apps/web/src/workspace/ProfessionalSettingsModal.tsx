import { useEffect, useState } from "react";
import { CadDialog } from "../design-system/radix";
import type { ConventionConfig } from "../screen3/types";
import type { MutationOutcome } from "../screen3/planningStore";
import { useProfessionalSettingsStore } from "./professionalSettingsStore";

export interface TreatmentPlanSettings {
  convention: ConventionConfig;
  stageCount: number;
  timingMode: string;
  scheduledToothCount: number;
  canEdit: boolean;
  mutating: boolean;
  onSaveLimits: (limits: {
    translation_mm: number;
    rotation_deg: number;
    vertex_mm: number | null;
  }) => Promise<MutationOutcome>;
  onResetSchedule: () => Promise<MutationOutcome>;
  onOpenAdvancedStaging: () => void;
}

type SettingsTab = "viewer" | "treatment";

function mutationMessage(outcome: MutationOutcome): string | null {
  if (outcome.status === "rejected") return outcome.error.message;
  if (outcome.status === "refused") return outcome.reason;
  if (outcome.status === "conflict") {
    return "The plan changed elsewhere. Settings were refreshed; review and apply again.";
  }
  return null;
}

export function ProfessionalSettingsModal({
  open,
  onOpenChange,
  treatmentPlan,
}: {
  open: boolean;
  onOpenChange: (open: boolean) => void;
  treatmentPlan?: TreatmentPlanSettings;
}) {
  const settings = useProfessionalSettingsStore();
  const [tab, setTab] = useState<SettingsTab>("viewer");
  const [translation, setTranslation] = useState("");
  const [rotation, setRotation] = useState("");
  const [vertex, setVertex] = useState("");
  const [treatmentError, setTreatmentError] = useState<string | null>(null);

  const configuredTranslation = treatmentPlan?.convention.stage_limit_translation_mm;
  const configuredRotation = treatmentPlan?.convention.stage_limit_rotation_deg;
  const configuredVertex = treatmentPlan?.convention.stage_limit_vertex_mm;

  useEffect(() => {
    if (configuredTranslation === undefined || configuredRotation === undefined) return;
    setTranslation(String(configuredTranslation));
    setRotation(String(configuredRotation));
    setVertex(
      configuredVertex === null || configuredVertex === undefined ? "" : String(configuredVertex),
    );
    setTreatmentError(null);
  }, [configuredRotation, configuredTranslation, configuredVertex, open]);

  const toggle = (checked: boolean, setter: (value: boolean) => void) => setter(checked);

  async function applyTreatmentLimits() {
    if (!treatmentPlan) return;
    const translationMm = Number(translation);
    const rotationDeg = Number(rotation);
    const vertexMm = vertex.trim() === "" ? null : Number(vertex);
    if (
      !Number.isFinite(translationMm) ||
      translationMm <= 0 ||
      !Number.isFinite(rotationDeg) ||
      rotationDeg <= 0 ||
      (vertexMm !== null && (!Number.isFinite(vertexMm) || vertexMm <= 0))
    ) {
      setTreatmentError("Enter positive finite values for each enabled staging limit.");
      return;
    }

    const outcome = await treatmentPlan.onSaveLimits({
      translation_mm: translationMm,
      rotation_deg: rotationDeg,
      vertex_mm: vertexMm,
    });
    setTreatmentError(mutationMessage(outcome));
  }

  async function resetSchedule() {
    if (!treatmentPlan) return;
    const outcome = await treatmentPlan.onResetSchedule();
    setTreatmentError(mutationMessage(outcome));
  }

  const treatmentActive = tab === "treatment";
  const parsedTranslation = Number(translation);
  const parsedRotation = Number(rotation);
  const parsedVertex = vertex.trim() === "" ? null : Number(vertex);
  const limitsChanged =
    treatmentPlan !== undefined &&
    (parsedTranslation !== treatmentPlan.convention.stage_limit_translation_mm ||
      parsedRotation !== treatmentPlan.convention.stage_limit_rotation_deg ||
      parsedVertex !== treatmentPlan.convention.stage_limit_vertex_mm);

  return (
    <CadDialog.Root open={open} onOpenChange={onOpenChange}>
      <CadDialog.Portal>
        <CadDialog.Overlay className="cad-settings-overlay" />
        <CadDialog.Content
          className="cad-settings-modal"
          aria-describedby="cad-settings-description"
        >
          <header className="cad-settings-head">
            <div>
              <CadDialog.Title>
                {treatmentActive ? "Treatment Plan settings" : "Viewer settings"}
              </CadDialog.Title>
              <CadDialog.Description id="cad-settings-description">
                {treatmentActive
                  ? "Revision-bound staging controls for this treatment plan."
                  : "Presentation and navigation preferences for every workspace."}
              </CadDialog.Description>
            </div>
            <CadDialog.Close className="cad-settings-close" aria-label="Close settings">
              ×
            </CadDialog.Close>
          </header>

          <div className="cad-settings-tabs" role="tablist" aria-label="Settings categories">
            <button
              type="button"
              role="tab"
              id="viewer-settings-tab"
              aria-selected={!treatmentActive}
              aria-controls="viewer-settings-panel"
              className={!treatmentActive ? "is-active" : ""}
              onClick={() => setTab("viewer")}
            >
              Viewer Settings
            </button>
            <button
              type="button"
              role="tab"
              id="treatment-settings-tab"
              aria-selected={treatmentActive}
              aria-controls="treatment-settings-panel"
              className={treatmentActive ? "is-active" : ""}
              onClick={() => setTab("treatment")}
            >
              Treatment Plan
            </button>
          </div>

          <div
            className="cad-settings-body"
            role="tabpanel"
            id="viewer-settings-panel"
            aria-labelledby="viewer-settings-tab"
            hidden={treatmentActive}
          >
            <section className="cad-settings-section">
              <h3>Appearance</h3>
              <label className="cad-settings-row">
                <span>
                  <strong>Viewport background</strong>
                  <small>Canvas color</small>
                </span>
                <select
                  aria-label="Viewport background"
                  value={settings.background}
                  onChange={(event) =>
                    settings.setBackground(event.target.value as typeof settings.background)
                  }
                >
                  <option value="navy">Midnight navy</option>
                  <option value="charcoal">Studio charcoal</option>
                  <option value="slate">Soft slate</option>
                  <option value="light">Light studio</option>
                </select>
              </label>
              <label className="cad-settings-row">
                <span>
                  <strong>Tooth labels</strong>
                  <small>FDI and presentation labels</small>
                </span>
                <select
                  aria-label="Tooth labels"
                  value={settings.labels}
                  onChange={(event) =>
                    settings.setLabels(event.target.value as typeof settings.labels)
                  }
                >
                  <option value="off">Off</option>
                  <option value="selected">Selected tooth</option>
                  <option value="all">All teeth</option>
                </select>
              </label>
              <label className="cad-settings-row">
                <span>
                  <strong>View grid</strong>
                  <small>Viewport reference grid</small>
                </span>
                <input
                  aria-label="View grid"
                  type="checkbox"
                  checked={settings.showGrid}
                  onChange={(event) => toggle(event.target.checked, settings.setShowGrid)}
                />
              </label>
              <label className="cad-settings-row">
                <span>
                  <strong>Axis indicator</strong>
                  <small>Show model orientation axes</small>
                </span>
                <input
                  aria-label="Axis indicator"
                  type="checkbox"
                  checked={settings.showAxes}
                  onChange={(event) => toggle(event.target.checked, settings.setShowAxes)}
                />
              </label>
              <label className="cad-settings-row">
                <span>
                  <strong>View cube</strong>
                  <small>Quick orthogonal camera views</small>
                </span>
                <input
                  aria-label="View cube"
                  type="checkbox"
                  checked={settings.showViewCube}
                  onChange={(event) => toggle(event.target.checked, settings.setShowViewCube)}
                />
              </label>
              <label className="cad-settings-row">
                <span>
                  <strong>Wireframe</strong>
                  <small>Show mesh edges and topology</small>
                </span>
                <input
                  aria-label="Wireframe"
                  type="checkbox"
                  checked={settings.wireframe}
                  onChange={(event) => toggle(event.target.checked, settings.setWireframe)}
                />
              </label>
            </section>

            <section className="cad-settings-section">
              <h3>Interaction</h3>
              <label className="cad-settings-row">
                <span>
                  <strong>Fit content automatically</strong>
                  <small>Refit when the scan source changes</small>
                </span>
                <input
                  aria-label="Fit content automatically"
                  type="checkbox"
                  checked={settings.autoFit}
                  onChange={(event) => toggle(event.target.checked, settings.setAutoFit)}
                />
              </label>
              <label className="cad-settings-row">
                <span>
                  <strong>Selection highlight</strong>
                  <small>Highlight selected teeth in the model</small>
                </span>
                <input
                  aria-label="Selection highlight"
                  type="checkbox"
                  checked={settings.selectionOutline}
                  onChange={(event) => toggle(event.target.checked, settings.setSelectionOutline)}
                />
              </label>
              <label className="cad-settings-row">
                <span>
                  <strong>Orbit sensitivity</strong>
                  <small>Mouse and trackpad navigation speed</small>
                </span>
                <select
                  aria-label="Orbit sensitivity"
                  value={settings.orbitSensitivity}
                  onChange={(event) =>
                    settings.setOrbitSensitivity(
                      event.target.value as typeof settings.orbitSensitivity,
                    )
                  }
                >
                  <option value="slow">Precise</option>
                  <option value="standard">Standard</option>
                  <option value="fast">Fast</option>
                </select>
              </label>
              <label className="cad-settings-row">
                <span>
                  <strong>Render quality</strong>
                  <small>Balance detail and viewport smoothness</small>
                </span>
                <select
                  aria-label="Render quality"
                  value={settings.renderQuality}
                  onChange={(event) =>
                    settings.setRenderQuality(event.target.value as typeof settings.renderQuality)
                  }
                >
                  <option value="balanced">Balanced</option>
                  <option value="high">High detail</option>
                  <option value="performance">Performance</option>
                </select>
              </label>
            </section>
          </div>

          <div
            className="cad-settings-treatment"
            role="tabpanel"
            id="treatment-settings-panel"
            aria-labelledby="treatment-settings-tab"
            hidden={!treatmentActive}
          >
            {treatmentPlan ? (
              <>
                <section className="cad-settings-section">
                  <h3>Stage limits · engineering only</h3>
                  <p className="cad-settings-note">
                    These configurable engineering limits determine required stage counts. They are
                    not clinical movement limits or treatment recommendations.
                  </p>
                  <label className="cad-settings-row">
                    <span>
                      <strong>Translation per stage</strong>
                      <small>Millimeters · positive finite value</small>
                    </span>
                    <input
                      aria-label="Translation per stage"
                      type="number"
                      step="any"
                      value={translation}
                      onChange={(event) => setTranslation(event.target.value)}
                    />
                  </label>
                  <label className="cad-settings-row">
                    <span>
                      <strong>Rotation per stage</strong>
                      <small>Degrees · positive finite value</small>
                    </span>
                    <input
                      aria-label="Rotation per stage"
                      type="number"
                      step="any"
                      value={rotation}
                      onChange={(event) => setRotation(event.target.value)}
                    />
                  </label>
                  <label className="cad-settings-row">
                    <span>
                      <strong>Vertex displacement per stage</strong>
                      <small>Millimeters · leave blank to disable</small>
                    </span>
                    <input
                      aria-label="Vertex displacement per stage"
                      type="number"
                      step="any"
                      value={vertex}
                      onChange={(event) => setVertex(event.target.value)}
                    />
                  </label>
                  <div className="cad-settings-row">
                    <span>
                      <strong>Current plan length</strong>
                      <small>Derived from the plan and active staging limits</small>
                    </span>
                    <output aria-label="Current plan stages">
                      {treatmentPlan.stageCount} stages
                    </output>
                  </div>
                  <button
                    type="button"
                    className="cad-settings-action"
                    disabled={!treatmentPlan.canEdit || treatmentPlan.mutating || !limitsChanged}
                    onClick={() => void applyTreatmentLimits()}
                  >
                    {treatmentPlan.mutating ? "Updating plan…" : "Apply limits and restage"}
                  </button>
                </section>

                <section className="cad-settings-section">
                  <h3>Stage schedule</h3>
                  <div className="cad-settings-row">
                    <span>
                      <strong>Schedule mode</strong>
                      <small>Per-tooth timing windows are doctor-authored</small>
                    </span>
                    <output>
                      {treatmentPlan.timingMode === "PER_TOOTH_WINDOWS"
                        ? "Per-tooth"
                        : "Synchronized"}
                    </output>
                  </div>
                  <div className="cad-settings-row">
                    <span>
                      <strong>Custom tooth schedules</strong>
                      <small>{treatmentPlan.scheduledToothCount} teeth with timing windows</small>
                    </span>
                    <button
                      type="button"
                      className="cad-settings-inline"
                      onClick={treatmentPlan.onOpenAdvancedStaging}
                    >
                      Edit in Advanced Staging
                    </button>
                  </div>
                  {treatmentPlan.scheduledToothCount > 0 ? (
                    <button
                      type="button"
                      className="cad-settings-action secondary"
                      disabled={!treatmentPlan.canEdit || treatmentPlan.mutating}
                      onClick={() => void resetSchedule()}
                    >
                      Reset schedule to synchronized
                    </button>
                  ) : null}
                </section>
                {treatmentError ? (
                  <p className="cad-settings-error" role="alert">
                    {treatmentError}
                  </p>
                ) : null}
                {!treatmentPlan.canEdit ? (
                  <p className="cad-settings-note" role="status">
                    This plan is read-only until its accepted source and current revision are
                    available.
                  </p>
                ) : null}
              </>
            ) : (
              <section className="cad-settings-section">
                <h3>Treatment plan controls</h3>
                <p className="cad-settings-note">
                  Open a Screen 3 treatment plan to edit its revision-bound staging limits and
                  schedule.
                </p>
              </section>
            )}
          </div>

          <footer className="cad-settings-footer">
            <button type="button" className="cad-settings-reset" onClick={settings.reset}>
              Reset viewer defaults
            </button>
            <CadDialog.Close className="cad-settings-done">Done</CadDialog.Close>
          </footer>
        </CadDialog.Content>
      </CadDialog.Portal>
    </CadDialog.Root>
  );
}
