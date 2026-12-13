/**
 * SCREEN 1 — Create Case
 * Distinct product surface: patient info + Upper + Lower + Submit.
 * No CAD tools, Orient/Trim, readiness walls, maps, or Technical Mode.
 */

import { useId, useRef, useState, type DragEvent, type FormEvent, type RefObject } from "react";
import {
  hasAcceptedExtension,
  validateCreateCaseForm,
  type CreateCaseFormInput,
} from "./createCaseSubmission";
import { ProcessModeSwitch } from "./ProcessModeSwitch";

export interface CreateCaseScreenProps {
  isBusy?: boolean;
  errorMessage?: string | null;
  onSubmit: (input: CreateCaseFormInput) => void | Promise<void>;
  onOpenExistingCase?: (caseId: string) => void | Promise<void>;
}

type CreateCaseFieldErrors = {
  patientReference?: string;
  upperFile?: string;
  lowerFile?: string;
};

type ScanArch = "upper" | "lower";

function formatFileSize(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(bytes < 10 * 1024 ? 1 : 0)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
}

export function CreateCaseScreen({
  isBusy = false,
  errorMessage = null,
  onSubmit,
  onOpenExistingCase,
}: CreateCaseScreenProps): JSX.Element {
  const formId = useId();
  const upperInputRef = useRef<HTMLInputElement>(null);
  const lowerInputRef = useRef<HTMLInputElement>(null);
  const [patientReference, setPatientReference] = useState("");
  const [upperFile, setUpperFile] = useState<File | null>(null);
  const [lowerFile, setLowerFile] = useState<File | null>(null);
  const [localErrors, setLocalErrors] = useState<CreateCaseFieldErrors>({});
  const [dragArch, setDragArch] = useState<ScanArch | null>(null);
  const [existingCaseId, setExistingCaseId] = useState("");
  const [openCaseError, setOpenCaseError] = useState<string | null>(null);

  function selectArchFile(arch: ScanArch, file: File | null): void {
    if (file && !hasAcceptedExtension(file.name)) {
      setLocalErrors((current) => ({
        ...current,
        [arch === "upper" ? "upperFile" : "lowerFile"]:
          `${arch === "upper" ? "Upper" : "Lower"} scan must be an STL, PLY, or OBJ file.`,
      }));
      return;
    }
    if (arch === "upper") {
      setUpperFile(file);
      setLocalErrors((current) => ({ ...current, upperFile: undefined }));
    } else {
      setLowerFile(file);
      setLocalErrors((current) => ({ ...current, lowerFile: undefined }));
    }
  }

  function handleDrop(arch: ScanArch, event: DragEvent<HTMLElement>): void {
    event.preventDefault();
    setDragArch(null);
    if (isBusy) return;
    const file = event.dataTransfer.files?.[0] ?? null;
    if (file) selectArchFile(arch, file);
  }

  async function handleSubmit(event: FormEvent<HTMLFormElement>): Promise<void> {
    event.preventDefault();
    const input: CreateCaseFormInput = { patientReference, upperFile, lowerFile };
    const validation = validateCreateCaseForm(input);
    setLocalErrors(validation.errors);
    if (!validation.ok) return;
    await onSubmit(input);
  }

  async function handleOpenExistingCase(event: FormEvent<HTMLFormElement>): Promise<void> {
    event.preventDefault();
    const caseId = existingCaseId.trim();
    if (!caseId) {
      setOpenCaseError("Enter the saved case ID.");
      return;
    }
    if (!onOpenExistingCase) return;
    setOpenCaseError(null);
    try {
      await onOpenExistingCase(caseId);
    } catch (error) {
      setOpenCaseError((error as Error).message || "The saved case could not be opened.");
    }
  }

  const canSubmit = !isBusy;

  return (
    <div className="create-case-screen" data-testid="create-case-screen" data-screen="create-case">
      <div className="create-case-stage">
        <aside className="create-case-intro" aria-hidden="false">
          <img src="/assets/AS-logo-wordmark.png" alt="Aligner Studio" />
          <div className="create-case-intro-copy">
            <p className="create-case-kicker">New case</p>
            <p>A name, an upper scan, and a lower scan. That is the whole start.</p>
          </div>
          <ol className="create-case-steps">
            <li>
              <span>01</span>
              Name the case
            </li>
            <li>
              <span>02</span>
              Add the upper scan
            </li>
            <li>
              <span>03</span>
              Add the lower scan
            </li>
          </ol>
          <ProcessModeSwitch note />
          <ArchMark />
        </aside>

        <main className="create-case-screen-main">
          <form
            id={formId}
            className="create-case-form"
            data-testid="create-case-form"
            onSubmit={(event) => void handleSubmit(event)}
            noValidate
          >
            <header className="create-case-form-header">
              <h1>Create Case</h1>
              <p>Enter case details and upload the Upper and Lower scans.</p>
            </header>

            <section className="create-case-section" aria-labelledby="create-case-patient-label">
              <label id="create-case-patient-label" htmlFor="create-case-patient">
                Patient / Case
              </label>
              <input
                id="create-case-patient"
                data-testid="create-case-patient"
                name="patientReference"
                value={patientReference}
                onChange={(event) => {
                  setPatientReference(event.target.value);
                  if (localErrors.patientReference) {
                    setLocalErrors((current) => ({ ...current, patientReference: undefined }));
                  }
                }}
                placeholder="Patient name or case reference"
                autoComplete="off"
                autoFocus
                disabled={isBusy}
                aria-invalid={Boolean(localErrors.patientReference)}
              />
              {localErrors.patientReference ? (
                <p className="create-case-field-error" data-testid="create-case-patient-error">
                  {localErrors.patientReference}
                </p>
              ) : null}
            </section>

            <section className="create-case-section" aria-labelledby="create-case-scans-label">
              <h2 id="create-case-scans-label" className="create-case-section-title">
                Scans
              </h2>

              <ScanSlot
                title="Upper"
                file={upperFile}
                error={localErrors.upperFile ?? null}
                isBusy={isBusy}
                isDragOver={dragArch === "upper"}
                inputRef={upperInputRef}
                inputId="create-case-upper-file"
                inputTestId="create-case-upper-file"
                browseTestId="create-case-upper-browse"
                slotTestId="create-case-upper-upload"
                filenameTestId="create-case-upper-filename"
                errorTestId="create-case-upper-error"
                inputLabel="Upload Upper scan"
                onPick={(file) => selectArchFile("upper", file)}
                onBrowse={() => upperInputRef.current?.click()}
                onDragEnter={() => setDragArch("upper")}
                onDragLeave={() => setDragArch((current) => (current === "upper" ? null : current))}
                onDrop={(event) => handleDrop("upper", event)}
              />

              <ScanSlot
                title="Lower"
                file={lowerFile}
                error={localErrors.lowerFile ?? null}
                isBusy={isBusy}
                isDragOver={dragArch === "lower"}
                inputRef={lowerInputRef}
                inputId="create-case-lower-file"
                inputTestId="create-case-lower-file"
                browseTestId="create-case-lower-browse"
                slotTestId="create-case-lower-upload"
                filenameTestId="create-case-lower-filename"
                errorTestId="create-case-lower-error"
                inputLabel="Upload Lower scan"
                onPick={(file) => selectArchFile("lower", file)}
                onBrowse={() => lowerInputRef.current?.click()}
                onDragEnter={() => setDragArch("lower")}
                onDragLeave={() => setDragArch((current) => (current === "lower" ? null : current))}
                onDrop={(event) => handleDrop("lower", event)}
              />
            </section>

            {errorMessage ? (
              <p className="create-case-submit-error" data-testid="create-case-submit-error" role="alert">
                {errorMessage}
              </p>
            ) : null}

            <button
              type="submit"
              className="create-case-submit"
              data-testid="create-case-submit"
              disabled={!canSubmit}
              aria-label="Create Case"
            >
              {isBusy ? "Creating case…" : "Create Case"}
            </button>
          </form>
          {onOpenExistingCase ? (
            <details className="create-case-open-existing" data-testid="open-existing-case">
              <summary>Open a saved case</summary>
              <form onSubmit={(event) => void handleOpenExistingCase(event)} noValidate>
                <label htmlFor="open-existing-case-id">Case ID</label>
                <div className="create-case-open-existing-row">
                  <input
                    id="open-existing-case-id"
                    data-testid="open-existing-case-id"
                    value={existingCaseId}
                    onChange={(event) => setExistingCaseId(event.target.value)}
                    autoComplete="off"
                    disabled={isBusy}
                    placeholder="Paste a saved case ID"
                  />
                  <button type="submit" disabled={isBusy || !existingCaseId.trim()}>
                    {isBusy ? "Opening…" : "Open Case"}
                  </button>
                </div>
                {openCaseError ? (
                  <p className="create-case-submit-error" role="alert" data-testid="open-existing-case-error">
                    {openCaseError}
                  </p>
                ) : null}
              </form>
            </details>
          ) : null}
        </main>
      </div>
    </div>
  );
}

function ScanSlot({
  title,
  file,
  error,
  isBusy,
  isDragOver,
  inputRef,
  inputId,
  inputTestId,
  browseTestId,
  slotTestId,
  filenameTestId,
  errorTestId,
  inputLabel,
  onPick,
  onBrowse,
  onDragEnter,
  onDragLeave,
  onDrop,
}: {
  title: string;
  file: File | null;
  error: string | null;
  isBusy: boolean;
  isDragOver: boolean;
  inputRef: RefObject<HTMLInputElement>;
  inputId: string;
  inputTestId: string;
  browseTestId: string;
  slotTestId: string;
  filenameTestId: string;
  errorTestId: string;
  inputLabel: string;
  onPick: (file: File | null) => void;
  onBrowse: () => void;
  onDragEnter: () => void;
  onDragLeave: () => void;
  onDrop: (event: DragEvent<HTMLElement>) => void;
}): JSX.Element {
  const className = [
    "create-case-upload",
    file ? "is-selected" : "",
    error ? "is-invalid" : "",
    isDragOver ? "is-dragover" : "",
  ]
    .filter(Boolean)
    .join(" ");

  return (
    <div
      className={className}
      data-testid={slotTestId}
      onDragEnter={(event) => {
        event.preventDefault();
        if (!isBusy) onDragEnter();
      }}
      onDragOver={(event) => {
        event.preventDefault();
        if (!isBusy) onDragEnter();
      }}
      onDragLeave={(event) => {
        event.preventDefault();
        onDragLeave();
      }}
      onDrop={onDrop}
    >
      <div className="create-case-upload-head">
        <strong>{title}</strong>
        <span className="create-case-upload-hint">STL · PLY · OBJ</span>
      </div>
      <input
        ref={inputRef}
        id={inputId}
        data-testid={inputTestId}
        type="file"
        accept=".stl,.ply,.obj"
        disabled={isBusy}
        aria-label={inputLabel}
        onChange={(event) => {
          const picked = event.target.files?.[0] ?? null;
          onPick(picked);
        }}
      />
      <button
        type="button"
        className="create-case-upload-button"
        disabled={isBusy}
        data-testid={browseTestId}
        onClick={onBrowse}
      >
        {file ? `Replace ${title} scan` : `Choose ${title} scan`}
      </button>
      <p
        className={`create-case-file-name${file ? " is-selected" : ""}`}
        data-testid={filenameTestId}
      >
        {file ? (
          <>
            <span className="create-case-file-mark" aria-hidden="true" />
            {file.name}
            <span className="create-case-file-size">{formatFileSize(file.size)}</span>
          </>
        ) : (
          `No ${title} scan selected`
        )}
      </p>
      {error ? (
        <p className="create-case-field-error" data-testid={errorTestId}>
          {error}
        </p>
      ) : null}
    </div>
  );
}

function ArchMark(): JSX.Element {
  return (
    <svg className="create-case-arch" viewBox="0 0 220 92" aria-hidden="true">
      <path
        d="M18 78c8-36 38-62 92-62s84 26 92 62"
        fill="none"
        stroke="currentColor"
        strokeWidth="1.4"
        strokeLinecap="round"
      />
      <path
        d="M46 74c6-24 28-42 64-42s58 18 64 42"
        fill="none"
        stroke="currentColor"
        strokeWidth="1"
        strokeLinecap="round"
        opacity="0.55"
      />
    </svg>
  );
}
