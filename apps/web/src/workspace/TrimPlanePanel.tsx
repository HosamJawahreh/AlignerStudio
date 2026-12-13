import { useState } from "react";
import type { PreparationPreview } from "../components/ScanPreparationForm";

type Arch = "upper" | "lower";
type PlaneParameters = {
  region: "plane";
  normal: [number, number, number];
  offset: number;
  accept_needs_review: true;
};

interface TrimPlanePanelProps {
  arches: readonly Arch[];
  preview: { arch: Arch; body: PreparationPreview } | null;
  disabled: boolean;
  onPreview: (arch: Arch, parameters: PlaneParameters) => void;
  onApply: (
    arch: Arch,
    parameters: PlaneParameters,
    sourceSha256: string,
    outputSha256: string,
  ) => void;
  onClose: () => void;
}

function numberValue(value: string): number | null {
  if (!value.trim()) return null;
  const parsed = Number(value);
  return Number.isFinite(parsed) ? parsed : null;
}

export function TrimPlanePanel({
  arches,
  preview,
  disabled,
  onPreview,
  onApply,
  onClose,
}: TrimPlanePanelProps): JSX.Element {
  const [selectedArch, setSelectedArch] = useState<Arch>(arches[0] ?? "upper");
  const arch = arches.includes(selectedArch) ? selectedArch : (arches[0] ?? "upper");
  const [normal, setNormal] = useState(["0", "0", "1"]);
  const [offset, setOffset] = useState("0");
  const [previewKey, setPreviewKey] = useState<string | null>(null);
  const parsedNormal = normal.map(numberValue);
  const [normalX, normalY, normalZ] = parsedNormal;
  const parsedOffset = numberValue(offset);
  const parameters: PlaneParameters | null =
    normalX === null ||
    normalY === null ||
    normalZ === null ||
    parsedOffset === null ||
    Math.hypot(normalX, normalY, normalZ) === 0
      ? null
      : {
          region: "plane",
          normal: [normalX, normalY, normalZ],
          offset: parsedOffset,
          accept_needs_review: true,
        };
  const currentKey = parameters ? `${arch}:${JSON.stringify(parameters)}` : null;
  const previewMatches =
    parameters !== null &&
    previewKey === currentKey &&
    preview?.arch === arch &&
    Boolean(preview.body.source_sha256 && preview.body.output_sha256);
  const sourceFaceCount = preview?.body.quality_comparison?.source?.face_count;
  const preparedFaceCount = preview?.body.quality_comparison?.prepared?.face_count;

  return (
    <section className="cad-trim-plane-panel" data-testid="trim-plane-panel">
      <header className="cad-extrude-panel-head">
        <strong>Optional scan-base trim</strong>
        <span>Preview and confirm each arch separately. The uploaded scan is preserved.</span>
      </header>
      <label htmlFor="trim-plane-arch">Arch</label>
      <select
        id="trim-plane-arch"
        value={arch}
        disabled={disabled || arches.length !== 2}
        onChange={(event) => {
          setSelectedArch(event.target.value === "lower" ? "lower" : "upper");
          setPreviewKey(null);
        }}
      >
        {arches.map((item) => (
          <option value={item} key={item}>
            {item === "upper" ? "Upper" : "Lower"}
          </option>
        ))}
      </select>
      <fieldset disabled={disabled}>
        <legend>Cut plane</legend>
        <div className="cad-trim-plane-vector">
          {normal.map((value, index) => (
            <label key={index}>
              Normal {["X", "Y", "Z"][index]}
              <input
                type="number"
                step="any"
                value={value}
                onChange={(event) => {
                  setNormal((current) =>
                    current.map((item, position) =>
                      position === index ? event.target.value : item,
                    ),
                  );
                  setPreviewKey(null);
                }}
              />
            </label>
          ))}
        </div>
        <label htmlFor="trim-plane-offset">Offset (scan units)</label>
        <input
          id="trim-plane-offset"
          type="number"
          step="any"
          value={offset}
          onChange={(event) => {
            setOffset(event.target.value);
            setPreviewKey(null);
          }}
        />
      </fieldset>
      <small>
        Keeps faces where point · normal is at least the offset. Reverse the normal to keep the
        opposite side. This is a geometric edit, not a clinical boundary.
      </small>
      <div className="cad-quick-actions">
        <button
          type="button"
          className="text-button"
          disabled={disabled || arches.length === 0 || !parameters}
          onClick={() => {
            if (!parameters) return;
            setPreviewKey(currentKey);
            onPreview(arch, parameters);
          }}
        >
          Preview plane
        </button>
        <button
          type="button"
          className="text-button"
          disabled={disabled || !previewMatches || !parameters}
          onClick={() => {
            if (!parameters || !preview?.body.source_sha256 || !preview.body.output_sha256) return;
            onApply(arch, parameters, preview.body.source_sha256, preview.body.output_sha256);
          }}
        >
          Confirm and apply trim
        </button>
        <button type="button" className="text-button" onClick={onClose}>
          Close
        </button>
      </div>
      {preview?.arch === arch && previewKey === currentKey ? (
        <small data-testid="trim-plane-preview">
          Preview only; no geometry changed. Source faces: {sourceFaceCount ?? "?"}; retained faces:{" "}
          {preparedFaceCount ?? "?"}. Review the result before confirming.
        </small>
      ) : null}
    </section>
  );
}
