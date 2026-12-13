/**
 * Rebuild Scans — doctor-facing step. One action, Run Auto Rebuild (no boundary editing and no
 * manual rebuild controls); the rail reports each arch in plain language and keeps Fit and Try
 * again at hand.
 */

import { AUTO_RECON_COPY, type ReconArch } from "./autoReconstruction";

export interface AutoReconstructionArchRow {
  arch: ReconArch;
  /** `ready` / `failed` / anything else is not finished. */
  state: string;
  summary: string;
  pipelineVersion?: string | null;
  reviewStatus?: string | null;
  validation?: {
    passed?: boolean;
    findings?: readonly string[];
    geometry?: {
      self_intersection_pair_count?: number;
      topology?: {
        open_edge_count?: number;
        nonmanifold_edge_count?: number;
        connected_component_count?: number;
        watertight_topology?: boolean;
      };
      base_depth_measured_mm?: number;
      tooth_source_positions_exact?: boolean;
      stl_roundtrip_valid?: boolean;
    };
  } | null;
}

export interface AutoReconstructionToolsProps {
  busy?: boolean;
  /** Both arches rebuilt, gated and on screen. */
  ready?: boolean;
  failed?: boolean;
  /** Run Auto Rebuild is available. */
  canRun?: boolean;
  /** Automation is running this step; the doctor does not press Run. */
  automatic?: boolean;
  onRun?: () => void;
  arches: readonly AutoReconstructionArchRow[];
  onFit: () => void;
  onRetry?: () => void;
  statusMessage?: string | null;
}

export function AutoReconstructionTools({
  busy = false,
  ready = false,
  failed = false,
  canRun = false,
  automatic = false,
  onRun,
  arches,
  onFit,
  onRetry,
  statusMessage = null,
}: AutoReconstructionToolsProps): JSX.Element {
  return (
    <div
      className="cad-contextual-tools is-minimal is-overlay is-auto-reconstruction"
      data-testid="auto-reconstruction-tools"
      data-tool-context="auto-reconstruction"
      data-reconstruction-ready={ready ? "true" : "false"}
    >
      <div className="cad-contextual-tools-label">{AUTO_RECON_COPY.panel}</div>
      <div className="cad-contextual-tools-group" data-testid="tools-primary-group">
        {automatic ? null : (
          <button
            type="button"
            className={`cad-tool-btn is-run${ready ? " is-completed" : ""}`}
            data-testid="run-auto-rebuild"
            disabled={busy || !canRun || !onRun}
            onClick={(event) => {
              event.preventDefault();
              event.stopPropagation();
              onRun?.();
            }}
            onPointerDown={(event) => event.stopPropagation()}
          >
            <span>{AUTO_RECON_COPY.run}</span>
            {ready ? (
              <span
                className="cad-tool-check"
                aria-hidden="true"
                data-testid="rebuild-complete-mark"
              >
                ✓
              </span>
            ) : null}
          </button>
        )}
        {arches.map((row) => (
          <button
            key={row.arch}
            type="button"
            className={`cad-tool-btn${row.state === "ready" ? " is-completed" : ""}`}
            data-testid={`reconstruction-arch-${row.arch}`}
            data-arch-state={row.state}
            title={row.summary}
            disabled
          >
            <span>{row.arch === "upper" ? "Upper" : "Lower"}</span>
            {row.state === "ready" ? (
              <span className="cad-tool-check" aria-hidden="true">
                ✓
              </span>
            ) : row.state === "failed" ? (
              <span className="cad-tool-check is-failed" aria-hidden="true">
                !
              </span>
            ) : null}
          </button>
        ))}
        <button
          type="button"
          className="cad-tool-btn"
          data-testid="tool-fit-all"
          disabled={busy}
          onClick={(event) => {
            event.preventDefault();
            event.stopPropagation();
            onFit();
          }}
          onPointerDown={(event) => event.stopPropagation()}
        >
          Fit
        </button>
        {failed && onRetry ? (
          <button
            type="button"
            className="cad-tool-btn"
            data-testid="reconstruction-retry"
            onClick={(event) => {
              event.preventDefault();
              event.stopPropagation();
              onRetry();
            }}
            onPointerDown={(event) => event.stopPropagation()}
          >
            {AUTO_RECON_COPY.retry}
          </button>
        ) : null}
      </div>
      {arches
        .filter((row) => row.pipelineVersion === "7.6.0" && row.validation?.geometry)
        .map((row) => {
          const geometry = row.validation?.geometry;
          const topology = geometry?.topology;
          const passed = row.validation?.passed === true;
          return (
            <div
              className={`cad-tool-validation${passed ? " is-passed" : " is-failed"}`}
              data-testid={`s76-geometry-validation-${row.arch}`}
              key={`${row.arch}-s76-validation`}
            >
              <strong>
                {row.arch === "upper" ? "Upper" : "Lower"} · {passed ? "Geometry checks passed" : "Review required"}
              </strong>
              <span>
                {geometry?.self_intersection_pair_count ?? "—"} intersection pairs ·{" "}
                {topology?.open_edge_count ?? "—"} open edges ·{" "}
                {typeof geometry?.base_depth_measured_mm === "number"
                  ? `${geometry.base_depth_measured_mm.toFixed(2)} mm base`
                  : "base depth unavailable"}
              </span>
              <span>
                {topology?.watertight_topology ? "Closed mesh" : "Topology needs review"} ·{" "}
                {geometry?.tooth_source_positions_exact ? "source teeth preserved" : "tooth preservation unverified"} ·{" "}
                {geometry?.stl_roundtrip_valid ? "STL reload passed" : "STL reload needs review"} ·{" "}
                {row.reviewStatus ?? "requires_review"}
              </span>
            </div>
          );
        })}
      <p
        className={`cad-tool-status${ready ? " is-complete" : ""}${failed ? " is-failed" : ""}`}
        data-testid="auto-reconstruction-status"
      >
        {statusMessage}
      </p>
    </div>
  );
}
