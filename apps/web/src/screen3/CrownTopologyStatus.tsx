import { useEffect, useState } from "react";
import type { CrownGeometry } from "./geometryCache";
import { inspectCrownTopology, type CrownTopology } from "./crownTopology";

type Status =
  | { state: "loading" }
  | { state: "ready"; topology: CrownTopology }
  | { state: "error"; message: string };

export function CrownTopologyStatus({ crown }: { crown: CrownGeometry | null }) {
  const [status, setStatus] = useState<Status>({ state: "loading" });

  useEffect(() => {
    if (!crown) {
      setStatus({ state: "error", message: "Selected crown geometry is unavailable." });
      return;
    }
    let cancelled = false;
    setStatus({ state: "loading" });
    void inspectCrownTopology(crown, () => cancelled).then(
      (topology) => {
        if (cancelled || !topology) return;
        setStatus({ state: "ready", topology });
      },
      (error: unknown) => {
        if (cancelled) return;
        setStatus({
          state: "error",
          message: error instanceof Error ? error.message : "Topology inspection failed.",
        });
      },
    );
    return () => {
      cancelled = true;
    };
  }, [crown]);

  return (
    <details
      className="s3-callout s3-geometry-status"
      aria-label="Tooth geometry diagnostics"
      data-testid="inspector-tooth-topology"
      data-state={status.state === "ready" ? status.topology.state : status.state.toUpperCase()}
      data-cap-state={status.state === "ready" ? status.topology.displayCap.state : "unknown"}
    >
      <summary>Geometry details</summary>
      <div className="s3-geometry-status-content">
        <strong>Tooth mesh topology</strong>
        {status.state === "loading" ? <p role="status">Inspecting indexed surface…</p> : null}
        {status.state === "error" ? <p role="alert">{status.message}</p> : null}
        {status.state === "ready" ? (
          <>
            <p>
              {status.topology.boundaryEdges === 0
                ? "No open indexed edges detected."
                : `${status.topology.boundaryEdges} open indexed edges detected.`}{" "}
              {status.topology.nonManifoldEdges} non-manifold edges ·{" "}
              {status.topology.connectedComponents} edge-connected surface
              {status.topology.connectedComponents === 1 ? "" : "s"}.
            </p>
            <p>
              {status.topology.state === "INDEX_CLOSED"
                ? "Indexed edges are closed; this is not a full watertight or solid validation."
                : status.topology.displayCap.state === "created"
                  ? "The source crown remains open. An experimental display-only cap covers its single simple boundary loop; generated geometry is excluded from selection, movement analysis, validation, staging, and export."
                  : status.topology.displayCap.state === "unavailable"
                    ? `The source crown remains open. No display cap was generated (${status.topology.displayCap.reason}).`
                    : "The source crown remains open; no display cap was needed for this geometry."}
            </p>
            {status.topology.displayCap.state === "created" ? (
              <span
                className="s3-experimental-cap-badge"
                data-testid="inspector-experimental-cap"
                data-provenance="experimental"
              >
                Experimental display cap · not clinical anatomy
              </span>
            ) : null}
          </>
        ) : null}
        <p className="s3-geometry-static-note" data-testid="inspector-gingiva-status">
          Gingiva is static source presentation. Tooth movement does not deform tissue; no
          anatomical response is modeled.
        </p>
      </div>
    </details>
  );
}
