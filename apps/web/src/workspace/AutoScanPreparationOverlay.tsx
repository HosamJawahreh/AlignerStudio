/**
 * Compact loader over the live scan while Edit Scans prepares Upper, then Lower.
 * Renders through the shared Screen 2 operation loader (dark card, gold track, arch marks).
 * It never covers the model with an opaque layer and never replaces the scan.
 */

import type { AutoPrepArchView, AutoScanPreparationView } from "./autoScanPreparation";
import {
  CadOperationLoader,
  type CadOperationLoaderRow,
  type CadOperationLoaderView,
} from "./CadOperationLoader";

export interface AutoScanPreparationOverlayProps {
  view: AutoScanPreparationView;
  onRetry?: () => void;
}

function archRow(arch: AutoPrepArchView): CadOperationLoaderRow {
  // The current step is shown once, in the status line; the row only says where each arch is.
  const current = arch.steps.find((step) => step.state === "current");
  return {
    id: arch.arch,
    state:
      arch.state === "prepared"
        ? "done"
        : arch.state === "failed"
          ? "failed"
          : arch.state === "preparing"
            ? "running"
            : "waiting",
    dataState: arch.state,
    text: arch.text,
    currentStepId: current?.id ?? null,
  };
}

export function scanPreparationLoaderView(view: AutoScanPreparationView): CadOperationLoaderView {
  return {
    visible: view.overlayVisible,
    title: view.title,
    headline: view.headline,
    statusLine: view.statusLine,
    progress: view.progress,
    indeterminate: false,
    complete: view.complete,
    failed: view.stage === "PREPARATION_FAILED" || (view.stage === "UNKNOWN" && view.canRetry),
    rows: view.arches.map(archRow),
    detail: view.detail,
    technicalDetail: view.technicalDetail,
    canRetry: view.canRetry,
    stage: view.stage,
  };
}

export function AutoScanPreparationOverlay({ view, onRetry }: AutoScanPreparationOverlayProps): JSX.Element | null {
  return (
    <CadOperationLoader view={scanPreparationLoaderView(view)} testIdPrefix="scan-prep" onRetry={onRetry} />
  );
}
