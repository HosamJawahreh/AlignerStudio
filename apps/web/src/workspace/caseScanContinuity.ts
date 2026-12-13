/**
 * Screen 1 → Screen 2 case continuity.
 * Ensures real uploaded Upper/Lower bytes reach Edit Scans — no fixture fallback.
 */

export type ScanLoadState = "IDLE" | "LOADING_SCANS" | "SCANS_READY" | "SCAN_LOAD_ERROR";

export type ArchScanBuffers = {
  upper: ArrayBuffer;
  lower: ArrayBuffer;
};

export interface CaseScanLoadApi {
  downloadActivePreparedMesh(caseId: string, arch: "upper" | "lower"): Promise<ArrayBuffer>;
}

export const SCAN_LOAD_ERROR_MESSAGE =
  "Unable to load the scans. Please return to the case and try again.";

export const SCAN_LOADING_MESSAGE = "Preparing scans…";

function bufferLooksPresent(buffer: ArrayBuffer | null | undefined): buffer is ArrayBuffer {
  return Boolean(buffer && buffer.byteLength > 0);
}

export function bothArchesPresent(
  buffers: Partial<Record<"upper" | "lower", ArrayBuffer | undefined>>,
): buffers is ArchScanBuffers {
  return bufferLooksPresent(buffers.upper) && bufferLooksPresent(buffers.lower);
}

export async function readUploadBuffer(file: File): Promise<ArrayBuffer> {
  if (typeof file.arrayBuffer === "function") {
    return file.arrayBuffer();
  }
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve(reader.result as ArrayBuffer);
    reader.onerror = () => reject(reader.error ?? new Error("Unable to read uploaded scan."));
    reader.readAsArrayBuffer(file);
  });
}

/**
 * Load Screen 2 display meshes for a freshly created case.
 * Prefer the exact File bytes just uploaded (same geometry as Screen 1).
 * If local read fails, download the case's active mesh (source until preparation exists).
 * Never substitutes fixture/demo geometry.
 */
export async function loadCreateCaseScanBuffers(input: {
  caseId: string;
  upperFile: File;
  lowerFile: File;
  api: CaseScanLoadApi;
}): Promise<ArchScanBuffers> {
  try {
    const [upper, lower] = await Promise.all([
      readUploadBuffer(input.upperFile),
      readUploadBuffer(input.lowerFile),
    ]);
    if (bothArchesPresent({ upper, lower })) {
      return { upper, lower };
    }
  } catch {
    // Fall through to authoritative case download.
  }

  const [upper, lower] = await Promise.all([
    input.api.downloadActivePreparedMesh(input.caseId, "upper"),
    input.api.downloadActivePreparedMesh(input.caseId, "lower"),
  ]);
  if (!bothArchesPresent({ upper, lower })) {
    throw new Error(SCAN_LOAD_ERROR_MESSAGE);
  }
  return { upper, lower };
}
