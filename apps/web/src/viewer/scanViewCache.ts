/**
 * Local viewing cache for imported scan bytes.
 * This is not source provenance and is never uploaded.
 */

export const LOCAL_SCAN_CACHE_ROLE = "local-viewing-cache" as const;
export const LOCAL_SCAN_CACHE_LIMIT = 4;

export interface LocalScanViewRecord {
  key: string;
  caseId: string;
  arch: "upper" | "lower";
  sha256: string;
  bytes: ArrayBuffer;
  cachedAt: number;
  role: typeof LOCAL_SCAN_CACHE_ROLE;
}

export interface ScanViewStore {
  get(key: string): Promise<LocalScanViewRecord | null>;
  put(record: LocalScanViewRecord): Promise<void>;
  delete(key: string): Promise<void>;
  list(): Promise<LocalScanViewRecord[]>;
}

export function scanViewKey(caseId: string, arch: "upper" | "lower", sha256: string): string {
  return `${caseId}:${arch}:${sha256}`;
}

export async function sha256Hex(bytes: ArrayBuffer): Promise<string> {
  const digest = await crypto.subtle.digest("SHA-256", bytes);
  return Array.from(new Uint8Array(digest))
    .map((byte) => byte.toString(16).padStart(2, "0"))
    .join("");
}

export function createMemoryScanViewStore(): ScanViewStore {
  const records = new Map<string, LocalScanViewRecord>();
  return {
    async get(key) {
      return records.get(key) ?? null;
    },
    async put(record) {
      records.set(record.key, record);
    },
    async delete(key) {
      records.delete(key);
    },
    async list() {
      return [...records.values()];
    },
  };
}

async function pruneScanViewStore(store: ScanViewStore): Promise<void> {
  const records = await store.list();
  const extra = records
    .slice()
    .sort((left, right) => right.cachedAt - left.cachedAt)
    .slice(LOCAL_SCAN_CACHE_LIMIT);
  await Promise.all(extra.map((record) => store.delete(record.key)));
}

export async function saveVerifiedScanView(
  store: ScanViewStore,
  input: {
    caseId: string;
    arch: "upper" | "lower";
    expectedSha256: string;
    bytes: ArrayBuffer;
    /** Digest already verified by the caller while opening the saved case. */
    verifiedSha256?: string;
  },
): Promise<"stored" | "rejected"> {
  const [result] = await saveVerifiedScanViews(store, [input]);
  return result;
}

/** Verify and store both arches as one cache operation, pruning only once. */
export async function saveVerifiedScanViews(
  store: ScanViewStore,
  inputs: readonly {
    caseId: string;
    arch: "upper" | "lower";
    expectedSha256: string;
    bytes: ArrayBuffer;
    verifiedSha256?: string;
  }[],
): Promise<Array<"stored" | "rejected">> {
  const results = await Promise.all(inputs.map(async (input) => {
    const expected = input.expectedSha256.trim().toLowerCase();
    if (!input.caseId || !expected) return null;
    const actual = input.verifiedSha256?.trim().toLowerCase() ?? await sha256Hex(input.bytes);
    if (actual !== expected) return null;
    return {
      key: scanViewKey(input.caseId, input.arch, expected),
      caseId: input.caseId,
      arch: input.arch,
      sha256: expected,
      bytes: input.bytes,
      cachedAt: Date.now(),
      role: LOCAL_SCAN_CACHE_ROLE,
    } satisfies LocalScanViewRecord;
  }));
  await Promise.all(results.map((record) => record ? store.put(record) : Promise.resolve()));
  if (results.some(Boolean)) await pruneScanViewStore(store);
  return results.map((record) => record ? "stored" : "rejected");
}

export async function loadVerifiedScanView(
  store: ScanViewStore,
  input: { caseId: string; arch: "upper" | "lower"; expectedSha256: string },
): Promise<ArrayBuffer | null> {
  const expected = input.expectedSha256.trim().toLowerCase();
  if (!expected) return null;
  const key = scanViewKey(input.caseId, input.arch, expected);
  const record = await store.get(key);
  if (!record) return null;
  const actual = await sha256Hex(record.bytes);
  if (record.role !== LOCAL_SCAN_CACHE_ROLE || record.sha256 !== expected || actual !== expected) {
    await store.delete(key);
    return null;
  }
  return record.bytes;
}

export async function deleteLocalScanViews(
  store: ScanViewStore,
  input: { caseId: string; arch: "upper" | "lower" },
): Promise<void> {
  const records = await store.list();
  await Promise.all(
    records
      .filter((record) => record.caseId === input.caseId && record.arch === input.arch)
      .map((record) => store.delete(record.key)),
  );
}

/** Bytes for reopening a case. A hash mismatch is discarded and never shown. */
export async function restoreLocalScanViews(
  store: ScanViewStore,
  input: {
    caseId: string;
    arches: readonly { arch: "upper" | "lower"; sha256: string | null | undefined }[];
  },
): Promise<Partial<Record<"upper" | "lower", ArrayBuffer>>> {
  const restored: Partial<Record<"upper" | "lower", ArrayBuffer>> = {};
  for (const arch of input.arches) {
    if (!arch.sha256) continue;
    const bytes = await loadVerifiedScanView(store, {
      caseId: input.caseId,
      arch: arch.arch,
      expectedSha256: arch.sha256,
    });
    if (bytes) restored[arch.arch] = bytes;
  }
  return restored;
}

let browserStore: ScanViewStore | null | undefined;

/** Production viewing cache. Tests use an injected memory store and do not open IndexedDB. */
export function browserScanViewStore(): ScanViewStore | null {
  if (import.meta.env.MODE === "test") return null;
  if (typeof indexedDB === "undefined") return null;
  if (browserStore === undefined) {
    try {
      browserStore = createIndexedDbScanViewStore();
    } catch {
      browserStore = null;
    }
  }
  return browserStore;
}

const DB_NAME = "alignerstudio-local-scan-view";
const STORE_NAME = "scans";

function requestToPromise<T>(request: IDBRequest<T>): Promise<T> {
  return new Promise((resolve, reject) => {
    request.onsuccess = () => resolve(request.result);
    request.onerror = () => reject(request.error);
  });
}

export function createIndexedDbScanViewStore(): ScanViewStore {
  const open = new Promise<IDBDatabase>((resolve, reject) => {
    const request = indexedDB.open(DB_NAME, 1);
    request.onupgradeneeded = () => {
      const db = request.result;
      if (!db.objectStoreNames.contains(STORE_NAME)) {
        db.createObjectStore(STORE_NAME, { keyPath: "key" });
      }
    };
    request.onsuccess = () => resolve(request.result);
    request.onerror = () => reject(request.error);
  });

  const run = async <T>(mode: IDBTransactionMode, task: (store: IDBObjectStore) => IDBRequest<T>) => {
    const db = await open;
    const tx = db.transaction(STORE_NAME, mode);
    return requestToPromise(task(tx.objectStore(STORE_NAME)));
  };

  return {
    get(key) {
      return run<LocalScanViewRecord | undefined>("readonly", (store) => store.get(key)).then(
        (record) => record ?? null,
      );
    },
    put(record) {
      return run("readwrite", (store) => store.put(record)).then(() => undefined);
    },
    delete(key) {
      return run("readwrite", (store) => store.delete(key)).then(() => undefined);
    },
    list() {
      return run<LocalScanViewRecord[]>("readonly", (store) => store.getAll());
    },
  };
}
