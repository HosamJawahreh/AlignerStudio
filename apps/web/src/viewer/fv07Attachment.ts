/**
 * FV-07 attachment solid for the doctor viewport.
 *
 * The mesh is parametric DERIVED_GEOMETRY. A surface anchor comes from a
 * planned-mesh hit. Missing and presentation hits store no mesh. Nothing
 * here is a clinical prescription, a clinical axis, or occlusion.
 */

export const FRAME_CONVENTION = "geometric_surface_normal_v1";
export const ELLIPSOID_RINGS = 4;
export const ELLIPSOID_SEGMENTS = 8;
const MIN_DIMENSION = 1e-4;
const MAX_DIMENSION = 50;

export type AttachmentType = "rectangular" | "ellipsoid";
export type Vec3 = readonly [number, number, number];

export interface AttachmentShape {
  width: number;
  height: number;
  depth: number;
  yawRadians: number;
  tiltRadians: number;
}

export interface AttachmentRecord {
  attachmentId: string;
  lineageId: string;
  toothInstanceId: string;
  setupVersionId: string;
  source: "doctor";
  provenance: "generated" | "fixture";
  truthClass: "DERIVED_GEOMETRY";
  attachmentType: AttachmentType;
  shape: AttachmentShape;
  position: Vec3;
  orientation: readonly number[];
  surfaceFace: number;
  surfaceNormal: Vec3;
  vertices: readonly Vec3[];
  faces: readonly Vec3[];
  meshHash: string;
  version: number;
  parentAttachmentId: string | null;
  createdAt: string;
  validationStatus: "REQUIRES_REVIEW";
  clinicalPrescription: false;
  clinicalAxes: false;
  occlusion: false;
  verified: false;
}

export interface SurfaceAnchor {
  toothInstanceId: string;
  point: Vec3;
  normal: Vec3;
  faceIndex: number;
  presentation?: boolean;
}

export interface AttachmentTemplate {
  attachmentType: AttachmentType;
  shape: AttachmentShape;
}

export interface AttachmentEditorState {
  records: readonly AttachmentRecord[];
  undoStack: readonly (readonly AttachmentRecord[])[];
  redoStack: readonly (readonly AttachmentRecord[])[];
  clipboard: AttachmentTemplate | null;
  selectedLineageId: string | null;
  observedSetupVersionId: string;
  placeArmed: boolean;
  draftType: AttachmentType;
  draftShape: AttachmentShape;
  lastRefusal: string | null;
}

export function defaultShape(): AttachmentShape {
  return { width: 2, height: 1, depth: 0.5, yawRadians: 0, tiltRadians: 0 };
}

export function emptyAttachmentEditor(setupVersionId: string): AttachmentEditorState {
  return {
    records: [],
    undoStack: [],
    redoStack: [],
    clipboard: null,
    selectedLineageId: null,
    observedSetupVersionId: setupVersionId,
    placeArmed: false,
    draftType: "rectangular",
    draftShape: defaultShape(),
    lastRefusal: null,
  };
}

export function displayedStatus(record: AttachmentRecord, observedSetupVersionId: string): string {
  if (record.setupVersionId !== observedSetupVersionId) return "STALE";
  return record.validationStatus;
}

export function attachmentReadout(state: AttachmentEditorState): string {
  const suffix = "DERIVED_GEOMETRY · not a prescription · not occlusion · not a clinical axis";
  const selected = findRecord(state.records, state.selectedLineageId);
  if (state.lastRefusal && state.records.length === 0) {
    return `Attachment · ${refusalLabel(state.lastRefusal)} · ${suffix}`;
  }
  if (!selected) {
    const count = state.records.length;
    return `Attachment · ${count === 0 ? "none" : count} · ${suffix}`;
  }
  const status = displayedStatus(selected, state.observedSetupVersionId);
  return `Attachment · ${selected.attachmentType} · ${status} · tooth ${selected.toothInstanceId} · ${suffix}`;
}

export function generateLocalMesh(
  attachmentType: AttachmentType,
  shape: AttachmentShape,
): { vertices: Vec3[]; faces: Vec3[] } | null {
  if (!dimensionsOk(shape)) return null;
  const half: Vec3 = [shape.width / 2, shape.height / 2, shape.depth / 2];
  const built = attachmentType === "rectangular" ? box(half) : ellipsoid(half);
  return { vertices: roundVertices(built.vertices), faces: outward(built.vertices, built.faces) };
}

export function createAttachment(
  state: AttachmentEditorState,
  anchor: SurfaceAnchor | null,
  options: { fixture?: boolean; setupVersionId?: string; knownTeeth?: readonly string[] } = {},
): AttachmentEditorState {
  const setupVersionId = options.setupVersionId ?? state.observedSetupVersionId;
  const built = buildRecord({
    toothInstanceId: anchor?.toothInstanceId ?? "",
    setupVersionId,
    attachmentType: state.draftType,
    shape: state.draftShape,
    anchor,
    fixture: options.fixture ?? false,
    knownTeeth: options.knownTeeth ?? null,
    lineageId: null,
    version: 1,
    parentAttachmentId: null,
  });
  if (typeof built === "string") return { ...state, lastRefusal: built };
  return commit(state, [...state.records, built], built.lineageId);
}

export function repositionAttachment(
  state: AttachmentEditorState,
  lineageId: string,
  anchor: SurfaceAnchor | null,
): AttachmentEditorState {
  const current = requireCurrent(state, lineageId);
  if (typeof current === "string") return { ...state, lastRefusal: current };
  const built = buildRecord({
    toothInstanceId: current.toothInstanceId,
    setupVersionId: current.setupVersionId,
    attachmentType: current.attachmentType,
    shape: current.shape,
    anchor,
    fixture: current.provenance === "fixture",
    knownTeeth: null,
    lineageId: current.lineageId,
    version: current.version + 1,
    parentAttachmentId: current.attachmentId,
  });
  if (typeof built === "string") return { ...state, lastRefusal: built };
  return commit(state, replaceLineage(state.records, built), built.lineageId);
}

export function rotateAttachment(
  state: AttachmentEditorState,
  lineageId: string,
  yawRadians: number,
  tiltRadians: number,
): AttachmentEditorState {
  const current = requireCurrent(state, lineageId);
  if (typeof current === "string") return { ...state, lastRefusal: current };
  if (!Number.isFinite(yawRadians) || !Number.isFinite(tiltRadians)) {
    return { ...state, lastRefusal: "non_finite_orientation" };
  }
  const built = buildRecord({
    toothInstanceId: current.toothInstanceId,
    setupVersionId: current.setupVersionId,
    attachmentType: current.attachmentType,
    shape: { ...current.shape, yawRadians, tiltRadians },
    anchor: null,
    fixture: current.provenance === "fixture",
    knownTeeth: null,
    lineageId: current.lineageId,
    version: current.version + 1,
    parentAttachmentId: current.attachmentId,
    anchored: current,
  });
  if (typeof built === "string") return { ...state, lastRefusal: built };
  return commit(state, replaceLineage(state.records, built), built.lineageId);
}

export function resizeAttachment(
  state: AttachmentEditorState,
  lineageId: string,
  dimensions: Vec3,
): AttachmentEditorState {
  const current = requireCurrent(state, lineageId);
  if (typeof current === "string") return { ...state, lastRefusal: current };
  const built = buildRecord({
    toothInstanceId: current.toothInstanceId,
    setupVersionId: current.setupVersionId,
    attachmentType: current.attachmentType,
    shape: {
      ...current.shape,
      width: dimensions[0],
      height: dimensions[1],
      depth: dimensions[2],
    },
    anchor: null,
    fixture: current.provenance === "fixture",
    knownTeeth: null,
    lineageId: current.lineageId,
    version: current.version + 1,
    parentAttachmentId: current.attachmentId,
    anchored: current,
  });
  if (typeof built === "string") return { ...state, lastRefusal: built };
  return commit(state, replaceLineage(state.records, built), built.lineageId);
}

export function setAttachmentType(
  state: AttachmentEditorState,
  lineageId: string,
  attachmentType: AttachmentType,
): AttachmentEditorState {
  const current = requireCurrent(state, lineageId);
  if (typeof current === "string") return { ...state, lastRefusal: current };
  const built = buildRecord({
    toothInstanceId: current.toothInstanceId,
    setupVersionId: current.setupVersionId,
    attachmentType,
    shape: current.shape,
    anchor: null,
    fixture: current.provenance === "fixture",
    knownTeeth: null,
    lineageId: current.lineageId,
    version: current.version + 1,
    parentAttachmentId: current.attachmentId,
    anchored: current,
  });
  if (typeof built === "string") return { ...state, lastRefusal: built };
  return commit(state, replaceLineage(state.records, built), built.lineageId);
}

export function removeAttachment(state: AttachmentEditorState, lineageId: string): AttachmentEditorState {
  if (!findRecord(state.records, lineageId)) return { ...state, lastRefusal: "unknown_attachment" };
  return commit(
    state,
    state.records.filter((item) => item.lineageId !== lineageId),
    null,
  );
}

export function undoAttachment(state: AttachmentEditorState): AttachmentEditorState {
  if (state.undoStack.length === 0) return { ...state, lastRefusal: "undo_empty" };
  const previous = state.undoStack[state.undoStack.length - 1] ?? [];
  return {
    ...state,
    records: previous,
    undoStack: state.undoStack.slice(0, -1),
    redoStack: [...state.redoStack, state.records],
    selectedLineageId: previous.at(-1)?.lineageId ?? null,
    lastRefusal: null,
  };
}

export function redoAttachment(state: AttachmentEditorState): AttachmentEditorState {
  if (state.redoStack.length === 0) return { ...state, lastRefusal: "redo_empty" };
  const next = state.redoStack[state.redoStack.length - 1] ?? [];
  return {
    ...state,
    records: next,
    undoStack: [...state.undoStack, state.records],
    redoStack: state.redoStack.slice(0, -1),
    selectedLineageId: next.at(-1)?.lineageId ?? null,
    lastRefusal: null,
  };
}

export function copyAttachment(state: AttachmentEditorState, lineageId: string): AttachmentEditorState {
  const current = findRecord(state.records, lineageId);
  if (!current) return { ...state, lastRefusal: "unknown_attachment" };
  return {
    ...state,
    clipboard: { attachmentType: current.attachmentType, shape: current.shape },
    lastRefusal: null,
  };
}

export function pasteAttachment(
  state: AttachmentEditorState,
  anchor: SurfaceAnchor | null,
): AttachmentEditorState {
  if (!state.clipboard) return { ...state, lastRefusal: "clipboard_empty" };
  return createAttachment(
    {
      ...state,
      draftType: state.clipboard.attachmentType,
      draftShape: state.clipboard.shape,
    },
    anchor,
  );
}

export function selectAttachment(
  state: AttachmentEditorState,
  lineageId: string | null,
): AttachmentEditorState {
  if (lineageId && !findRecord(state.records, lineageId)) {
    return { ...state, lastRefusal: "unknown_attachment" };
  }
  return { ...state, selectedLineageId: lineageId, lastRefusal: null };
}

export function armAttachmentPlacement(state: AttachmentEditorState, armed: boolean): AttachmentEditorState {
  return { ...state, placeArmed: armed, lastRefusal: null };
}

export function setAttachmentDraft(
  state: AttachmentEditorState,
  draft: Partial<AttachmentShape> & { attachmentType?: AttachmentType },
): AttachmentEditorState {
  return {
    ...state,
    draftType: draft.attachmentType ?? state.draftType,
    draftShape: {
      ...state.draftShape,
      width: draft.width ?? state.draftShape.width,
      height: draft.height ?? state.draftShape.height,
      depth: draft.depth ?? state.draftShape.depth,
      yawRadians: draft.yawRadians ?? state.draftShape.yawRadians,
      tiltRadians: draft.tiltRadians ?? state.draftShape.tiltRadians,
    },
  };
}

export function observeAttachmentSetup(
  state: AttachmentEditorState,
  setupVersionId: string,
): AttachmentEditorState {
  if (state.observedSetupVersionId === setupVersionId) return state;
  return { ...state, observedSetupVersionId: setupVersionId };
}

export function attachmentMeshUserData(record: AttachmentRecord, status: string) {
  return {
    kind: "fv07-attachment" as const,
    lineageId: record.lineageId,
    toothInstanceId: record.toothInstanceId,
    geometryClass: "DERIVED_GEOMETRY" as const,
    truthClass: "DERIVED_GEOMETRY" as const,
    validationStatus: status,
    clinical: false as const,
    clinicalPrescription: false as const,
    clinicalAxes: false as const,
    occlusion: false as const,
    verified: false as const,
    presentationOnly: false as const,
  };
}

function buildRecord(input: {
  toothInstanceId: string;
  setupVersionId: string;
  attachmentType: AttachmentType;
  shape: AttachmentShape;
  anchor: SurfaceAnchor | null;
  fixture: boolean;
  knownTeeth: readonly string[] | null;
  lineageId: string | null;
  version: number;
  parentAttachmentId: string | null;
  anchored?: AttachmentRecord;
}): AttachmentRecord | string {
  if (!input.anchor && !input.anchored) return "surface_geometry_absent";
  if (!input.toothInstanceId && !input.anchored) return "missing_tooth_reference";
  const toothInstanceId = input.toothInstanceId || input.anchored?.toothInstanceId || "";
  if (!toothInstanceId) return "missing_tooth_reference";
  if (input.knownTeeth && !input.knownTeeth.includes(toothInstanceId)) return "missing_tooth_reference";
  if (!input.setupVersionId) return "missing_setup_version";
  if (input.attachmentType !== "rectangular" && input.attachmentType !== "ellipsoid") {
    return "unknown_attachment_type";
  }
  if (!dimensionsOk(input.shape) || !Number.isFinite(input.shape.yawRadians) || !Number.isFinite(input.shape.tiltRadians)) {
    return "invalid_dimensions";
  }
  const placed = place(input.anchor, input.anchored);
  if (typeof placed === "string") return placed;
  const orientation = frame(placed.normal, input.shape.yawRadians, input.shape.tiltRadians);
  if (!orientation) return "surface_frame_unavailable";
  const local = generateLocalMesh(input.attachmentType, input.shape);
  if (!local) return "mesh_generation_failed";
  const vertices = transformMesh(local.vertices, orientation, placed.point, placed.normal, input.shape.depth);
  if (!meshFinite(vertices, local.faces)) return "non_finite_transform";
  const lineageId =
    input.lineageId ??
    hashText(`${toothInstanceId}|${input.setupVersionId}|${input.attachmentType}|${placed.point.join(",")}|${input.version}`);
  const meshHash = hashText(JSON.stringify({ v: vertices, f: local.faces }));
  const attachmentId = hashText(
    JSON.stringify({
      lineage: lineageId,
      version: input.version,
      parent: input.parentAttachmentId,
      tooth: toothInstanceId,
      setup: input.setupVersionId,
      type: input.attachmentType,
      mesh: meshHash,
    }),
  );
  return {
    attachmentId,
    lineageId,
    toothInstanceId,
    setupVersionId: input.setupVersionId,
    source: "doctor",
    provenance: input.fixture ? "fixture" : "generated",
    truthClass: "DERIVED_GEOMETRY",
    attachmentType: input.attachmentType,
    shape: input.shape,
    position: placed.point,
    orientation,
    surfaceFace: placed.faceIndex,
    surfaceNormal: placed.normal,
    vertices,
    faces: local.faces,
    meshHash,
    version: input.version,
    parentAttachmentId: input.parentAttachmentId,
    createdAt: `lineage:${lineageId}:v${input.version}`,
    validationStatus: "REQUIRES_REVIEW",
    clinicalPrescription: false,
    clinicalAxes: false,
    occlusion: false,
    verified: false,
  };
}

function place(
  anchor: SurfaceAnchor | null,
  anchored?: AttachmentRecord,
): { point: Vec3; normal: Vec3; faceIndex: number } | string {
  if (!anchor) {
    if (!anchored) return "surface_geometry_absent";
    if (!finiteVec(anchored.position) || !finiteVec(anchored.surfaceNormal)) return "non_finite_transform";
    return {
      point: round3(anchored.position),
      normal: unit(anchored.surfaceNormal),
      faceIndex: anchored.surfaceFace,
    };
  }
  if (anchor.presentation) return "presentation_geometry_excluded";
  if (!anchor.toothInstanceId) return "missing_tooth_reference";
  if (!finiteVec(anchor.point) || !finiteVec(anchor.normal) || !Number.isInteger(anchor.faceIndex) || anchor.faceIndex < 0) {
    return "surface_geometry_absent";
  }
  const normal = unit(anchor.normal);
  if (!finiteVec(normal)) return "surface_frame_unavailable";
  return { point: round3(anchor.point), normal, faceIndex: anchor.faceIndex };
}

function frame(normal: Vec3, yaw: number, tilt: number): number[] | null {
  const z = unit(normal);
  if (!finiteVec(z)) return null;
  const helper: Vec3 = Math.abs(z[1]) < 0.9 ? [0, 1, 0] : [1, 0, 0];
  const x = unit(cross(helper, z));
  if (!finiteVec(x)) return null;
  const y = cross(z, x);
  const cosine = Math.cos(yaw);
  const sine = Math.sin(yaw);
  const x2 = add(scale(x, cosine), scale(y, sine));
  const y2 = add(scale(x, -sine), scale(y, cosine));
  const cosineT = Math.cos(tilt);
  const sineT = Math.sin(tilt);
  const y3 = unit(add(scale(y2, cosineT), scale(z, sineT)));
  const z3 = unit(cross(x2, y3));
  if (!finiteVec(y3) || !finiteVec(z3)) return null;
  const x3 = cross(y3, z3);
  return [...x3, ...y3, ...z3];
}

function transformMesh(
  local: readonly Vec3[],
  orientation: readonly number[],
  point: Vec3,
  normal: Vec3,
  depth: number,
): Vec3[] {
  const offset = add(point, scale(normal, depth / 2));
  return local.map((vertex) => round3(add(mulRow(vertex, orientation), offset)));
}

function mulRow(vertex: Vec3, orientation: readonly number[]): Vec3 {
  const x = orientation.slice(0, 3) as unknown as Vec3;
  const y = orientation.slice(3, 6) as unknown as Vec3;
  const z = orientation.slice(6, 9) as unknown as Vec3;
  return add(add(scale(x, vertex[0]), scale(y, vertex[1])), scale(z, vertex[2]));
}

function box(half: Vec3): { vertices: Vec3[]; faces: Vec3[] } {
  const [hx, hy, hz] = half;
  return {
    vertices: [
      [-hx, -hy, -hz],
      [hx, -hy, -hz],
      [hx, hy, -hz],
      [-hx, hy, -hz],
      [-hx, -hy, hz],
      [hx, -hy, hz],
      [hx, hy, hz],
      [-hx, hy, hz],
    ],
    faces: [
      [0, 2, 1],
      [0, 3, 2],
      [4, 5, 6],
      [4, 6, 7],
      [0, 1, 5],
      [0, 5, 4],
      [1, 2, 6],
      [1, 6, 5],
      [2, 3, 7],
      [2, 7, 6],
      [3, 0, 4],
      [3, 4, 7],
    ],
  };
}

function ellipsoid(half: Vec3): { vertices: Vec3[]; faces: Vec3[] } {
  const [hx, hy, hz] = half;
  const vertices: Vec3[] = [[0, 0, hz]];
  for (let index = 1; index < ELLIPSOID_RINGS; index += 1) {
    const phi = (Math.PI * index) / ELLIPSOID_RINGS;
    for (let step = 0; step < ELLIPSOID_SEGMENTS; step += 1) {
      const theta = (2 * Math.PI * step) / ELLIPSOID_SEGMENTS;
      vertices.push([
        hx * Math.sin(phi) * Math.cos(theta),
        hy * Math.sin(phi) * Math.sin(theta),
        hz * Math.cos(phi),
      ]);
    }
  }
  vertices.push([0, 0, -hz]);
  const south = vertices.length - 1;
  const ringStart = (index: number) => 1 + (index - 1) * ELLIPSOID_SEGMENTS;
  const faces: Vec3[] = [];
  for (let step = 0; step < ELLIPSOID_SEGMENTS; step += 1) {
    faces.push([0, ringStart(1) + step, ringStart(1) + ((step + 1) % ELLIPSOID_SEGMENTS)]);
  }
  for (let index = 1; index < ELLIPSOID_RINGS - 1; index += 1) {
    for (let step = 0; step < ELLIPSOID_SEGMENTS; step += 1) {
      const a = ringStart(index) + step;
      const b = ringStart(index) + ((step + 1) % ELLIPSOID_SEGMENTS);
      const c = ringStart(index + 1) + ((step + 1) % ELLIPSOID_SEGMENTS);
      const d = ringStart(index + 1) + step;
      faces.push([a, b, c], [a, c, d]);
    }
  }
  for (let step = 0; step < ELLIPSOID_SEGMENTS; step += 1) {
    const a = ringStart(ELLIPSOID_RINGS - 1) + step;
    const b = ringStart(ELLIPSOID_RINGS - 1) + ((step + 1) % ELLIPSOID_SEGMENTS);
    faces.push([a, south, b]);
  }
  return { vertices, faces };
}

function outward(vertices: readonly Vec3[], faces: readonly Vec3[]): Vec3[] {
  return faces.map(([a, b, c]) => {
    const triangle = [vertices[a], vertices[b], vertices[c]] as Vec3[];
    const normal = cross(sub(triangle[1], triangle[0]), sub(triangle[2], triangle[0]));
    const centroid = scale(add(add(triangle[0], triangle[1]), triangle[2]), 1 / 3);
    return dot(normal, centroid) < 0 ? [a, c, b] : [a, b, c];
  });
}

function commit(
  state: AttachmentEditorState,
  records: readonly AttachmentRecord[],
  selected: string | null,
): AttachmentEditorState {
  return {
    ...state,
    records,
    undoStack: [...state.undoStack, state.records],
    redoStack: [],
    selectedLineageId: selected,
    placeArmed: false,
    lastRefusal: null,
  };
}

function requireCurrent(state: AttachmentEditorState, lineageId: string): AttachmentRecord | string {
  const current = findRecord(state.records, lineageId);
  if (!current) return "unknown_attachment";
  if (current.setupVersionId !== state.observedSetupVersionId) return "stale_setup_version";
  return current;
}

function findRecord(records: readonly AttachmentRecord[], lineageId: string | null): AttachmentRecord | null {
  if (!lineageId) return null;
  return records.find((item) => item.lineageId === lineageId) ?? null;
}

function replaceLineage(records: readonly AttachmentRecord[], updated: AttachmentRecord): AttachmentRecord[] {
  return records.map((item) => (item.lineageId === updated.lineageId ? updated : item));
}

function dimensionsOk(shape: AttachmentShape): boolean {
  return [shape.width, shape.height, shape.depth].every(
    (value) => Number.isFinite(value) && value >= MIN_DIMENSION && value <= MAX_DIMENSION,
  );
}

function meshFinite(vertices: readonly Vec3[], faces: readonly Vec3[]): boolean {
  if (vertices.length < 3 || faces.length < 1) return false;
  return vertices.every(finiteVec) && faces.every((face) => face.every((index) => index >= 0 && index < vertices.length));
}

function refusalLabel(reason: string): string {
  if (reason === "presentation_geometry_excluded" || reason === "surface_geometry_absent") return "NOT_AVAILABLE";
  if (reason === "stale_setup_version") return "STALE";
  return "REQUIRES_REVIEW";
}

function finiteVec(values: readonly number[]): boolean {
  return values.length > 0 && values.every((value) => Number.isFinite(value));
}

function round3(values: readonly number[]): Vec3 {
  return [round(values[0] ?? Number.NaN), round(values[1] ?? Number.NaN), round(values[2] ?? Number.NaN)];
}

function roundVertices(vertices: readonly Vec3[]): Vec3[] {
  return vertices.map((vertex) => round3(vertex));
}

function round(value: number): number {
  return Math.round(value * 1e9) / 1e9;
}

function unit(values: readonly number[]): Vec3 {
  const length = Math.hypot(values[0] ?? 0, values[1] ?? 0, values[2] ?? 0);
  if (length <= 1e-12) return [Number.NaN, Number.NaN, Number.NaN];
  return round3([(values[0] ?? 0) / length, (values[1] ?? 0) / length, (values[2] ?? 0) / length]);
}

function add(a: readonly number[], b: readonly number[]): Vec3 {
  return [(a[0] ?? 0) + (b[0] ?? 0), (a[1] ?? 0) + (b[1] ?? 0), (a[2] ?? 0) + (b[2] ?? 0)];
}

function sub(a: readonly number[], b: readonly number[]): Vec3 {
  return [(a[0] ?? 0) - (b[0] ?? 0), (a[1] ?? 0) - (b[1] ?? 0), (a[2] ?? 0) - (b[2] ?? 0)];
}

function scale(values: readonly number[], factor: number): Vec3 {
  return [(values[0] ?? 0) * factor, (values[1] ?? 0) * factor, (values[2] ?? 0) * factor];
}

function cross(a: readonly number[], b: readonly number[]): Vec3 {
  return [
    (a[1] ?? 0) * (b[2] ?? 0) - (a[2] ?? 0) * (b[1] ?? 0),
    (a[2] ?? 0) * (b[0] ?? 0) - (a[0] ?? 0) * (b[2] ?? 0),
    (a[0] ?? 0) * (b[1] ?? 0) - (a[1] ?? 0) * (b[0] ?? 0),
  ];
}

function dot(a: readonly number[], b: readonly number[]): number {
  return (a[0] ?? 0) * (b[0] ?? 0) + (a[1] ?? 0) * (b[1] ?? 0) + (a[2] ?? 0) * (b[2] ?? 0);
}

function hashText(value: string): string {
  let high = 0x811c9dc5;
  let low = 0x811c9dc5 ^ 0x9e3779b9;
  for (let index = 0; index < value.length; index += 1) {
    const code = value.charCodeAt(index);
    high ^= code;
    high = Math.imul(high, 0x01000193);
    low ^= code + index;
    low = Math.imul(low, 0x01000193);
  }
  return `${(high >>> 0).toString(16).padStart(8, "0")}${(low >>> 0).toString(16).padStart(8, "0")}`;
}
