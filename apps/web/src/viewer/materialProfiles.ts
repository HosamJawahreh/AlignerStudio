import * as THREE from "three";

export type PresentationArch = "upper" | "lower";

/** Which enamel set a viewer draws. Presentation only; never stored with clinical data. */
export type ToothPresentation = "standard" | "verify";

export interface DentalMaterialProfiles {
  enamelCurrent: THREE.MeshPhysicalMaterialParameters;
  enamelUpper: THREE.MeshPhysicalMaterialParameters;
  enamelLower: THREE.MeshPhysicalMaterialParameters;
  verifyEnamelUpper: Readonly<THREE.MeshPhysicalMaterialParameters>;
  verifyEnamelLower: Readonly<THREE.MeshPhysicalMaterialParameters>;
  enamelSelected: THREE.MeshPhysicalMaterialParameters;
  verifySelectionUpper: Readonly<{ color: number }>;
  verifySelectionLower: Readonly<{ color: number }>;
  enamelHovered: THREE.MeshPhysicalMaterialParameters;
  enamelTarget: THREE.MeshStandardMaterialParameters;
  enamelGhost: THREE.MeshStandardMaterialParameters;
  gingivaReal: THREE.MeshStandardMaterialParameters;
  verifyGingivaBase: Readonly<THREE.MeshStandardMaterialParameters>;
  gingivaVisualization: THREE.MeshStandardMaterialParameters;
  originalScanUpper: THREE.MeshStandardMaterialParameters;
  originalScanLower: THREE.MeshStandardMaterialParameters;
  collisionHighlight: THREE.MeshBasicMaterialParameters;
  contactHighlight: THREE.MeshBasicMaterialParameters;
  iprHighlight: THREE.MeshBasicMaterialParameters;
  movementVector: THREE.LineBasicMaterialParameters;
}

/**
 * Clinical coral and porcelain presentation profiles.
 * Visualization only. Never feed treatment math, validation, or export.
 *
 * Cool porcelain enamel and warm coral gingiva follow the dental reference palette.
 */
export const dentalMaterialProfiles: DentalMaterialProfiles = {
  enamelCurrent: {
    color: 0xdce2e4,
    roughness: 0.42,
    metalness: 0.01,
    envMapIntensity: 0.48,
    clearcoat: 0.58,
    clearcoatRoughness: 0.3,
    sheen: 0.18,
    sheenRoughness: 0.48,
    sheenColor: 0xf0f3f4,
  },
  enamelUpper: {
    color: 0xe0e5e7,
    roughness: 0.38,
    metalness: 0.01,
    envMapIntensity: 0.52,
    clearcoat: 0.62,
    clearcoatRoughness: 0.26,
    sheen: 0.14,
    sheenRoughness: 0.44,
    sheenColor: 0xf5f7f8,
  },
  enamelLower: {
    color: 0xd9e0e2,
    roughness: 0.4,
    metalness: 0.01,
    envMapIntensity: 0.48,
    clearcoat: 0.58,
    clearcoatRoughness: 0.28,
    sheen: 0.12,
    sheenRoughness: 0.48,
    sheenColor: 0xf0f3f4,
  },
  /** Verify Teeth porcelain (semi-matte), with warm ivory enamel in both arches. */
  verifyEnamelUpper: Object.freeze({
    color: 0xf2e7d8,
    roughness: 0.55,
    metalness: 0,
    clearcoat: 0.1,
    clearcoatRoughness: 0.45,
    sheen: 0.1,
    sheenRoughness: 0.6,
    sheenColor: 0xf7f1e8,
  }),
  verifyEnamelLower: Object.freeze({
    color: 0xf0e2d4,
    roughness: 0.55,
    metalness: 0,
    clearcoat: 0.1,
    clearcoatRoughness: 0.45,
    sheen: 0.1,
    sheenRoughness: 0.6,
    sheenColor: 0xf6eee3,
  }),
  /**
   * Verify-only selected-tooth colors remain cool blue so selection stays distinct from porcelain.
   */
  verifySelectionUpper: Object.freeze({ color: 0x9ebfdd }),
  verifySelectionLower: Object.freeze({ color: 0xbddef9 }),
  enamelSelected: {
    color: 0xf0f3f4,
    roughness: 0.36,
    metalness: 0.01,
    emissive: 0x2a2218,
    emissiveIntensity: 0.035,
    envMapIntensity: 0.5,
    clearcoat: 0.62,
    clearcoatRoughness: 0.26,
  },
  enamelHovered: {
    color: 0xcbd5d9,
    roughness: 0.44,
    metalness: 0.01,
    emissive: 0x1a1612,
    emissiveIntensity: 0.02,
    envMapIntensity: 0.48,
    clearcoat: 0.68,
    clearcoatRoughness: 0.25,
  },
  enamelTarget: {
    color: 0xd8e4ec,
    roughness: 0.48,
    metalness: 0.01,
    envMapIntensity: 0.32,
    transparent: true,
    opacity: 0.55,
    depthWrite: false,
  },
  enamelGhost: {
    color: 0xc5d0d8,
    roughness: 0.52,
    metalness: 0.01,
    envMapIntensity: 0.28,
    transparent: true,
    opacity: 0.42,
    depthWrite: false,
  },
  /**
   * Observed/source gingiva shell — coral, DoubleSide so thin IO-scan tissue is not
   * culled into a ribbon from occlusal/oblique doctor views.
   */
  gingivaReal: {
    color: 0xed8186,
    roughness: 0.78,
    metalness: 0,
    envMapIntensity: 0.2,
    emissive: 0x321013,
    emissiveIntensity: 0.1,
    side: THREE.DoubleSide,
    polygonOffset: true,
    polygonOffsetFactor: 2,
    polygonOffsetUnits: 2,
  },
  /**
   * Verify coral gingiva uses the same reference palette as observed gingiva.
   */
  verifyGingivaBase: Object.freeze({
    color: 0xed8186,
    roughness: 0.62,
    metalness: 0,
    envMapIntensity: 0.2,
    emissive: 0x321013,
    emissiveIntensity: 0.1,
    side: THREE.DoubleSide,
    polygonOffset: true,
    polygonOffsetFactor: 2,
    polygonOffsetUnits: 2,
  }),
  gingivaVisualization: {
    color: 0xe9948e,
    roughness: 0.8,
    metalness: 0,
    envMapIntensity: 0.12,
    transparent: true,
    opacity: 0.48,
    depthWrite: false,
    side: THREE.DoubleSide,
    polygonOffset: true,
    polygonOffsetFactor: 3,
    polygonOffsetUnits: 3,
  },
  originalScanUpper: {
    color: 0xe5a29c,
    roughness: 0.82,
    metalness: 0,
    envMapIntensity: 0.2,
    transparent: true,
    opacity: 0.18,
    depthWrite: false,
    side: THREE.DoubleSide,
  },
  originalScanLower: {
    color: 0xdc928c,
    roughness: 0.84,
    metalness: 0,
    envMapIntensity: 0.18,
    transparent: true,
    opacity: 0.18,
    depthWrite: false,
    side: THREE.DoubleSide,
  },
  collisionHighlight: { color: 0xd96a62, transparent: true, opacity: 0.78 },
  contactHighlight: { color: 0xd0a24a, transparent: true, opacity: 0.72 },
  iprHighlight: { color: 0xc8884e, transparent: true, opacity: 0.7 },
  movementVector: { color: 0xc9a45a, transparent: true, opacity: 0.85 },
};

export function enamelProfileForArch(arch: PresentationArch): THREE.MeshPhysicalMaterialParameters {
  return arch === "upper" ? dentalMaterialProfiles.enamelUpper : dentalMaterialProfiles.enamelLower;
}

export function enamelProfileFor(
  arch: PresentationArch,
  presentation: ToothPresentation = "standard",
): Readonly<THREE.MeshPhysicalMaterialParameters> {
  if (presentation !== "verify") return enamelProfileForArch(arch);
  return arch === "upper"
    ? dentalMaterialProfiles.verifyEnamelUpper
    : dentalMaterialProfiles.verifyEnamelLower;
}

/** Gingiva profile for the accepted prepared base: coral in Verify, `gingivaReal` elsewhere. */
export function preparedBaseGingivaProfile(
  presentation: ToothPresentation = "standard",
): Readonly<THREE.MeshStandardMaterialParameters> {
  return presentation === "verify"
    ? dentalMaterialProfiles.verifyGingivaBase
    : dentalMaterialProfiles.gingivaReal;
}

export function createEnamelMaterial(
  arch: PresentationArch,
  presentation: ToothPresentation = "standard",
  wireframe = false,
): THREE.MeshPhysicalMaterial {
  return new THREE.MeshPhysicalMaterial({ ...enamelProfileFor(arch, presentation), wireframe });
}

/**
 * Layer parameters that the per-frame selection pass does not drive (it only sets colour,
 * emissive, roughness and opacity). Re-applied so a presentation switch never leaves a stale
 * clearcoat/sheen on a reused material.
 */
export function applyEnamelLayers(
  target: THREE.MeshStandardMaterial | THREE.MeshPhysicalMaterial,
  profile: Readonly<THREE.MeshPhysicalMaterialParameters>,
): void {
  if (!(target as THREE.MeshPhysicalMaterial).isMeshPhysicalMaterial) return;
  const material = target as THREE.MeshPhysicalMaterial;
  material.metalness = Number(profile.metalness ?? 0);
  material.clearcoat = Number(profile.clearcoat ?? 0);
  material.clearcoatRoughness = Number(profile.clearcoatRoughness ?? 0);
  material.sheen = Number(profile.sheen ?? 0);
  material.sheenRoughness = Number(profile.sheenRoughness ?? 1);
  material.sheenColor.set(profileColor(profile.sheenColor, 0x000000));
}

export function profileColor(value: THREE.ColorRepresentation | undefined, fallback: number): number {
  if (typeof value === "number") return value;
  if (typeof value === "string") return new THREE.Color(value).getHex();
  if (value instanceof THREE.Color) return value.getHex();
  return fallback;
}

export function scanPrimaryProfile(arch: PresentationArch): THREE.MeshStandardMaterialParameters {
  return {
    // Prepare Scans shows the uploaded scan as a neutral enamel-white surface. Coral is
    // reserved for derived gingiva so source anatomy is visually distinct from the base.
    color: arch === "upper" ? 0xe0e5e7 : 0xd9e0e2,
    roughness: 0.4,
    metalness: 0.01,
    envMapIntensity: 0.48,
    transparent: false,
    opacity: 1,
    side: THREE.DoubleSide,
  };
}
