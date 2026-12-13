/**
 * V1.1 UX-2 final WOW — professional dental-CAD studio lighting.
 * Lights live in scene space so orbit does not swing the key light.
 */

import * as THREE from "three";
import { cameraPresetDirection, type CameraPresetId } from "../workspace/cameraNavigation";

/** Soft charcoal CAD backdrop — model remains the hero. */
export const STUDIO_BACKGROUND = 0x12171d;

export const RENDERING_PREPROCESS = {
  vertexNormals:
    "Normals are computed on a copied BufferGeometry. Source vertex arrays are not written.",
  gingivaOffset:
    "Synthetic and real gingiva materials use polygonOffset so the cervical band does not z-fight tooth surfaces. Offsets are not written back to geometry.",
} as const;

export const INCREMENTAL_UPDATE_POLICY = {
  selection: "material color targets only",
  hover: "material color targets only",
  archVisibility: "group visibility only",
  labels: "DOM display only",
  lighting: "installed once with the scene",
  materials: "profile parameters only",
} as const;

export const ORDINARY_SELECTION_MOVES_CAMERA = false;

export const SCENE_GRAPH_FACTORY = "createCaseSceneHierarchy" as const;

/**
 * Axis-pure dental review camera directions (presentation only).
 * Assumes the presentation display frame has already aligned anterior → +Z.
 * No baked lateral yaw — that belongs to the model display transform.
 */
const presetVector = (id: CameraPresetId): THREE.Vector3 =>
  new THREE.Vector3(...cameraPresetDirection(id));

/** Vector view of the canonical CAMERA_PRESETS table — not a second camera definition. */
export const DENTAL_CAMERA_DIRECTIONS = {
  fullCase: presetVector("full_case"),
  front: presetVector("front"),
  threeQuarter: presetVector("three_quarter").normalize(),
  right: presetVector("right"),
  left: presetVector("left"),
  upper: presetVector("upper"),
  lower: presetVector("lower"),
  selected: presetVector("selected"),
  back: presetVector("back"),
} as const;

export function installDentalStudioLighting(scene: THREE.Scene): void {
  scene.background = new THREE.Color(STUDIO_BACKGROUND);
  scene.fog = new THREE.FogExp2(STUDIO_BACKGROUND, 0.0018);

  const hemisphere = new THREE.HemisphereLight(0xfff4ea, 0x695155, 0.74);
  hemisphere.name = "StudioHemisphere";
  scene.add(hemisphere);

  const key = new THREE.DirectionalLight(0xfff8f0, 1.12);
  key.name = "StudioKey";
  key.position.set(4.5, 14, 12);
  key.castShadow = true;
  key.shadow.mapSize.set(2048, 2048);
  key.shadow.bias = -0.00012;
  key.shadow.normalBias = 0.025;
  key.shadow.radius = 7.5;
  key.shadow.camera.near = 0.5;
  key.shadow.camera.far = 80;
  key.shadow.camera.left = -28;
  key.shadow.camera.right = 28;
  key.shadow.camera.top = 28;
  key.shadow.camera.bottom = -28;
  scene.add(key);

  const fill = new THREE.DirectionalLight(0xd8e0ea, 0.66);
  fill.name = "StudioFill";
  fill.position.set(-11, 6, 6);
  scene.add(fill);

  const rim = new THREE.DirectionalLight(0xe8dcc8, 0.28);
  rim.name = "StudioRim";
  rim.position.set(0.5, 3.5, -12);
  scene.add(rim);

  const bounce = new THREE.DirectionalLight(0xd4c0b5, 0.58);
  bounce.name = "StudioBounce";
  bounce.position.set(0, -7, 3.5);
  scene.add(bounce);

  const ambient = new THREE.AmbientLight(0x9098a0, 0.22);
  ambient.name = "StudioAmbient";
  scene.add(ambient);
}
