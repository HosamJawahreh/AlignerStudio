/**
 * The doctor view cube (three-viewport-gizmo) shared by every CAD viewport, so Verify Teeth and
 * Treatment Planning orient the same way and look the same. Camera / presentation only.
 */

import type * as THREE from "three";
import { ViewportGizmo } from "three-viewport-gizmo";

export interface ViewCubeLabels {
  top: string;
  bottom: string;
  front: string;
  back: string;
  left: string;
  right: string;
}

const face = (label: string) => ({
  label,
  color: 0x1c222a,
  labelColor: 0xe6e0d2,
  hover: { color: 0xc4a86e, labelColor: 0x12171d },
});

export function createDoctorViewCube(
  camera: THREE.PerspectiveCamera | THREE.OrthographicCamera,
  renderer: THREE.WebGLRenderer,
  container: HTMLElement,
  labels: ViewCubeLabels,
): ViewportGizmo {
  return new ViewportGizmo(camera, renderer, {
    type: "cube",
    size: 124,
    placement: "bottom-right",
    animated: true,
    speed: 1.15,
    container,
    className: "cad-viewport-gizmo",
    id: "cad-viewport-gizmo",
    offset: { right: 12, bottom: 12 },
    background: { enabled: true, color: 0x12171d, opacity: 0.82 },
    corners: { enabled: true, color: 0x2a323c, opacity: 0.95 },
    edges: { enabled: true, color: 0x3a4450, opacity: 0.9 },
    top: face(labels.top),
    bottom: face(labels.bottom),
    front: face(labels.front),
    back: face(labels.back),
    left: face(labels.left),
    right: face(labels.right),
  });
}
