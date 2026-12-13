/**
 * Routes view-cube clicks to the canonical Doctor camera presets.
 * The cube (three-viewport-gizmo) keeps drawing, hovering and free-dragging itself; only a click
 * on an element the router accepts skips the cube's own rotation and calls `route` instead.
 */

import * as THREE from "three";

interface ViewCubeInternals {
  _handleClick?: (event: PointerEvent) => void;
  _domRect?: DOMRect;
  _camera?: THREE.Camera;
  _intersections?: THREE.Object3D[];
}

const raycaster = new THREE.Raycaster();
const pointer = new THREE.Vector2();

/** Direction (cube space) of the cube element under the pointer, or null. Mirrors the gizmo's own pick. */
export function viewCubeHitDirection(gizmo: object, event: Pick<PointerEvent, "clientX" | "clientY">): [number, number, number] | null {
  const internals = gizmo as ViewCubeInternals;
  const rect = internals._domRect;
  const camera = internals._camera;
  const objects = internals._intersections;
  if (!rect || !camera || !objects?.length || !(rect.width > 0) || !(rect.height > 0)) return null;
  pointer.set(((event.clientX - rect.left) / rect.width) * 2 - 1, -((event.clientY - rect.top) / rect.height) * 2 + 1);
  raycaster.setFromCamera(pointer, camera);
  const hit = raycaster.intersectObjects(objects, false)[0];
  if (!hit || !hit.object.visible) return null;
  const { x, y, z } = hit.object.position;
  return [x, y, z];
}

/**
 * Wraps the cube's click handler. `route` returns true when it handled the element (the cube then
 * does not animate on its own). Returns an uninstall function; a cube without the expected
 * internals is left untouched.
 */
export function installViewCubeRouting(
  gizmo: object,
  route: (direction: [number, number, number]) => boolean,
): () => void {
  const internals = gizmo as ViewCubeInternals;
  const native = internals._handleClick;
  if (typeof native !== "function") return () => undefined;
  const wrapped = (event: PointerEvent) => {
    const direction = viewCubeHitDirection(gizmo, event);
    if (direction && route(direction)) return;
    native.call(gizmo, event);
  };
  internals._handleClick = wrapped;
  return () => {
    if (internals._handleClick === wrapped) internals._handleClick = native;
  };
}
