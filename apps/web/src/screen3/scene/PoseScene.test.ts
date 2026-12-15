import { describe, expect, it } from "vitest";
import * as THREE from "three";
import { toothLabelAnchor } from "./PoseScene";

describe("Screen 3 tooth-number sticker placement", () => {
  it("anchors the sticker to the camera-facing surface at the crown center", () => {
    const mesh = new THREE.Mesh(
      new THREE.BoxGeometry(2, 2, 2),
      new THREE.MeshBasicMaterial(),
    );
    const camera = new THREE.PerspectiveCamera(45, 1, 0.1, 100);
    camera.position.set(0, 0, 5);
    camera.lookAt(0, 0, 0);
    mesh.updateMatrixWorld(true);
    camera.updateMatrixWorld(true);

    const anchor = toothLabelAnchor(mesh, camera);

    expect(anchor).not.toBeNull();
    expect(anchor?.x).toBeCloseTo(0);
    expect(anchor?.y).toBeCloseTo(0);
    expect(anchor?.z).toBeCloseTo(1.08);
  });
});
