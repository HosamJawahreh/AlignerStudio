import * as THREE from "three";
import { MeshBVH } from "three-mesh-bvh";

self.onmessage = (event: MessageEvent<{ id: number; positions: Float32Array; index: Uint32Array }>) => {
  const { id, positions, index } = event.data;
  try {
    const geometry = new THREE.BufferGeometry();
    geometry.setAttribute("position", new THREE.BufferAttribute(positions, 3));
    geometry.setIndex(new THREE.BufferAttribute(index, 1));
    const tree = new MeshBVH(geometry, { indirect: true } as ConstructorParameters<typeof MeshBVH>[1]);
    const serialized = MeshBVH.serialize(
      tree,
      { copyIndexBuffer: false } as Parameters<typeof MeshBVH.serialize>[1],
    ) as ReturnType<typeof MeshBVH.serialize> & { indirectBuffer?: Uint32Array };
    const transfer: Transferable[] = [...serialized.roots];
    if (serialized.index) transfer.push(serialized.index.buffer);
    if (serialized.indirectBuffer) transfer.push(serialized.indirectBuffer.buffer);
    (self as unknown as { postMessage(message: unknown, transfer: Transferable[]): void })
      .postMessage({ id, serialized }, transfer);
  } catch (error) {
    self.postMessage({ id, error: String(error) });
  }
};
