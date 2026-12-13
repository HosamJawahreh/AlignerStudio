import * as Dialog from "@radix-ui/react-dialog";
import { useEffect, useRef, useState } from "react";
import * as THREE from "three";
import { OrbitControls } from "three/examples/jsm/controls/OrbitControls.js";
import { api, type Phase3IdentityPreviewResult } from "../api/client";
import "./phase3IdentityPreview.css";

type Arch = "upper" | "lower";
type View = "official" | "experimental";
type Decision = "retain_official" | "reject_experiment";
type Surface = { positions: Float32Array; instances: Int32Array; official: Int32Array; experimental: Int32Array };

export function decodeIdentitySurface(buffer: ArrayBuffer, faces: number): Surface {
  if (!Number.isInteger(faces) || faces <= 0 || buffer.byteLength !== faces * 48) {
    throw new Error("The comparison mesh has an invalid source-face count.");
  }
  return {
    positions: new Float32Array(buffer, 0, faces * 9),
    instances: new Int32Array(buffer, faces * 36, faces),
    official: new Int32Array(buffer, faces * 40, faces),
    experimental: new Int32Array(buffer, faces * 44, faces),
  };
}

function ComparisonMesh({ surface, view, selected }: { surface: Surface; view: View; selected: number | null }) {
  const host = useRef<HTMLDivElement>(null);
  const live = useRef<{ colors: THREE.BufferAttribute; render: () => void } | null>(null);
  const [unavailable, setUnavailable] = useState(false);
  useEffect(() => {
    const root = host.current;
    if (!root) return;
    let renderer: THREE.WebGLRenderer;
    try {
      renderer = new THREE.WebGLRenderer({ antialias: true });
    } catch {
      setUnavailable(true);
      return;
    }
    setUnavailable(false);
    renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    root.appendChild(renderer.domElement);
    const scene = new THREE.Scene();
    scene.background = new THREE.Color("#121b24");
    const geometry = new THREE.BufferGeometry();
    geometry.setAttribute("position", new THREE.BufferAttribute(surface.positions, 3));
    geometry.computeVertexNormals();
    geometry.computeBoundingSphere();
    const colors = new THREE.BufferAttribute(new Float32Array(surface.positions.length), 3);
    geometry.setAttribute("color", colors);
    const material = new THREE.MeshStandardMaterial({ vertexColors: true, side: THREE.DoubleSide, roughness: .82 });
    scene.add(new THREE.Mesh(geometry, material));
    scene.add(new THREE.HemisphereLight(0xffffff, 0x52657a, 2.15));
    const center = geometry.boundingSphere!.center;
    const radius = geometry.boundingSphere!.radius || 1;
    const camera = new THREE.PerspectiveCamera(38, 1, radius / 100, radius * 30);
    camera.position.copy(center).addScaledVector(new THREE.Vector3(0, -1, 1.3).normalize(), radius * 3.5);
    const orbit = new OrbitControls(camera, renderer.domElement);
    orbit.target.copy(center);
    orbit.update();
    const render = () => renderer.render(scene, camera);
    const resize = () => {
      const width = Math.max(root.clientWidth, 1);
      const height = Math.max(root.clientHeight, 1);
      camera.aspect = width / height;
      camera.updateProjectionMatrix();
      renderer.setSize(width, height);
      render();
    };
    const observer = typeof ResizeObserver !== "undefined" ? new ResizeObserver(resize) : null;
    observer?.observe(root);
    orbit.addEventListener("change", render);
    live.current = { colors, render };
    resize();
    return () => {
      observer?.disconnect();
      orbit.dispose();
      geometry.dispose();
      material.dispose();
      renderer.dispose();
      renderer.domElement.remove();
      live.current = null;
    };
  }, [surface]);

  useEffect(() => {
    if (!live.current) return;
    const { colors, render } = live.current;
    const c = new THREE.Color();
    surface[view].forEach((label, face) => {
      const instance = surface.instances[face];
      if (instance === -2 || label === -2) c.set("#d9a34f");
      else if (instance < 0 || label < 0) c.set("#737e8c");
      else if (instance === 0) c.set("#946572");
      else if (label === 0) c.set("#e5ddc9");
      else c.setHSL((label * .6180339) % 1, .51, .58);
      if (selected !== null && instance !== selected) c.multiplyScalar(.40);
      for (let corner = 0; corner < 3; corner += 1) colors.setXYZ(face * 3 + corner, c.r, c.g, c.b);
    });
    colors.needsUpdate = true;
    render();
  }, [surface, view, selected]);

  return <div className="phase3-mesh" ref={host} role="img" aria-label="Original scan with model identity colors">
    {unavailable ? <p>3D display is unavailable. The comparison table is available below.</p> : null}
  </div>;
}

function PreviewSession({ caseId, arch }: { caseId: string; arch: Arch }) {
  const [result, setResult] = useState<Phase3IdentityPreviewResult | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const [surface, setSurface] = useState<Surface | null>(null);
  const [surfaceError, setSurfaceError] = useState<string | null>(null);
  const [view, setView] = useState<View>("official");
  const [selected, setSelected] = useState<number | null>(null);
  const phase = result?.state;
  const previewId = result?.preview_id;
  const faceCount = result?.face_count;
  const decision = result?.decision;

  useEffect(() => {
    let active = true;
    let timer: number | undefined;
    const refresh = async () => {
      try {
        const next = await api.getPhase3IdentityPreview(caseId, arch);
        if (!active) return;
        setResult(next);
        setError(null);
        if (next.state === "running") timer = window.setTimeout(() => void refresh(), 1800);
      } catch (e) {
        if (active) setError(e instanceof Error ? e.message : "Could not load the comparison.");
      }
    };
    if (!phase || phase === "running") void refresh();
    return () => {
      active = false;
      window.clearTimeout(timer);
    };
  }, [caseId, arch, phase]);

  useEffect(() => {
    if (phase !== "ready" || !previewId || !faceCount || decision) return;
    const request = new AbortController();
    setSurfaceError(null);
    void api.getPhase3IdentitySurface(caseId, arch, previewId, request.signal)
      .then((data) => { if (!request.signal.aborted) setSurface(decodeIdentitySurface(data, faceCount)); })
      .catch((e) => {
        if (!request.signal.aborted) setSurfaceError(e instanceof Error ? e.message : "Could not display the scan.");
      });
    return () => request.abort();
  }, [caseId, arch, phase, previewId, faceCount, decision]);

  async function submit(action?: Decision) {
    setBusy(true);
    setError(null);
    try {
      const next = action && previewId
        ? await api.decidePhase3IdentityPreview(caseId, arch, previewId, action)
        : await api.runPhase3IdentityPreview(caseId, arch);
      setResult(next);
    } catch (e) {
      setError(e instanceof Error ? e.message : "The request failed.");
    } finally {
      setBusy(false);
    }
  }

  const rows = result?.instances ?? [];
  return <>
    {error ? <p role="alert">{error}</p> : null}
    {!result && !error ? <p role="status">Checking the official segmentation…</p> : null}
    {result ? <p className="phase3-version">{result.model.name} · {result.model.version}</p> : null}
    {phase === "available" || phase === "failed" ? <>
      {result?.error ? <p role="alert">{result.error}</p> : null}
      <button type="button" disabled={busy} onClick={() => void submit()}>Run experimental preview</button>
    </> : null}
    {phase === "running" ? <p role="status">Comparing identities on the official scan…</p> : null}
    {decision ? <p role="status">{decision.action === "reject_experiment"
      ? "Experimental preview rejected. The official result was kept."
      : "Official result retained."}</p> : null}
    {phase === "ready" && !decision ? <>
      <div className="phase3-controls">
        <button type="button" aria-pressed={view === "official"} onClick={() => setView("official")}>Official TGNet</button>
        <button type="button" aria-pressed={view === "experimental"} onClick={() => setView("experimental")}>Phase 3 preview</button>
        <span>{result?.changed_face_count ?? 0} faces with a different identity proposal</span>
      </div>
      {surface ? <ComparisonMesh surface={surface} selected={selected} view={view} /> :
        <p role={surfaceError ? "alert" : "status"}>{surfaceError ?? "Loading original scan…"}</p>}
      <p className="phase3-legend">Amber: uncertain face. Gray: unassigned face. Select an instance below to locate it.</p>
      <div className="phase3-table">
        <table>
          <thead><tr><th>Instance</th><th>Official prediction</th><th>Experimental proposal</th><th>Review</th></tr></thead>
          <tbody>{rows.map((row) => <tr key={row.instance_id} data-changed={row.proposed_fdi !== null && row.proposed_fdi !== row.official_fdi}>
            <td><button type="button" aria-pressed={selected === row.instance_id}
              onClick={() => setSelected((current) => current === row.instance_id ? null : row.instance_id)}>{row.instance_id}</button></td>
            <td>{row.official_fdi ?? "Unresolved"}</td>
            <td>{row.proposed_fdi ?? "Unresolved"}</td>
            <td>{[
              row.flags.includes("third_molar_presence_unverified") ? "Check third-molar presence" : "",
              row.flags.includes("unresolved_instance_binding") ? "Identity evidence unresolved" : "",
              row.flags.includes("duplicate_fdi_proposal") ? "Identity shared by multiple instances" : "",
            ].filter(Boolean).join(" · ") || "Doctor review"}</td>
          </tr>)}</tbody>
        </table>
      </div>
      <div className="phase3-controls">
        <button type="button" disabled={busy} onClick={() => void submit("retain_official")}>Keep official result</button>
        <button type="button" disabled={busy} onClick={() => void submit("reject_experiment")}>Reject experiment</button>
      </div>
    </> : null}
  </>;
}

export function Phase3IdentityPreview({ caseId, arches }: { caseId: string; arches: readonly Arch[] }) {
  const [arch, setArch] = useState<Arch>(arches[0] ?? "upper");
  const current = arches.includes(arch) ? arch : arches[0];
  if (!current) return null;
  return <Dialog.Root>
    <Dialog.Trigger className="cad-tool-btn phase3-trigger">Compare TGNet identities</Dialog.Trigger>
    <Dialog.Portal>
      <Dialog.Overlay className="phase3-backdrop" />
      <Dialog.Content className="phase3-dialog">
        <header>
          <Dialog.Title>Experimental TGNet identity comparison</Dialog.Title>
          <Dialog.Close aria-label="Close TGNet comparison">Close</Dialog.Close>
        </header>
        <Dialog.Description>The official run stays active. Review any proposed number in Verify Teeth before approving the scan.</Dialog.Description>
        <label className="phase3-arch">Scan <select aria-label="Scan arch" value={current} onChange={(e) => setArch(e.target.value as Arch)}>
          {arches.map((a) => <option value={a} key={a}>{a === "upper" ? "Upper" : "Lower"}</option>)}
        </select></label>
        <PreviewSession key={`${caseId}:${current}`} caseId={caseId} arch={current} />
      </Dialog.Content>
    </Dialog.Portal>
  </Dialog.Root>;
}
