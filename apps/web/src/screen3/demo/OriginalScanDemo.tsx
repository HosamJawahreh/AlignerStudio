/**
 * Original-scan demo. Both arches are the uploaded files. No tooth objects and no FDI.
 */

import { useEffect, useRef, useState } from "react";
import * as THREE from "three";
import { OrbitControls } from "three/examples/jsm/controls/OrbitControls.js";
import { CadShell } from "../../workspace/CadShell";
import { CadTopBar } from "../../workspace/CadTopBar";
import {
  ArchVisibilitySelector,
  type ArchVisibility,
} from "../../workspace/ArchVisibilitySelector";
import { DEFAULT_API_BASE_URL } from "../api";
import { parseImportedScan } from "../../viewer/scanGeometry";
import { REAL_CASE_SCAN_ID } from "./demoEntry";

export interface OriginalScanDocument {
  case_id: string;
  presentation: "original_scan";
  clinical_acceptance: false;
  fdi_authoritative: false;
  writes: false;
  segmentation_available: false;
  doctor_message: string;
  source_kind?: string;
  segmentation_status?: {
    state: "blocked" | "not_run";
    backend: string | null;
    runtime_reason: string | null;
    message: string;
    technical_blocker?: string | null;
    inference_ran: false;
    manual_test_available: false;
  };
  source_scan_sha256: { upper: string; lower: string };
  face_count: { upper: number | null; lower: number | null };
  teeth: [];
}

export function OriginalScanDemo({
  document,
  onExit,
}: {
  document: OriginalScanDocument;
  onExit?: () => void;
}): JSX.Element {
  const host = useRef<HTMLDivElement>(null);
  const [arch, setArch] = useState<ArchVisibility>("both");
  const [error, setError] = useState<string | null>(null);
  const meshes = useRef<Partial<Record<"upper" | "lower", THREE.Mesh>>>({});
  const fitVisibleRef = useRef<() => void>(() => undefined);
  const archRef = useRef(arch);
  archRef.current = arch;

  useEffect(() => {
    const element = host.current;
    if (!element) return;
    const scene = new THREE.Scene();
    scene.background = new THREE.Color(0x1c2430);
    const camera = new THREE.PerspectiveCamera(35, 1, 0.1, 5000);
    const renderer = new THREE.WebGLRenderer({ antialias: true });
    renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    element.appendChild(renderer.domElement);
    const controls = new OrbitControls(camera, renderer.domElement);
    controls.enableDamping = true;
    scene.add(new THREE.AmbientLight(0xffffff, 0.7));
    const key = new THREE.DirectionalLight(0xffffff, 1.1);
    key.position.set(40, 80, 120);
    scene.add(key);
    let frame = 0;
    let stop = false;
    const fit = () => {
      const box = new THREE.Box3();
      for (const mesh of Object.values(meshes.current)) {
        if (mesh?.visible) box.expandByObject(mesh);
      }
      if (box.isEmpty()) return;
      const size = box.getSize(new THREE.Vector3()).length();
      const center = box.getCenter(new THREE.Vector3());
      camera.position.set(center.x, center.y, center.z + size * 1.4);
      camera.near = Math.max(size / 1000, 0.01);
      camera.far = size * 20;
      camera.lookAt(center);
      controls.target.copy(center);
      camera.updateProjectionMatrix();
      controls.update();
    };
    fitVisibleRef.current = fit;
    const draw = () => {
      if (stop) return;
      const width = element.clientWidth || 1;
      const height = element.clientHeight || 1;
      if (camera.aspect !== width / height) {
        camera.aspect = width / height;
        camera.updateProjectionMatrix();
      }
      renderer.setSize(width, height, false);
      renderer.render(scene, camera);
      frame = window.requestAnimationFrame(draw);
    };
    const base = DEFAULT_API_BASE_URL.replace(/\/+$/, "");
    void (async () => {
      let loadStep = "starting original scan load";
      try {
        for (const name of ["upper", "lower"] as const) {
          loadStep = `requesting ${name} original scan`;
          const response = await fetch(
            `${base}/cases/${document.case_id}/demo-workspace/scan/${name}`,
          );
          if (!response.ok) {
            const body = await response.json().catch(() => null);
            throw new Error(body?.detail?.code ?? "scan_unavailable");
          }
          if (response.headers.get("x-scan-sha256") !== document.source_scan_sha256[name]) {
            throw new Error("scan_hash_mismatch");
          }
          loadStep = `parsing ${name} original STL`;
          const geometry = parseImportedScan(await response.arrayBuffer());
          if (!geometry) throw new Error("scan_unreadable");
          loadStep = `preparing ${name} original geometry`;
          geometry.computeVertexNormals();
          const mesh = new THREE.Mesh(
            geometry,
            new THREE.MeshStandardMaterial({
              color: name === "upper" ? 0xf4f0ea : 0xe7e1d6,
              roughness: 0.45,
              metalness: 0,
            }),
          );
          mesh.name = name;
          mesh.visible = archRef.current === "both" || archRef.current === name;
          loadStep = `adding ${name} original geometry to the viewer`;
          scene.add(mesh);
          meshes.current[name] = mesh;
        }
        loadStep = "fitting both original scans to the viewer";
        fit();
      } catch (cause) {
        if (!stop) {
          for (const mesh of Object.values(meshes.current)) {
            if (!mesh) continue;
            scene.remove(mesh);
            (mesh.material as THREE.Material).dispose();
          }
          meshes.current = {};
          const code = cause instanceof Error ? cause.message : "scan_unavailable";
          setError(
            code === "source_scan_hash_mismatch" || code === "source_scan_changed"
              ? "The source scan hash did not match the verified case. No mesh was displayed."
              : code === "source_scan_unavailable"
                ? "The verified source scan file is unavailable. No substitute mesh was loaded."
                : `The ${loadStep} failed (${code}). No derived or demo geometry was loaded.`,
          );
        }
      }
    })();
    draw();
    return () => {
      stop = true;
      window.cancelAnimationFrame(frame);
      fitVisibleRef.current = () => undefined;
      controls.dispose();
      renderer.dispose();
      element.removeChild(renderer.domElement);
    };
  }, [document]);

  useEffect(() => {
    for (const [name, mesh] of Object.entries(meshes.current)) {
      if (mesh) mesh.visible = arch === "both" || arch === name;
    }
    const frame = window.requestAnimationFrame(() => fitVisibleRef.current());
    return () => window.cancelAnimationFrame(frame);
  }, [arch]);

  const status = document.segmentation_status ?? {
    state: "not_run" as const,
    backend: null,
    runtime_reason: null,
    message: "Segmentation has not been run. This view contains the original scan only.",
    inference_ran: false as const,
    manual_test_available: false as const,
  };
  const realCase = document.case_id === REAL_CASE_SCAN_ID;
  const visibleArches = arch === "both" ? (["upper", "lower"] as const) : ([arch] as const);

  return (
    <section
      className="s3-root is-demo-workspace"
      data-testid="original-scan-demo"
      data-demo-workspace="true"
      data-presentation="original_scan"
      data-clinical-acceptance="false"
      data-fdi-authoritative="false"
      data-tooth-count="0"
      data-case-id={document.case_id}
      data-visible-arches={arch}
      aria-label="Original scan demo"
    >
      <CadShell
        experienceMode="doctor"
        className="is-treatment-workspace is-viewport-first is-extreme-simple is-demo-workspace"
        header={
          <CadTopBar
            eyebrow={realCase ? "REAL CASE · ORIGINAL SCANS" : "ORIGINAL SCANS · NO SEGMENTATION"}
            caseName={document.case_id}
            onRequestNewCase={onExit}
          />
        }
        toolRail={
          <div
            className="cad-contextual-tools is-minimal is-overlay"
            data-testid="original-scan-tools"
          >
            <div className="cad-tool-status" data-testid="original-scan-status">
              <strong>Original source STL</strong>
              <p>{document.doctor_message}</p>
            </div>
            <ArchVisibilitySelector value={arch} onChange={setArch} />
            <button type="button" onClick={() => fitVisibleRef.current()}>
              Fit visible scan
            </button>
            <section
              aria-label="Source scan and segmentation status"
              data-testid="real-case-scan-status"
              data-segmentation-state={status.state}
              data-inference-ran={status.inference_ran ? "true" : "false"}
            >
              <strong>Segmentation: {status.state === "blocked" ? "BLOCKED" : "NOT RUN"}</strong>
              <p>{status.message}</p>
              <p>No tooth labels, derived mesh, or demo segmentation is shown.</p>
              {visibleArches.map((name) => (
                <p key={name} data-testid={`source-${name}-identity`}>
                  {name === "upper" ? "Upper" : "Lower"} · original STL ·{" "}
                  {document.face_count[name]?.toLocaleString() ?? "unknown"} faces · SHA-256{" "}
                  <code>{document.source_scan_sha256[name]}</code>
                </p>
              ))}
              {status.technical_blocker ? (
                <details>
                  <summary>Runtime details</summary>
                  <p>{status.backend ?? "unknown backend"} / {status.runtime_reason ?? "unknown reason"}</p>
                  <p>{status.technical_blocker}</p>
                </details>
              ) : null}
              <button type="button" disabled title={status.message}>
                Segmentation test unavailable
              </button>
            </section>
            <p className="metadata">
              Drag to rotate · scroll to zoom · right-drag to pan. This viewer does not modify the scans.
            </p>
          </div>
        }
        viewport={
          <div
            ref={host}
            data-testid="original-scan-viewport"
            style={{ width: "100%", height: "100%" }}
          >
            {error ? <p data-testid="original-scan-error">{error}</p> : null}
          </div>
        }
      />
    </section>
  );
}
