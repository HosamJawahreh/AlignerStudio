import { useEffect, useRef, useState } from "react";
import * as THREE from "three";
import type { PoseScene } from "./scene/PoseScene";
import { findingBadgeText, type DemoIprMark } from "./demo/demoOverlays";
import type { ToothRef } from "./types";

const FINDING_ROOT_NAME = "demo-ipr-root";
const MAX_VISIBLE_CONTACT_LABELS = 8;
const MAX_VISIBLE_PROXIMITY_LABELS = 4;
const scratchPoint = new THREE.Vector3();

export interface ScanFindingControlsProps {
  scene: PoseScene | null;
  findings: readonly DemoIprMark[];
  movementStepMm: number;
  movementBusy: boolean;
  labelFor: (toothRef: ToothRef) => string;
  canNudgeTooth: (toothRef: ToothRef) => boolean;
  onMoveAlongPair: (finding: DemoIprMark, toothRef: ToothRef, direction: "away" | "toward") => void;
}

function findingKey(finding: DemoIprMark): string {
  return `${finding.kind ?? "contact"}|${finding.id}`;
}

export function ScanFindingControls({
  scene,
  findings,
  movementStepMm,
  movementBusy,
  labelFor,
  canNudgeTooth,
  onMoveAlongPair,
}: ScanFindingControlsProps) {
  const layerRef = useRef<HTMLDivElement>(null);
  const itemRefs = useRef(new Map<string, HTMLDivElement>());
  const leaderRefs = useRef(new Map<string, SVGLineElement>());
  const callbacksRef = useRef({ labelFor, canNudgeTooth, onMoveAlongPair });
  callbacksRef.current = { labelFor, canNudgeTooth, onMoveAlongPair };
  const [movementTargets, setMovementTargets] = useState<Record<string, ToothRef>>({});
  const stepText = movementStepMm.toFixed(2);

  useEffect(() => {
    const layer = layerRef.current;
    if (!scene || !layer || findings.length === 0) return;
    let frame = 0;
    let cancelled = false;
    const priority = { collision: 0, contact: 1, proximity: 2 } as const;
    const sorted = [...findings].sort((a, b) => {
      const byKind = priority[a.kind ?? "contact"] - priority[b.kind ?? "contact"];
      if (byKind !== 0) return byKind;
      return (
        (a.measurementMm ?? Number.POSITIVE_INFINITY) -
          (b.measurementMm ?? Number.POSITIVE_INFINITY) || a.id.localeCompare(b.id)
      );
    });

    const positionControls = () => {
      if (cancelled) return;
      const width = layer.clientWidth;
      const height = layer.clientHeight;
      const root = scene.scene.getObjectByName(FINDING_ROOT_NAME) as THREE.Group | null;
      const layerBounds = layer.getBoundingClientRect();
      const shell = layer.closest(".cad-shell-reset");
      const rail = shell?.querySelector<HTMLElement>('[data-testid="cad-shell-rail"]');
      const railBounds = rail?.getBoundingClientRect();
      const safeLeft = railBounds ? Math.max(8, railBounds.right - layerBounds.left + 8) : 8;
      const reviewPanel = shell?.querySelector<HTMLElement>(".s3-finding-review");
      const reviewBounds = reviewPanel?.getBoundingClientRect();
      const safeRight = reviewBounds
        ? Math.min(width - 8, reviewBounds.left - layerBounds.left - 8)
        : width - 8;
      const notice = shell?.querySelector<HTMLElement>(".s3-readonly, .s3-context-unavailable");
      const noticeBounds = notice?.getBoundingClientRect();
      const safeTop = noticeBounds ? Math.max(8, noticeBounds.bottom - layerBounds.top + 8) : 8;
      scene.camera.updateMatrixWorld(true);

      const projected: Array<{
        element: HTMLDivElement;
        leader: SVGLineElement | undefined;
        kind: NonNullable<DemoIprMark["kind"]>;
        anchorX: number;
        anchorY: number;
        boxWidth: number;
        boxHeight: number;
      }> = [];
      for (const finding of sorted) {
        const element = itemRefs.current.get(finding.id);
        const leader = leaderRefs.current.get(finding.id);
        if (!element) continue;
        element.style.visibility = "hidden";
        if (leader) leader.style.visibility = "hidden";
        const group = root?.children.find(
          (child) => child.userData.findingKey === findingKey(finding),
        );
        const anchor = group?.getObjectByName("finding-center-ring");
        if (!group || !anchor || !group.visible) continue;
        anchor.getWorldPosition(scratchPoint).project(scene.camera);
        if (
          scratchPoint.z < -1 ||
          scratchPoint.z > 1 ||
          Math.abs(scratchPoint.x) > 1 ||
          Math.abs(scratchPoint.y) > 1
        ) {
          continue;
        }

        const rect = element.getBoundingClientRect();
        const boxWidth = rect.width || 94;
        const boxHeight = rect.height || 32;
        const anchorX = ((scratchPoint.x + 1) / 2) * width;
        const anchorY = ((1 - scratchPoint.y) / 2) * height;
        projected.push({
          element,
          leader: leader ?? undefined,
          kind: finding.kind ?? "contact",
          anchorX,
          anchorY,
          boxWidth,
          boxHeight,
        });
      }

      // Keep collision/contact callouts near their actual geometry. A small number of
      // secondary proximity labels may be shown; the full findings list remains available.
      let visibleProximityCount = 0;
      let visibleContactCount = 0;
      const visible = projected
        .filter((item) => {
          if (item.kind === "collision") return true;
          if (item.kind === "contact") {
            visibleContactCount += 1;
            return visibleContactCount <= MAX_VISIBLE_CONTACT_LABELS;
          }
          visibleProximityCount += 1;
          return visibleProximityCount <= MAX_VISIBLE_PROXIMITY_LABELS;
        })
        .sort((a, b) =>
          priority[a.kind] - priority[b.kind] || a.anchorX - b.anchorX || a.anchorY - b.anchorY,
        );
      const placed: Array<{ left: number; top: number; right: number; bottom: number }> = [];
      const directions = [
        [0, -1], [1, -1], [1, 0], [1, 1], [0, 1], [-1, 1], [-1, 0], [-1, -1],
      ] as const;

      for (const item of visible) {
        const { element, leader, anchorX, anchorY, boxWidth, boxHeight } = item;
        let chosen: { left: number; top: number } | null = null;
        for (const radius of [42, 58, 76, 98, 124]) {
          for (const [dx, dy] of directions) {
            const left = anchorX + dx * radius - boxWidth / 2;
            const top = anchorY + dy * radius - boxHeight / 2;
            const right = left + boxWidth;
            const bottom = top + boxHeight;
            if (left < safeLeft || right > safeRight || top < safeTop || bottom > height - 6) {
              continue;
            }
            const overlaps = placed.some(
              (box) => left < box.right + 7 && right + 7 > box.left && top < box.bottom + 6 && bottom + 6 > box.top,
            );
            if (!overlaps) {
              chosen = { left, top };
              placed.push({ left, top, right, bottom });
              break;
            }
          }
          if (chosen) break;
        }
        if (!chosen) continue;
        element.style.left = `${chosen.left}px`;
        element.style.top = `${chosen.top}px`;
        element.style.visibility = "visible";
        if (leader) {
          const startX = Math.max(chosen.left, Math.min(anchorX, chosen.left + boxWidth));
          const startY = Math.max(chosen.top, Math.min(anchorY, chosen.top + boxHeight));
          leader.setAttribute("x1", String(startX));
          leader.setAttribute("y1", String(startY));
          leader.setAttribute("x2", String(anchorX));
          leader.setAttribute("y2", String(anchorY));
          leader.style.visibility = "visible";
        }
      }
      frame = window.requestAnimationFrame(positionControls);
    };

    frame = window.requestAnimationFrame(positionControls);
    return () => {
      cancelled = true;
      window.cancelAnimationFrame(frame);
    };
  }, [findings, scene]);

  if (findings.length === 0) return null;

  return (
    <div
      ref={layerRef}
      className="s3-scan-finding-controls"
      aria-label="On-scan contact and collision measurements"
      data-testid="screen3-scan-finding-controls"
    >
      <svg className="s3-scan-finding-leaders" aria-hidden="true">
        {findings.map((finding) => (
          <line
            key={finding.id}
            ref={(element) => {
              if (element) leaderRefs.current.set(finding.id, element);
              else leaderRefs.current.delete(finding.id);
            }}
            data-testid="screen3-scan-finding-leader"
          />
        ))}
      </svg>
      {findings.map((finding) => {
        const measuredValue =
          finding.measurementMm != null && Number.isFinite(finding.measurementMm)
            ? finding.measurementMm
            : null;
        const kind = finding.kind ?? "contact";
        const measurement = findingBadgeText(kind, measuredValue);
        const kindLabel =
          kind === "collision" ? "Collision" : kind === "proximity" ? "Gap" : "Contact";
        const target = movementTargets[finding.id] ?? finding.a;
        const otherTarget = target === finding.a ? finding.b : finding.a;
        const targetLabel = callbacksRef.current.labelFor(target);
        const otherTargetLabel = callbacksRef.current.labelFor(otherTarget);
        const movementAllowed = callbacksRef.current.canNudgeTooth(target);
        const showsMeasurement = measurement.endsWith(" mm");
        const displayValue = showsMeasurement ? measurement.slice(0, -3) : measurement;
        return (
          <div
            key={finding.id}
            ref={(element) => {
              if (element) itemRefs.current.set(finding.id, element);
              else itemRefs.current.delete(finding.id);
            }}
            className="s3-scan-finding-pill"
            data-kind={kind}
            data-origin={finding.origin ?? "validator"}
            data-finding-id={finding.id}
            data-testid="screen3-scan-finding-pill"
            style={{ visibility: "hidden" }}
            title={
              `${finding.origin === "live_geometry" ? "Live preview. " : "Validated stage. "}${
                measurement === "HIT"
                  ? `${kindLabel} detected; measured geometry, not an IPR prescription`
                  : `${kindLabel}: ${measurement} measured geometry; not an IPR prescription`
              }`
            }
          >
            <div className="s3-scan-finding-actions">
              <div className="s3-scan-finding-tooth">
                <button
                  type="button"
                  aria-label={`Move ${targetLabel} away from ${otherTargetLabel} by ${stepText} mm`}
                  title={`Move ${targetLabel} away from ${otherTargetLabel} along the measured contact direction`}
                  disabled={movementBusy || !movementAllowed}
                  onClick={(event) => {
                    event.stopPropagation();
                    callbacksRef.current.onMoveAlongPair(finding, target, "away");
                  }}
                >
                  ▲
                </button>
                <button
                  type="button"
                  aria-label={`Move ${targetLabel} toward ${otherTargetLabel} by ${stepText} mm`}
                  title={`Move ${targetLabel} toward ${otherTargetLabel} along the measured contact direction`}
                  disabled={movementBusy || !movementAllowed}
                  onClick={(event) => {
                    event.stopPropagation();
                    callbacksRef.current.onMoveAlongPair(finding, target, "toward");
                  }}
                >
                  ▼
                </button>
              </div>
              <button
                type="button"
                className="s3-scan-finding-target"
                aria-label={`Movement target ${targetLabel}. Switch to ${otherTargetLabel}`}
                title={`Move ${targetLabel}. Click to switch to ${otherTargetLabel}`}
                onClick={(event) => {
                  event.stopPropagation();
                  setMovementTargets((current) => ({ ...current, [finding.id]: otherTarget }));
                }}
              >
                {targetLabel.replace(/^FDI\s+/i, "")}
              </button>
            </div>
            <strong
              aria-label={
                measurement === "HIT"
                  ? `${kindLabel} detected`
                  : showsMeasurement
                    ? `${kindLabel}, measured ${measurement.replace(" mm", "")} millimeters`
                    : measurement
              }
            >
              {displayValue}
              {showsMeasurement ? <small>mm</small> : null}
              {finding.origin === "live_geometry" ? (
                <small className="s3-scan-finding-live-tag">LIVE</small>
              ) : null}
            </strong>
          </div>
        );
      })}
    </div>
  );
}
