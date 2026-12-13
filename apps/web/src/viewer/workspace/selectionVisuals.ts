/**
 * Selection visual language — presentation only (V1.1 UX-2).
 * Never invents clinical status; maps existing domain signals to visual roles.
 *
 * Unresolved identity must NOT paint every tooth as a cool debug fragment.
 * Identity review is communicated by labels/chips, not rainbow mesh tints.
 */

import type { IntelligenceTruthState } from "@alignerstudio/contracts";
import * as THREE from "three";
import { dentalMaterialProfiles, enamelProfileFor, profileColor } from "../materialProfiles";
import type { PresentationArch, ToothPresentation } from "../materialProfiles";

export type ToothVisualRole =
  | "normal"
  | "hovered"
  | "selected"
  | "multi_selected"
  | "hidden"
  | "requires_review"
  | "validation_warning"
  | "validation_error"
  | "treatment_target"
  | "unavailable";

export interface ToothVisualInput {
  arch: PresentationArch;
  selected: boolean;
  hovered: boolean;
  multiSelected?: boolean;
  hidden?: boolean;
  validationStatus?: "pass" | "warning" | "fail" | string | null;
  /** WP-02 overall tooth truth — optional. */
  truthState?: IntelligenceTruthState | null;
  isTreatmentTarget?: boolean;
  /** Enamel set for the resting/hover/validation states; selection keeps its own profile. */
  presentation?: ToothPresentation;
}

export interface ToothVisualStyle {
  role: ToothVisualRole;
  color: number;
  emissive: number;
  emissiveIntensity: number;
  roughness: number;
  envMapIntensity: number;
  opacity: number;
  transparent: boolean;
}

/**
 * Resolve visual role without claiming clinical verification.
 * Selected/hovered dominate; validation severity next.
 * Identity "requires_review" stays visually normal enamel (doctor labels carry that truth).
 */
export function resolveToothVisualRole(input: ToothVisualInput): ToothVisualRole {
  if (input.hidden) return "hidden";
  if (input.selected) return "selected";
  if (input.multiSelected) return "multi_selected";
  if (input.hovered) return "hovered";
  if (input.validationStatus === "fail") return "validation_error";
  if (input.validationStatus === "warning") return "validation_warning";
  if (input.isTreatmentTarget) return "treatment_target";
  if (input.truthState === "not_available") return "unavailable";
  // Do not promote identity-requires-review into a debug material tint.
  if (input.truthState === "requires_review") return "normal";
  return "normal";
}

/** Share of the Verify selection tint a multi-selected tooth carries (secondary emphasis). */
export const VERIFY_MULTI_SELECTION_BLEND = 0.5;

/**
 * Verify selection: tint only. The albedo moves to a cool clinical blue; the
 * resting Verify porcelain roughness / envMap and layers are kept and no emissive is added, so the
 * tooth never washes toward white. Colour only: geometry and every unselected tooth are untouched.
 */
function verifySelectionStyle(
  role: "selected" | "multi_selected",
  arch: PresentationArch,
  restingColor: number,
  base: Readonly<{ roughness?: number; envMapIntensity?: number }>,
): ToothVisualStyle {
  const target =
    arch === "upper"
      ? dentalMaterialProfiles.verifySelectionUpper.color
      : dentalMaterialProfiles.verifySelectionLower.color;
  const color =
    role === "selected"
      ? target
      : new THREE.Color(restingColor)
          .lerp(new THREE.Color(target), VERIFY_MULTI_SELECTION_BLEND)
          .getHex();
  return {
    role,
    color,
    emissive: 0x000000,
    emissiveIntensity: 0,
    roughness: Number(base.roughness ?? 0.55),
    envMapIntensity: Number(base.envMapIntensity ?? 0.62),
    opacity: 1,
    transparent: false,
  };
}

export function toothVisualStyle(input: ToothVisualInput): ToothVisualStyle {
  const role = resolveToothVisualRole(input);
  const base = enamelProfileFor(input.arch, input.presentation);
  const baseColor = profileColor(base.color, input.arch === "upper" ? 0xf6eee4 : 0xeee4d6);

  if (input.presentation === "verify" && (role === "selected" || role === "multi_selected")) {
    return verifySelectionStyle(role, input.arch, baseColor, base);
  }

  switch (role) {
    case "selected": {
      const profile = dentalMaterialProfiles.enamelSelected;
      return {
        role,
        color: profileColor(profile.color, 0xf8f0e4),
        emissive: profileColor(profile.emissive, 0x4a3214),
        emissiveIntensity: Number(profile.emissiveIntensity ?? 0.11),
        roughness: Number(profile.roughness ?? 0.3),
        envMapIntensity: Number(profile.envMapIntensity ?? 0.72),
        opacity: 1,
        transparent: false,
      };
    }
    case "multi_selected": {
      const profile = dentalMaterialProfiles.enamelSelected;
      return {
        role,
        color: profileColor(profile.color, 0xf8f0e4),
        emissive: profileColor(profile.emissive, 0x4a3214),
        emissiveIntensity: Number(profile.emissiveIntensity ?? 0.11) * 0.65,
        roughness: Number(profile.roughness ?? 0.3),
        envMapIntensity: Number(profile.envMapIntensity ?? 0.72),
        opacity: 1,
        transparent: false,
      };
    }
    case "hovered": {
      const profile = dentalMaterialProfiles.enamelHovered;
      return {
        role,
        // Keep enamel hue; hover is a restrained emissive lift only.
        color: baseColor,
        emissive: profileColor(profile.emissive, 0x2c2418),
        emissiveIntensity: Number(profile.emissiveIntensity ?? 0.045),
        roughness: Number(profile.roughness ?? base.roughness ?? 0.34),
        envMapIntensity: Number(profile.envMapIntensity ?? 0.68),
        opacity: 1,
        transparent: false,
      };
    }
    case "validation_error":
      return {
        role,
        color: baseColor,
        emissive: 0x5c221c,
        emissiveIntensity: 0.1,
        roughness: Number(base.roughness ?? 0.36),
        envMapIntensity: Number(base.envMapIntensity ?? 0.6),
        opacity: 1,
        transparent: false,
      };
    case "validation_warning":
      return {
        role,
        color: baseColor,
        emissive: 0x4a3812,
        emissiveIntensity: 0.07,
        roughness: Number(base.roughness ?? 0.36),
        envMapIntensity: Number(base.envMapIntensity ?? 0.6),
        opacity: 1,
        transparent: false,
      };
    case "treatment_target": {
      const profile = dentalMaterialProfiles.enamelTarget;
      return {
        role,
        color: profileColor(profile.color, 0xd8e4ec),
        emissive: 0x000000,
        emissiveIntensity: 0,
        roughness: Number(profile.roughness ?? 0.48),
        envMapIntensity: Number(profile.envMapIntensity ?? 0.36),
        opacity: Number(profile.opacity ?? 0.55),
        transparent: true,
      };
    }
    case "requires_review":
      // Kept for API compatibility; resolveToothVisualRole maps identity review → normal.
      return {
        role: "normal",
        color: baseColor,
        emissive: 0x000000,
        emissiveIntensity: 0,
        roughness: Number(base.roughness ?? 0.36),
        envMapIntensity: Number(base.envMapIntensity ?? 0.62),
        opacity: 1,
        transparent: false,
      };
    case "unavailable":
      return {
        role,
        color: 0xc4beb4,
        emissive: 0x000000,
        emissiveIntensity: 0,
        roughness: 0.55,
        envMapIntensity: 0.4,
        opacity: 0.88,
        transparent: true,
      };
    case "hidden":
      return {
        role,
        color: baseColor,
        emissive: 0x000000,
        emissiveIntensity: 0,
        roughness: Number(base.roughness ?? 0.36),
        envMapIntensity: Number(base.envMapIntensity ?? 0.62),
        opacity: 0,
        transparent: true,
      };
    default:
      return {
        role: "normal",
        color: baseColor,
        emissive: 0x000000,
        emissiveIntensity: 0,
        roughness: Number(base.roughness ?? 0.36),
        envMapIntensity: Number(base.envMapIntensity ?? 0.62),
        opacity: 1,
        transparent: false,
      };
  }
}
