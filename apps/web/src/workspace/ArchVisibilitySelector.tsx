/**
 * Upper / Both / Lower visibility selector (Edit Scans). Presentation only: it shows or hides
 * meshes that are already loaded and never recomputes geometry.
 */

export type ArchVisibility = "upper" | "both" | "lower";

export const ARCH_VISIBILITY_OPTIONS: ReadonlyArray<{ id: ArchVisibility; label: string; testId: string }> = [
  { id: "upper", label: "Upper", testId: "arch-select-upper" },
  { id: "both", label: "Both", testId: "arch-select-both" },
  { id: "lower", label: "Lower", testId: "arch-select-lower" },
];

export function archVisibilityFrom(showUpper: boolean, showLower: boolean): ArchVisibility {
  if (showUpper && !showLower) return "upper";
  if (showLower && !showUpper) return "lower";
  return "both";
}

export function ArchVisibilitySelector({
  value,
  onChange,
  disabled = false,
}: {
  value: ArchVisibility;
  onChange: (value: ArchVisibility) => void;
  disabled?: boolean;
}): JSX.Element {
  return (
    <div className="cad-arch-select" role="group" aria-label="Arch visibility" data-testid="arch-visibility-selector">
      {ARCH_VISIBILITY_OPTIONS.map((option) => (
        <button
          key={option.id}
          type="button"
          className={`cad-arch-chip${value === option.id ? " is-active" : ""}`}
          data-testid={option.testId}
          aria-pressed={value === option.id}
          disabled={disabled}
          onPointerDown={(event) => event.stopPropagation()}
          onClick={(event) => {
            event.preventDefault();
            event.stopPropagation();
            if (value !== option.id) onChange(option.id);
          }}
        >
          {option.label}
        </button>
      ))}
    </div>
  );
}
