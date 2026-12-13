/**
 * Compact FV-05 source/target bar. Geometric only. No clinical axes.
 */

interface VirtualSetupBarProps {
  movedCount: number;
  showSource: boolean;
  showTarget: boolean;
  canRevert: boolean;
  selectedLabel: string | null;
  onShowSource: (visible: boolean) => void;
  onShowTarget: (visible: boolean) => void;
  onRevert: () => void;
}

export function VirtualSetupBar({
  movedCount,
  showSource,
  showTarget,
  canRevert,
  selectedLabel,
  onShowSource,
  onShowTarget,
  onRevert,
}: VirtualSetupBarProps): JSX.Element {
  return (
    <div className="virtual-setup-bar" data-testid="fv05-virtual-setup">
      <span className="eyebrow">Virtual setup</span>
      <strong data-testid="fv05-source-state">SOURCE immutable</strong>
      <strong data-testid="fv05-target-state">
        TARGET {movedCount} moved · proposed
      </strong>
      <label className="toggle-row">
        <input
          type="checkbox"
          checked={showSource}
          onChange={(event) => onShowSource(event.target.checked)}
        />
        <span>Source</span>
      </label>
      <label className="toggle-row">
        <input
          type="checkbox"
          checked={showTarget}
          onChange={(event) => onShowTarget(event.target.checked)}
        />
        <span>Target</span>
      </label>
      <button
        className="secondary-button"
        type="button"
        data-testid="fv05-revert-setup"
        disabled={!canRevert}
        onClick={onRevert}
      >
        Revert target to source
      </button>
      <small data-testid="fv05-setup-note">
        {selectedLabel ? `${selectedLabel} · ` : ""}
        Geometric target over source. Clinical axes not available. Not occlusion.
      </small>
    </div>
  );
}
