/** Concise locked-stage shell. Does not invent clinical readiness. */

export function WorkflowPrerequisitePanel({
  title,
  body,
  actionLabel,
  onAction,
}: {
  title: string;
  body: string;
  actionLabel: string;
  onAction: () => void;
}): JSX.Element {
  return (
    <section className="workflow-prerequisite" data-testid="workflow-prerequisite">
      <span className="eyebrow">Prerequisite</span>
      <h2>{title}</h2>
      <p>{body}</p>
      <button
        type="button"
        className="primary-button"
        data-testid="workflow-prerequisite-action"
        onClick={onAction}
      >
        {actionLabel}
      </button>
    </section>
  );
}
