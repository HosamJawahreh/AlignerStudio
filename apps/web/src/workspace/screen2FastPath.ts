export interface AutomaticScreen3Handoff {
  caseId: string;
  sourceKey: string;
}

export function createAutomaticScreen3Handoff(input: {
  caseId: string;
  sourceKey: string;
  isCurrent: () => boolean;
}): AutomaticScreen3Handoff | null {
  return input.isCurrent()
    ? { caseId: input.caseId, sourceKey: input.sourceKey }
    : null;
}
