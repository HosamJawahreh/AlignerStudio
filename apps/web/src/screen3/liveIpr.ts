/**
 * IPR marks for pairs that overlap on the stage being viewed.
 * A saved amount wins over the measured depth. A hidden pair stays hidden.
 */

export interface LiveOverlap {
  toothA: string;
  toothB: string;
  depthMm: number | null;
}

export interface LiveIprMark {
  id: string;
  a: string;
  b: string;
  label: string;
  amountMm: number;
}

export function pairKey(a: string, b: string): string {
  return [a, b].sort().join("|");
}

export function suggestedIprMm(depthMm: number | null): number {
  if (depthMm === null || !Number.isFinite(depthMm) || depthMm <= 0) return 0.2;
  const clamped = Math.min(1, Math.max(0.1, depthMm));
  return Math.round(clamped * 10) / 10;
}

export function liveIprMarks(
  overlaps: readonly LiveOverlap[],
  nameOf: (ref: string) => string,
  amounts: Readonly<Record<string, number>>,
  hidden: readonly string[],
): LiveIprMark[] {
  const skip = new Set(hidden);
  const marks: LiveIprMark[] = [];
  const seen = new Set<string>();
  for (const overlap of overlaps) {
    const id = pairKey(overlap.toothA, overlap.toothB);
    if (seen.has(id) || skip.has(id)) continue;
    seen.add(id);
    const saved = amounts[id];
    marks.push({
      id,
      a: overlap.toothA,
      b: overlap.toothB,
      label: `${nameOf(overlap.toothA)} – ${nameOf(overlap.toothB)}`,
      amountMm: saved ?? suggestedIprMm(overlap.depthMm),
    });
  }
  return marks;
}
