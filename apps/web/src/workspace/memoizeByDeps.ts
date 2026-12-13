/**
 * Ref-backed memo for values computed after an early return, where hooks cannot be called.
 * Returns the cached value while every dependency is `Object.is`-equal to the previous call.
 */

export interface DepsMemoCell<T> {
  current: { deps: readonly unknown[]; value: T } | null;
}

export function memoizeByDeps<T>(cell: DepsMemoCell<T>, deps: readonly unknown[], compute: () => T): T {
  const cached = cell.current;
  if (
    cached &&
    cached.deps.length === deps.length &&
    cached.deps.every((dep, index) => Object.is(dep, deps[index]))
  ) {
    return cached.value;
  }
  const value = compute();
  cell.current = { deps: [...deps], value };
  return value;
}
