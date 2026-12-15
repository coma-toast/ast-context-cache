/**
 * Reads an environment variable with phased compatibility fallbacks.
 * Returns the first defined, non-empty string in priority order.
 */
export function getEnv(
  env: Record<string, string | undefined>,
  primary: string,
  ...fallbacks: string[]
): string | undefined {
  for (const key of [primary, ...fallbacks]) {
    const val = env[key];
    if (val !== undefined && val !== "") {
      return val;
    }
  }
  return undefined;
}
