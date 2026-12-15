import dragonflyExtension from "./dragonfly.ts";

export { registerDragonflyExtension as registerAstAdeExtension } from "./dragonfly.ts";
export type { DragonflyExtensionOptions as AstAdeExtensionOptions } from "./dragonfly.ts";

/**
 * Backward-compatible default export forwarding to the Dragonfly Pi extension.
 */
export default function astAdeExtension(pi: any): void {
  dragonflyExtension(pi);
}
