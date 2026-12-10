// Minimal ambient declarations for the Node APIs these scripts use, so that
// `npx tsc --noEmit` typechecks offline with no @types/node install.
// Running the code needs nothing at all: Node 22.18+ strips types natively.
declare const process: {
  argv: string[];
  exit(code?: number): never;
};
declare module "node:fs" {
  export function readFileSync(path: string, encoding: "utf8"): string;
  export function writeFileSync(path: string, data: string): void;
  export function mkdirSync(path: string, opts?: { recursive?: boolean }): void;
  export function existsSync(path: string): boolean;
}
