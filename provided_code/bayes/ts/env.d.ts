// Minimal ambient declarations for the Node APIs these scripts use, so that
// `npx tsc --noEmit` typechecks offline with no @types/node install.
// Running the code needs nothing at all: Node 22.18+ strips types natively.
declare const process: {
  argv: string[];
  exit(code?: number): never;
};
