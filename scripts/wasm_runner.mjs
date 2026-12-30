// Runs a WebAssembly program in Node: node scripts/wasm_runner.mjs PROGRAM [ARG]...
//
// A program for wasm32-unknown-unknown has no imports, so it gets no arguments and prints nothing.

import { readFileSync } from "node:fs";
import { WASI } from "node:wasi";

const [program, ...args] = process.argv.slice(2);
const module = new WebAssembly.Module(readFileSync(program));
if (WebAssembly.Module.imports(module).length === 0) {
  process.exitCode = new WebAssembly.Instance(module).exports.main();
} else {
  const wasi = new WASI({ version: "preview1", args: [program, ...args], env: process.env });
  process.exitCode = wasi.start(new WebAssembly.Instance(module, wasi.getImportObject()));
}
