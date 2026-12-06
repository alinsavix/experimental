import { inspectFirefoxConnection } from "../src/preflight.mjs";

process.stdout.write(`${JSON.stringify(inspectFirefoxConnection(), null, 2)}\n`);
