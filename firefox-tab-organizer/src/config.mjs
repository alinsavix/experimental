import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { runtimeConfigPath } from "./paths.mjs";

export const projectRoot = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");

export function loadRuntimeConfig() {
  const configPath = runtimeConfigPath();
  let config;
  try {
    config = JSON.parse(fs.readFileSync(configPath, "utf8"));
  } catch (error) {
    throw new Error(`Cannot read runtime config at ${configPath}. Run npm run install:native-host first.`, {
      cause: error,
    });
  }
  if (!Number.isInteger(config.port) || typeof config.token !== "string" || config.token.length < 32) {
    throw new Error(`Runtime config at ${configPath} is invalid`);
  }
  return { ...config, configPath };
}
