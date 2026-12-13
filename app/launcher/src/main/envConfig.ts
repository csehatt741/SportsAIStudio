import fs from "node:fs";
import path from "node:path";

export const MODEL_ENV_VARS = {
  sceneClass: "INFERENCE_SCENE_CLASS_MODEL",
  eventClass: "INFERENCE_EVENT_CLASS_MODEL",
  personDetection: "INFERENCE_PERSON_DETECTION_MODEL",
  personTrack: "INFERENCE_PERSON_TRACK_REID_MODEL",
  personClass: "INFERENCE_PERSON_CLASS_MODEL",
  jerseyNumRegionDetection: "INFERENCE_JERSEY_NUM_REGION_DETECTION_MODEL",
  jerseyNumClass: "INFERENCE_JERSEY_NUM_CLASS_MODEL",
} as const;

export type ModelKey = keyof typeof MODEL_ENV_VARS;

export const MODEL_BATCH_SIZE_ENV_VARS: Record<ModelKey, string> = {
  sceneClass: "INFERENCE_SCENE_CLASS_BATCH_SIZE",
  eventClass: "INFERENCE_EVENT_CLASS_BATCH_SIZE",
  personDetection: "INFERENCE_PERSON_DETECTION_BATCH_SIZE",
  personTrack: "INFERENCE_PERSON_TRACK_BATCH_SIZE",
  personClass: "INFERENCE_PERSON_CLASS_BATCH_SIZE",
  jerseyNumRegionDetection: "INFERENCE_JERSEY_NUM_REGION_DETECTION_BATCH_SIZE",
  jerseyNumClass: "INFERENCE_JERSEY_NUM_CLASS_BATCH_SIZE",
};

export const DEFAULT_MODEL_BATCH_SIZES: Record<ModelKey, number> = {
  sceneClass: 4,
  eventClass: 1,
  personDetection: 16,
  personTrack: 16,
  personClass: 16,
  jerseyNumRegionDetection: 16,
  jerseyNumClass: 16,
};

export interface ResolvedEnvModelConfig {
  modelsDir: string;
  modelOverrides: Partial<Record<ModelKey, string>>;
  batchSizes: Record<ModelKey, number>;
}

export function parseEnvContent(content: string): Record<string, string> {
  const result: Record<string, string> = {};

  for (const rawLine of content.split(/\r?\n/)) {
    let line = rawLine.trim();
    if (!line || line.startsWith("#")) {
      continue;
    }

    if (line.startsWith("export ")) {
      line = line.slice("export ".length).trim();
    }

    const eqIndex = line.indexOf("=");
    if (eqIndex <= 0) {
      continue;
    }

    const key = line.slice(0, eqIndex).trim();
    if (!key) {
      continue;
    }

    let value = line.slice(eqIndex + 1).trim();

    if (
      (value.startsWith('"') && value.endsWith('"') && value.length >= 2) ||
      (value.startsWith("'") && value.endsWith("'") && value.length >= 2)
    ) {
      value = value.slice(1, -1);
    } else {
      // Strip inline comment preceded by whitespace for unquoted values
      const commentMatch = /\s+#/.exec(value);
      if (commentMatch) {
        value = value.slice(0, commentMatch.index).trim();
      }
    }

    result[key] = value;
  }

  return result;
}

export function parseEnvFile(filePath: string): Record<string, string> {
  if (!fs.existsSync(filePath)) {
    return {};
  }

  try {
    const content = fs.readFileSync(filePath, "utf-8");
    return parseEnvContent(content);
  } catch {
    return {};
  }
}

export function resolveModelConfigFromEnv(
  envFilePath: string,
  defaultModelsDir: string,
  relativeBaseDir: string,
): ResolvedEnvModelConfig {
  const fileEnv = parseEnvFile(envFilePath);

  const getEnvValue = (name: string): string | undefined => {
    const fromProcess = process.env[name];
    if (typeof fromProcess === "string" && fromProcess.trim()) {
      return fromProcess.trim();
    }
    const fromFile = fileEnv[name];
    if (typeof fromFile === "string" && fromFile.trim()) {
      return fromFile.trim();
    }
    return undefined;
  };

  const rawModelPath = getEnvValue("MODEL_PATH");
  const modelsDir = rawModelPath
    ? path.resolve(relativeBaseDir, rawModelPath)
    : path.resolve(defaultModelsDir);

  const modelOverrides: Partial<Record<ModelKey, string>> = {};
  for (const [modelKey, envVarName] of Object.entries(MODEL_ENV_VARS) as [ModelKey, string][]) {
    const overrideValue = getEnvValue(envVarName);
    if (overrideValue) {
      modelOverrides[modelKey] = path.isAbsolute(overrideValue)
        ? path.resolve(overrideValue)
        : path.resolve(modelsDir, overrideValue);
    }
  }

  const batchSizes = { ...DEFAULT_MODEL_BATCH_SIZES };
  for (const [modelKey, envVarName] of Object.entries(MODEL_BATCH_SIZE_ENV_VARS) as [ModelKey, string][]) {
    const rawBatchSize = getEnvValue(envVarName);
    if (rawBatchSize) {
      const parsed = Number.parseInt(rawBatchSize, 10);
      if (Number.isFinite(parsed) && parsed >= 1) {
        batchSizes[modelKey] = parsed;
      }
    }
  }

  return {
    modelsDir,
    modelOverrides,
    batchSizes,
  };
}
