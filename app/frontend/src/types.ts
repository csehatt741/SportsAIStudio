export type VideoFormat = {
    id: string;
    title: string;
    extension: string;
    vcodec: string | null;
    acodec: string | null;
    note: string;
    size: number;
    url: string;
}

export type Video = {
    isFile: boolean;
    url: string;
    fileName: string;
    homeTeam: string;
    awayTeam: string;
}

export type VideoClip = {
    start: number;
    end: number;
}

export type ModelStatus =
  | "valid"
  | "missing"
  | "invalid"
  | "downloading"
  | "verifying"
  | "custom-ok"
  | "custom-missing"
  | "error";

export type ModelRuntime = "onnx" | "tensorrt";
export type ActiveModelRuntime = "onnx" | "tensorrt" | "custom";
export type TensorRtEngineStatus = "none" | "queued" | "exporting" | "ready" | "stale" | "error";

export type ModelTensorRtState = {
  status: TensorRtEngineStatus;
  engineFile: string | null;
  enginePath: string | null;
  engineSize: number | null;
  batchSize: number;
  builtBatchSize: number | null;
  fp16: boolean;
  builtFp16: boolean | null;
  staleReason: string | null;
  errorMessage: string | null;
};

export type TensorRtEnvironmentState = {
  probed: boolean;
  probing: boolean;
  cudaAvailable: boolean;
  gpuName: string | null;
  tensorrtInstalled: boolean;
  tensorrtVersion: string | null;
  exporting: boolean;
  errorMessage: string | null;
};

export type ModelItemState = {
  type: string;
  fileName: string;
  resolvedPath: string;
  expectedSize: number | null;
  downloadedBytes: number | null;
  percent: number | null;
  isCustom: boolean;
  status: ModelStatus;
  preferredRuntime: ModelRuntime;
  activeRuntime: ActiveModelRuntime;
  tensorrt: ModelTensorRtState;
  errorMessage: string | null;
};

export type ModelsState = {
  manifestVersion: string | null;
  manifestTag: string | null;
  checking: boolean;
  downloading: boolean;
  allReady: boolean;
  models: ModelItemState[];
  tensorrt: TensorRtEnvironmentState;
  errorMessage: string | null;
};

export const TEAM_CLASS_NAMES = [
  "arsenal",
  "aston_villa",
  "bournemouth",
  "brentford",
  "brighton",
  "burnley",
  "chelsea",
  "crystal_palace",
  "everton",
  "fulham",
  "leeds_united",
  "liverpool",
  "manchester_city",
  "manchester_united",
  "newcastle_united",
  "nottingham_forest",
  "sunderland",
  "tottenham_hotspur",
  "west_ham_united",
  "wolves"
] as const;

export const TEAM_CLASS_SHORT_NAMES = {
  arsenal: "ARS",
  aston_villa: "AVL",
  bournemouth: "BOU",
  brentford: "BRE",
  brighton: "BHA",
  burnley: "BUR",
  chelsea: "CHE",
  crystal_palace: "CP",
  everton: "EVE",
  fulham: "FUL",
  leeds_united: "LEE",
  liverpool: "LIV",
  manchester_city: "MC",
  manchester_united: "MU",
  newcastle_united: "NEW",
  nottingham_forest: "NF",
  sunderland: "SUN",
  tottenham_hotspur: "TOT",
  west_ham_united: "WHU",
  wolves: "WOL",
 } as const;

 export const TEAM_NAMES = [
  "Arsenal",
  "Aston Villa",
  "Bournemouth",
  "Brentford",
  "Brighton",
  "Burnley",
  "Chelsea",
  "Crystal Palace",
  "Everton",
  "Fulham",
  "Leeds United",
  "Liverpool",
  "Manchester City",
  "Manchester United",
  "Newcastle United",
  "Nottingham Forest",
  "Sunderland",
  "Tottenham Hotspur",
  "West Ham United",
  "Wolves"
] as const;
