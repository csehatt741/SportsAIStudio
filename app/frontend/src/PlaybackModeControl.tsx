import { Box, Button, Flex, RadioGroup, Text } from "@chakra-ui/react";
import { useEffect, useState } from "react";
import { apiUrl } from "./api";
import type { Video } from "./types";

interface PlaybackModeControlParams {
  video: Video | undefined;
  modelsReady: boolean;
  modelsReadyCount: number;
  modelsTotalCount: number;
  isModelsDownloading: boolean;
  isModelsExporting: boolean;
  onOpenModels: () => void;
  onVideoStateChanged: (params: { isAnalysing: boolean, isPlaying: boolean }) => void;
}

export const PlaybackModeControl = ({
  video,
  modelsReady,
  modelsReadyCount,
  modelsTotalCount,
  isModelsDownloading,
  isModelsExporting,
  onOpenModels,
  onVideoStateChanged,
}: PlaybackModeControlParams) => {
  const [mode, setMode] = useState("realtime");
  const [isAnalysing, setIsAnalysing] = useState(false);
  const [isPlaying, setIsPlaying] = useState(false);
  const [analysisError, setAnalysisError] = useState<string | null>(null);

  const requiresModels = mode === "analyse" || mode === "realtime";
  const isAnalysisBlocked =
    !isAnalysing && !isPlaying && requiresModels && (!modelsReady || isModelsExporting);

  const handleStartStop = async () => {
    if (!video) {
      return;
    }

    setAnalysisError(null);

    if (isAnalysing) {
      await stopVideoAnalysis();
    }
    else if (isPlaying) {
      stopPlayingVideo();
    }
    else {
      if (mode === "analyse") {
        await analyseVideo({ isAdaptive: false });
      }
      else if (mode === "play") {
        await playVideo();
      }
      else if (mode === "realtime") {
        const started = await analyseVideo({ isAdaptive: true });
        if (started) {
          await playVideo();
        }
      }
    }
  }

  const analyseVideo = async ({ isAdaptive }: { isAdaptive: boolean }): Promise<boolean> => {
    if (!video) {
      return false;
    }

    const url = apiUrl("/video/analyse", isAdaptive ? { adaptive: true } : undefined);

    const response = await fetch(url, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          is_file: video.isFile,
          url: video.url,
          file_name: video.fileName,
          home_team: video.homeTeam,
          away_team: video.awayTeam,
        }),
      });

    if (response.ok) {
      console.log("Analysing video started successfully");

      setIsAnalysing(true);
      return true;
    }

    let detail = "Failed to start video analysis";
    try {
      const body = await response.json();
      if (body && typeof body.detail === "string" && body.detail.trim()) {
        detail = body.detail;
      }
    } catch {
      // Ignore non-JSON error body
    }
    console.error(detail);
    setAnalysisError(detail);
    return false;
  }

  const playVideo = async () => {
    if (!video) {
      return
    }

    setIsPlaying(true);

    console.log("Playing video started");
  }

  const stopVideoAnalysis = async () => {
    const response = await fetch(apiUrl("/video/analysis/stop"), {
        method: "POST",
      });

    if(response.ok) {
      console.log("Video analysis stopped successfully");

      setIsAnalysing(false);
    } else {
      console.error("Failed to stop video analysis");
    }
  }

  const stopPlayingVideo = () => {
    setIsPlaying(false);
  }

  useEffect(() => {
    onVideoStateChanged({isAnalysing, isPlaying})
  }, [isAnalysing, isPlaying, onVideoStateChanged]);

  const modes = [
    { label: "Realtime", value: "realtime" },
    { label: "Play", value: "play" },
    { label: "Analyse", value: "analyse" },
  ]

  return (
    <Flex direction="column" gap="2">
      <RadioGroup.Root
        defaultValue={mode}
        variant="outline"
        size="sm"
        display="flex"
        flexDirection="column"
        gap="2"
        disabled={!video || isAnalysing || isPlaying}
        onValueChange={(details) => {
          if (details.value) {
            setMode(details.value);
            setAnalysisError(null);
          }
        }}
      >
        {modes.map((mode) => (
          <RadioGroup.Item key={mode.value} value={mode.value}>
            <RadioGroup.ItemHiddenInput />
            <RadioGroup.ItemIndicator />
            <RadioGroup.ItemText>{mode.label}</RadioGroup.ItemText>
          </RadioGroup.Item>
        ))}
      </RadioGroup.Root>
      {isAnalysisBlocked && (
        <Flex
          align="center"
          justify="space-between"
          gap="2"
          px="3"
          py="2"
          rounded="md"
          bg="orange.subtle"
          borderWidth="1px"
          borderColor="orange.emphasized"
          color="orange.fg"
          fontSize="xs"
        >
          <Text>
            {isModelsExporting
              ? "Models are being exported to TensorRT. Video analysis will be available once complete."
              : isModelsDownloading
                ? "Models are downloading. Video analysis will be available once complete."
                : modelsTotalCount > 0
                  ? `Models are not ready (${modelsReadyCount}/${modelsTotalCount}). Download required models to start analysis.`
                  : "Checking model availability..."}
          </Text>
          <Button size="xs" colorPalette="orange" variant="solid" flexShrink={0} onClick={onOpenModels}>
            Manage Models
          </Button>
        </Flex>
      )}
      {analysisError && (
        <Box
          px="3"
          py="2"
          rounded="md"
          bg="red.subtle"
          borderWidth="1px"
          borderColor="red.emphasized"
          color="red.fg"
          fontSize="xs"
        >
          {analysisError}
        </Box>
      )}
      <Flex direction="row" align="center" gap="2">
        <Button
          colorPalette="green"
          onClick={handleStartStop}
          disabled={!video || isAnalysisBlocked}
        >
          {isAnalysing ? "Stop" : isPlaying ? "Stop" : "Start"}
        </Button>
      </Flex>
    </Flex>
  );
}