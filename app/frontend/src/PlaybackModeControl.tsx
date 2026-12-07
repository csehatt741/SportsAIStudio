import { Button, Flex, RadioGroup } from "@chakra-ui/react";
import { useEffect, useState } from "react";
import type { Video } from "./types";

interface PlaybackModeControlParams {
  video: Video | undefined;
  onVideoStateChanged: (params: { isAnalysing: boolean, isPlaying: boolean }) => void;
}

export const PlaybackModeControl = ({ video, onVideoStateChanged }: PlaybackModeControlParams) => {
  const [mode, setMode] = useState("realtime");
  const [isAnalysing, setIsAnalysing] = useState(false);
  const [isPlaying, setIsPlaying] = useState(false);

  const handleStartStop = async () => {
    if (!video) {
      return;
    }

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
        await analyseVideo({ isAdaptive: true });
        await playVideo();
      }
    }
  }

  const analyseVideo = async ({ isAdaptive }: { isAdaptive: boolean }) => {
    if (!video) {
      return
    }

    const url = new URL("http://localhost:8000/video/analyse");

    if (isAdaptive) {
      url.searchParams.set("adaptive", "true");
    }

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

    if(response.ok) {
      console.log("Analysing video started successfully");

      setIsAnalysing(true);
    } else {
      console.error("Failed to analyse video");
    }
  }

  const playVideo = async () => {
    if (!video) {
      return
    }

    setIsPlaying(true);

    console.log("Playing video started");
  }

  const stopVideoAnalysis = async () => {
    const response = await fetch("http://localhost:8000/video/analysis/stop", {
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
            setMode(details.value)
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
      <Flex direction="row" align="center" gap="2">
        <Button colorPalette="green" onClick={handleStartStop} disabled={!video} >
          {isAnalysing ? "Stop" : isPlaying ? "Stop" : "Start"}
        </Button>
      </Flex>
    </Flex>
  );
}