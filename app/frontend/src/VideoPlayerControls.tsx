import { Button, Flex, IconButton, Text } from "@chakra-ui/react";
import { useEffect, useState, type RefObject } from "react";
import { formatTime } from "./utils";

interface VideoPlayerControlsParams {
  videoRef: RefObject<HTMLVideoElement | null>;
  containerRef: RefObject<HTMLDivElement | null>;
  hasVideo: boolean;
  isFullscreen: boolean;
  isAgentOpen: boolean;
  isAgentAvailable: boolean;
  onToggleAgent: () => void;
  isSetupOpen: boolean;
  onToggleSetup: () => void;
  isModelsOpen: boolean;
  onToggleModels: () => void;
  modelsReady: boolean;
  isModelsChecking: boolean;
  isModelsExporting: boolean;
}

export const VideoPlayerControls = ({
  videoRef,
  containerRef,
  hasVideo,
  isFullscreen,
  isAgentOpen,
  isAgentAvailable,
  onToggleAgent,
  isSetupOpen,
  onToggleSetup,
  isModelsOpen,
  onToggleModels,
  modelsReady,
  isModelsChecking,
  isModelsExporting,
}: VideoPlayerControlsParams) => {
  const [isPlaying, setIsPlaying] = useState(false);
  const [currentTime, setCurrentTime] = useState(0);
  const [duration, setDuration] = useState(0);

  useEffect(() => {
    const video = videoRef.current;

    if (!video) return;

    const handleLoadedMetadata = () => {
      setDuration(video.duration);
    };

    const handleTimeUpdate = () => {
      setCurrentTime(video.currentTime);
    };

    const handlePlay = () => {
      setIsPlaying(true);
    };

    const handlePause = () => {
      setIsPlaying(false);
    };

    const handleEmptied = () => {
      setIsPlaying(false);
      setCurrentTime(0);
      setDuration(0);
    };

    video.addEventListener("loadedmetadata", handleLoadedMetadata);
    video.addEventListener("timeupdate", handleTimeUpdate);
    video.addEventListener("play", handlePlay);
    video.addEventListener("pause", handlePause);
    video.addEventListener("emptied", handleEmptied);

    return () => {
      video.removeEventListener("loadedmetadata", handleLoadedMetadata);
      video.removeEventListener("timeupdate", handleTimeUpdate);
      video.removeEventListener("play", handlePlay);
      video.removeEventListener("pause", handlePause);
      video.removeEventListener("emptied", handleEmptied);
    };
  }, [videoRef]);

  const togglePlay = async () => {
    const video = videoRef.current;    
    if (!video) return;

    if (video.paused) {
      await video.play();
    } else {
      video.pause();
    }
  };

  const handleSeek = (e: React.ChangeEvent<HTMLInputElement>) => {
    const video = videoRef.current;
    if (!video) return;

    const time = Number(e.target.value);

    video.currentTime = time;
    setCurrentTime(time);
  };

  const handleProgressKeyDown = (e: React.KeyboardEvent<HTMLInputElement>) => {
    const video = videoRef.current;

    if (!video ||e.code !== "Space") {
      return;
    }

    e.preventDefault();

    if(video.paused) {
      video.play();
    }
    else {
      video.pause()
    }
  };

  const toggleFullscreen = async () => {
    const container = containerRef.current;
    if (!container) return;

    if (document.fullscreenElement) {
      await document.exitFullscreen();
    } else {
      await container.requestFullscreen();
    }
  };

  return (
    <Flex
      alignItems="center"
      gap={2}
      padding={2}
      background="black"
    >
      <IconButton
        onClick={togglePlay}
        size="sm"
        disabled={!hasVideo}
      >
        {isPlaying ? "Pause" : "Play"}
      </IconButton>

      <input
        type="range"
        min={0}
        max={duration || 0}
        step={0.01}
        value={currentTime}
        onChange={handleSeek}
        onKeyDown={handleProgressKeyDown}
        disabled={!hasVideo}
        style={{ flex: 1 }}
      />

      <Text
        color="white"
        fontSize="sm"
        minWidth="90px"
        textAlign="center"
      >
        {formatTime(currentTime)} / {formatTime(duration)}
      </Text>

      <Button
        onClick={onToggleSetup}
        size="sm"
        colorPalette={isSetupOpen ? "blue" : undefined}
        aria-pressed={isSetupOpen}
        disabled={isModelsChecking || !modelsReady || isModelsExporting}
        title={
          isModelsChecking
            ? "Checking models..."
            : !modelsReady
              ? "Ensure models before selecting a video"
              : isModelsExporting
                ? "Wait for model export to finish before selecting a video"
                : undefined
        }
      >
        Video
      </Button>

      <Button
        onClick={onToggleModels}
        size="sm"
        colorPalette={isModelsChecking ? undefined : !modelsReady ? "orange" : isModelsOpen ? "blue" : undefined}
        aria-pressed={isModelsOpen}
        disabled={isModelsChecking}
        title={isModelsChecking ? "Checking models..." : undefined}
      >
        Models
      </Button>

      <Button
        onClick={onToggleAgent}
        size="sm"
        colorPalette={isAgentOpen ? "blue" : undefined}
        aria-pressed={isAgentOpen}
        disabled={isModelsChecking || !hasVideo || !isAgentAvailable}
        title={isModelsChecking ? "Checking models..." : !isAgentAvailable ? "Agent is unavailable" : undefined}
      >
        Agent
      </Button>

      <Button
        onClick={toggleFullscreen}
        size="sm"
      >
        {isFullscreen ? "Exit fullscreen" : "Fullscreen"}
      </Button>
    </Flex>
  );
}
