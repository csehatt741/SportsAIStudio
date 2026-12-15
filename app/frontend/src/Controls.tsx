import { Flex } from "@chakra-ui/react"
import { VideoControl } from "./VideoControl"
import { PlaybackModeControl } from "./PlaybackModeControl"
import { useCallback, useState } from "react";
import type { Video } from "./types";

interface ControlsParams {
  onVideoStarted: (video: Video | null) => void;
  onAnalysisStateChange: (isAnalysing: boolean) => void;
  modelsReady: boolean;
  modelsReadyCount: number;
  modelsTotalCount: number;
  isModelsDownloading: boolean;
  isModelsExporting: boolean;
  onOpenModels: () => void;
}

export const Controls = ({
  onVideoStarted,
  onAnalysisStateChange,
  modelsReady,
  modelsReadyCount,
  modelsTotalCount,
  isModelsDownloading,
  isModelsExporting,
  onOpenModels,
}: ControlsParams) => {
  const [video, setVideo] = useState<Video | undefined>(undefined);
  const [isVideoStarted, setIsVideoStarted] = useState(false);

  const handleVideoChanged = useCallback((video: Video | undefined) => {
    setVideo(video);
  }, []);

  const handleVideoStateChanged = useCallback(
    ({ isAnalysing, isPlaying }: { isAnalysing: boolean; isPlaying: boolean }) => {
      const started = !!video && (isAnalysing || isPlaying);

      setIsVideoStarted(started);
      onAnalysisStateChange(isAnalysing);
      onVideoStarted(!!video && isPlaying ? video : null);
    },
    [video, onAnalysisStateChange, onVideoStarted],
  );

  return (
    <Flex
        direction="column"
        width="100%"
        gap="4"
      >
        <VideoControl isVideoStarted={isVideoStarted} onVideoChanged={handleVideoChanged} />
        <PlaybackModeControl
          video={video}
          modelsReady={modelsReady}
          modelsReadyCount={modelsReadyCount}
          modelsTotalCount={modelsTotalCount}
          isModelsDownloading={isModelsDownloading}
          isModelsExporting={isModelsExporting}
          onOpenModels={onOpenModels}
          onVideoStateChanged={handleVideoStateChanged}
        />
      </Flex>
  )
}
