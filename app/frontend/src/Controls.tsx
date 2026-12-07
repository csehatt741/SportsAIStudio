import { Flex } from "@chakra-ui/react"
import { VideoControl } from "./VideoControl"
import { PlaybackModeControl } from "./PlaybackModeControl"
import { useCallback, useState } from "react";
import type { Video } from "./types";

interface ControlsParams {
  onVideoStarted: (video: Video | null) => void;
}

export const Controls = ({ onVideoStarted } : ControlsParams) => {
  const [video, setVideo] = useState<Video | undefined>(undefined);
  const [isVideoStarted, setIsVideoStarted] = useState(false);

  const handleVideoChanged = useCallback((video: Video | undefined) => {
    setVideo(video);
  }, []);

  const handleVideoStateChanged = ({isAnalysing, isPlaying}: {isAnalysing: boolean, isPlaying: boolean}) => {
    const isVideoStarted = !!video && (isAnalysing || isPlaying);

    setIsVideoStarted(isVideoStarted);
    onVideoStarted(!!video && isPlaying ? video : null);
  }

  return (
    <Flex
        direction="column"
        width="100%"
        gap="4"
      >
        <VideoControl isVideoStarted={isVideoStarted} onVideoChanged={handleVideoChanged} />
        <PlaybackModeControl video={video} onVideoStateChanged={handleVideoStateChanged} />
      </Flex>
  )
}
