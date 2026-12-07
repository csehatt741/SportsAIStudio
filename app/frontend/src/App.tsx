import { Flex } from "@chakra-ui/react"
import { useCallback, useState } from "react";
import { Controls } from "./Controls";
import { VideoPlayer } from "./VideoPlayer";
import type { Video } from "./types";

function App() {
  const [video, setVideo] = useState<Video | null>(null)
  const [previousVideo, setPreviousVideo] = useState<Video | null>(null)
  const [isSetupOpen, setIsSetupOpen] = useState(true)

  // Close the setup popup when playback starts, reopen it when playback stops
  if (video !== previousVideo) {
    setPreviousVideo(video)
    setIsSetupOpen(!video)
  }

  const handleVideoStarted = useCallback((video: Video | null) => {
    setVideo(video)
  }, []);

  return (
    <Flex
      direction="column"
      justifyContent="center"
      alignItems="center"
      height="100vh"
      gap="2"
    >
      <VideoPlayer
        video={video}
        isSetupOpen={isSetupOpen}
        onSetupOpenChange={setIsSetupOpen}
        setup={<Controls onVideoStarted={handleVideoStarted} />}
      />
    </Flex>
  )
}

export default App
