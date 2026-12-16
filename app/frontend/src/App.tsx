import { Flex } from "@chakra-ui/react"
import { useCallback, useState } from "react";
import { Controls } from "./Controls";
import { ModelsPopup } from "./ModelsPopup";
import { VideoPlayer } from "./VideoPlayer";
import { useModels } from "./useModels";
import type { Video } from "./types";

function App() {
  const [video, setVideo] = useState<Video | null>(null)
  const [previousVideo, setPreviousVideo] = useState<Video | null>(null)
  const [isSetupOpen, setIsSetupOpen] = useState(false)
  const [isModelsOpen, setIsModelsOpen] = useState(false)
  const [isAnalysing, setIsAnalysing] = useState(false)

  const {
    modelsState,
    modelsReady,
    readyCount,
    totalCount,
    isBusy: isModelsBusy,
    isExporting: isModelsExporting,
    requestError: modelsRequestError,
    checkModels,
    ensureModels,
    cancelDownload,
    exportTensorRt,
    cancelTensorRtExport,
    setModelTensorRtFp16,
    setModelRuntime,
    deleteTensorRtEngine,
  } = useModels();

  // Close the setup popup when playback starts, reopen it when playback stops
  if (video !== previousVideo) {
    setPreviousVideo(video)
    setIsSetupOpen(!video && modelsReady && !isModelsExporting)
  }

  const handleVideoStarted = useCallback((video: Video | null) => {
    setVideo(video)
  }, []);

  const isModelsChecking = modelsState === null || modelsState.checking;

  const handleSetupOpenChange = useCallback((isOpen: boolean) => {
    if (isOpen && (isModelsChecking || !modelsReady || isModelsExporting)) {
      return;
    }
    setIsSetupOpen(isOpen);
    if (isOpen) {
      setIsModelsOpen(false);
    }
  }, [isModelsChecking, modelsReady, isModelsExporting]);

  const handleModelsOpenChange = useCallback((isOpen: boolean) => {
    if (isOpen && isModelsChecking) {
      return;
    }
    setIsModelsOpen(isOpen);
    if (isOpen) {
      setIsSetupOpen(false);
    }
  }, [isModelsChecking]);

  const handleOpenModels = useCallback(() => {
    handleModelsOpenChange(true);
  }, [handleModelsOpenChange]);

  const isModelsDownloading = Boolean(modelsState?.downloading);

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
        onSetupOpenChange={handleSetupOpenChange}
        isModelsOpen={isModelsOpen}
        onModelsOpenChange={handleModelsOpenChange}
        modelsReady={modelsReady}
        isModelsChecking={isModelsChecking}
        isModelsExporting={isModelsExporting}
        setup={
          <Controls
            onVideoStarted={handleVideoStarted}
            onAnalysisStateChange={setIsAnalysing}
            modelsReady={modelsReady}
            modelsReadyCount={readyCount}
            modelsTotalCount={totalCount}
            isModelsDownloading={isModelsDownloading}
            isModelsExporting={isModelsExporting}
            onOpenModels={handleOpenModels}
          />
        }
        modelsPopup={
          <ModelsPopup
            isOpen={isModelsOpen}
            onClose={() => handleModelsOpenChange(false)}
            modelsState={modelsState}
            isBusy={isModelsBusy}
            isAnalysing={isAnalysing}
            requestError={modelsRequestError}
            onCheckModels={() => void checkModels(true)}
            onEnsureModels={() => void ensureModels()}
            onCancelDownload={() => void cancelDownload()}
            onExportTensorRt={(modelTypes) => void exportTensorRt(modelTypes)}
            onCancelTensorRtExport={() => void cancelTensorRtExport()}
            onSetModelTensorRtFp16={(modelType, fp16) => void setModelTensorRtFp16(modelType, fp16)}
            onSetModelRuntime={(modelType, runtime) => void setModelRuntime(modelType, runtime)}
            onDeleteTensorRtEngine={(modelType) => void deleteTensorRtEngine(modelType)}
          />
        }
      />
    </Flex>
  )
}

export default App
