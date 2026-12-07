import { IconButton, Input, InputGroup, Popover, Portal, Text } from "@chakra-ui/react";
import { VideoFormatsTable } from "./VideoFormatsTable";
import { useContext, useRef, useState } from "react";
import type { VideoFormat } from "./types";
import { PortalContainerContext } from "./PortalContainerContext";

interface VideoFormatControlParams {
  url: string | undefined;
  selectedFormat: VideoFormat | undefined;
  onSelectedFormatChanged: (format: VideoFormat |undefined) => void;
}

export const YoutubeVideoFormatControl = ({url, selectedFormat, onSelectedFormatChanged}: VideoFormatControlParams) => {
  const [isLoadingFormats, setIsLoadingFormats] = useState(false);
  const [isLoadingFormatsFailed, setIsLoadingFormatsFailed] = useState(false);
  const [availableFormats, setAvailableFormats] = useState<VideoFormat[] | undefined>(undefined);
  const selectFormatBodyRef = useRef<HTMLDivElement>(null);
  const portalContainerRef = useContext(PortalContainerContext);

  const handleSelectFormatOpened = async () => {
    if(availableFormats || !url) return;

    setIsLoadingFormats(true);
    setIsLoadingFormatsFailed(false);

    const response = await fetch(`http://localhost:8000/video/formats?url=${encodeURIComponent(url)}`, {
        method: "GET",
        headers: { "Content-Type": "application/json" }
      });

    if(response.ok) {
      setIsLoadingFormats(false);
      setIsLoadingFormatsFailed(false);

      const formats = await response.json() as VideoFormat[];
      setAvailableFormats(formats);
    }
    else {
      setIsLoadingFormats(false);
      setIsLoadingFormatsFailed(true);
    }
  }

  const selectFormat = (
    <Popover.Root onOpenChange={async (isOpen) => isOpen.open ? await handleSelectFormatOpened() : null}>
      <Popover.Trigger asChild>
        <IconButton aria-label="Select format" variant="surface" size="xs" disabled={!url}>...</IconButton>
      </Popover.Trigger>
      {/* Portalled out of the input group, which would otherwise layer the controls below over the popover */}
      <Portal container={portalContainerRef}>
        <Popover.Positioner>
          <Popover.Content width="full">
            <Popover.Arrow />
            <Popover.Body ref={selectFormatBodyRef}>
              <Popover.Title textAlign="center" fontWeight="medium" hidden={!availableFormats}>Select format</Popover.Title>
              <Text textAlign="center" hidden={!isLoadingFormats}>Loading formats...</Text>
              <Text color="red" hidden={!isLoadingFormatsFailed}>Failed to fetch formats</Text>
              <VideoFormatsTable
                availableFormats={availableFormats}
                selectedFormat={selectedFormat}
                selectedFormatChanged={onSelectedFormatChanged}
              />
            </Popover.Body>
          </Popover.Content>
        </Popover.Positioner>
      </Portal>
    </Popover.Root>
  );

  return (
    <InputGroup endElement={selectFormat} >
      <Input type="text" placeholder="Select format" value={selectedFormat ? selectedFormat.id + ' ' + selectedFormat.note : ""} disabled />
    </InputGroup>
  )
};
