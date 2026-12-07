import { CloseButton, Flex, Heading } from "@chakra-ui/react";
import { useRef, type ReactNode } from "react";
import { PortalContainerContext } from "./PortalContainerContext";

interface VideoSetupPopupParams {
  isOpen: boolean;
  onClose: () => void;
  children: ReactNode;
}

export const VideoSetupPopup = ({ isOpen, onClose, children }: VideoSetupPopupParams) => {
  const overlayRef = useRef<HTMLDivElement>(null);

  return (
    // Hidden rather than unmounted, so the controls keep their selection and playback state
    <Flex
      ref={overlayRef}
      display={isOpen ? "flex" : "none"}
      position="absolute"
      inset={0}
      zIndex={3}
      alignItems="center"
      justifyContent="center"
      padding={4}
      background="blackAlpha.600"
      onClick={(e) => {
        if (e.target === e.currentTarget) {
          onClose();
        }
      }}
    >
      <Flex
        role="dialog"
        aria-label="Video setup"
        direction="column"
        gap={4}
        width="520px"
        maxWidth="100%"
        padding={4}
        borderRadius="lg"
        background="bg.panel"
        boxShadow="lg"
        textAlign="left"
      >
        <Flex alignItems="center" justifyContent="space-between">
          <Heading size="md">Video setup</Heading>
          <CloseButton size="sm" aria-label="Close video setup" onClick={onClose} />
        </Flex>
        {/* Popovers opened from the setup are layered above the whole panel */}
        <PortalContainerContext.Provider value={overlayRef}>
          {children}
        </PortalContainerContext.Provider>
      </Flex>
    </Flex>
  );
}
