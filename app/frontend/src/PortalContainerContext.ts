import { createContext, type RefObject } from "react";

// Element that popovers are portalled into; undefined means the document body.
// Portalling into the video player keeps popovers visible when the player is fullscreen.
export const PortalContainerContext = createContext<RefObject<HTMLElement | null> | undefined>(undefined);
