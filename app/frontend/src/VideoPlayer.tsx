import { Box, Flex } from "@chakra-ui/react";
import { useCallback, useEffect, useRef, useState, type ReactNode } from "react";
import { TEAM_CLASS_NAMES, TEAM_CLASS_SHORT_NAMES, type Video, type VideoClip } from "./types";
import { z } from "zod";
import { VideoPlayerControls } from "./VideoPlayerControls";
import { AgentChat } from "./AgentChat";
import { VideoSetupPopup } from "./VideoSetupPopup";
import { PlayerDetails } from "./PlayerDetails";
import { apiUrl } from "./api";

const zCapabilitiesResponse = z.object({
  agent: z.boolean(),
});

const zDetection = z.object({
  i: z.number(),
  tc: z.number().nullable(),
  tcf: z.number().nullable(),
  tmc: z.number().nullable(),
  tmcf: z.number().nullable(),
  pjn: z.number().nullable(),
  pjncf: z.number().nullable(),
  pi: z.number().nullable(),
  pn: z.string().nullable(),
  b: z.array(z.number()),
}).transform(d => ({
  id: d.i,
  type_cls: d.tc,
  type_conf: d.tcf,
  team_cls: d.tmc,
  team_conf: d.tmcf,
  player_jersey_num: d.pjn,
  player_jersey_conf: d.pjncf,
  player_id: d.pi,
  player_name: d.pn,
  bbox: d.b,
}));

const zFrameInfo = z.object({
  i: z.number(),
  t: z.number(),
  sc: z.number().nullable(),
  scf: z.number().nullable(),
  rc: z.number(),
  rcf: z.number(),
  esc: z.number(),
  escf: z.number(),
  d: z.array(zDetection),
}).transform(f => ({
  id: f.i,
  timestamp: f.t,
  scene_cls: f.sc,
  scene_conf: f.scf,
  replay_cls: f.rc,
  replay_conf: f.rcf,
  scoring_cls: f.esc,
  scoring_conf: f.escf,
  detections: f.d,
}));

const zFramesPageInfo = z.object({
  f: z.array(zFrameInfo),
  n: z.string().nullable(),
}).transform(p => ({
  frames: p.f,
  next_cursor: p.n,
}));

type Detection = z.infer<typeof zDetection>;
type FrameInfo = z.infer<typeof zFrameInfo>;
type FramesPageInfo = z.infer<typeof zFramesPageInfo>;

interface VideoPlayerParams {
  video: Video | null;
  isSetupOpen: boolean;
  onSetupOpenChange: (isOpen: boolean) => void;
  isModelsOpen: boolean;
  onModelsOpenChange: (isOpen: boolean) => void;
  modelsReady: boolean;
  isModelsChecking: boolean;
  isModelsExporting: boolean;
  setup: ReactNode;
  modelsPopup: ReactNode;
}

// Size of the player until a video's metadata is loaded
const EMPTY_PLAYER_SIZE = { Width: 1280, Height: 720 };

const PRELOAD_DETECTIONS_INTERVALL_SECONDS = 10
const FRAME_DIFF_THRESHOLD = 0.05;

const PLAYER_CLASS_TYPE = 0;
const REFEREE_CLASS_TYPE = 1;
const OTHER_CLASS_TYPE = 2;
const UNCLASSIFIED_CLASS_NAME = "unclassified"
const SCENE_CLASS_NAMES = [ "wide", "close", "other"] as const;
const PERSON_CLASS_NAMES = [ "player", "referee", "other"] as const;

const PERSON_CLASS_BACKGROUND_COLORS = {
  player: "#00ff00",
  referee: "#000000",
  other: "#0000ff",
  unclassified: "#808080"
} as const;

const PERSON_CLASS_FOREGROUND_COLORS = {
  player: "#000000",
  referee: "#ffffff",
  other: "#00ff00",
  unclassified: "#000000"
} as const;

const TEAM_CLASS_BACKGROUND_COLORS = {
  arsenal: "#EF0107",
  aston_villa: "#95BFE5",
  bournemouth: "#DA291C",
  brentford: "#E30613",
  brighton: "#0057B8",
  burnley: "#6C1D45",
  chelsea: "#034694",
  crystal_palace: "#1B458F",
  everton: "#003399",
  fulham: "#000000",
  leeds_united: "#FFCD00",
  liverpool: "#C8102E",
  manchester_city: "#6CABDD",
  manchester_united: "#DA291C",
  newcastle_united: "#000000",
  nottingham_forest: "#DD0000",
  sunderland: "#EB172B",
  tottenham_hotspur: "#132257",
  west_ham_united: "#7A263A",
  wolves: "#FDB913",
  unclassified: "#808080"
} as const;

const TEAM_CLASS_FOREGROUND_COLORS = {
  arsenal: "#FFFFFF",
  aston_villa: "#000000",
  bournemouth: "#FFFFFF",
  brentford: "#FFFFFF",
  brighton: "#FFFFFF",
  burnley: "#FFFFFF",
  chelsea: "#FFFFFF",
  crystal_palace: "#FFFFFF",
  everton: "#FFFFFF",
  fulham: "#FFFFFF",
  leeds_united: "#000000",
  liverpool: "#FFFFFF",
  manchester_city: "#000000",
  manchester_united: "#FFFFFF",
  newcastle_united: "#FFFFFF",
  nottingham_forest: "#FFFFFF",
  sunderland: "#FFFFFF",
  tottenham_hotspur: "#FFFFFF",
  west_ham_united: "#FFFFFF",
  wolves: "#000000",
  unclassified: "#FFFFFF",
} as const;

const SHOW_DEVELOPER_INFO = ["1", "true"].includes(
  import.meta.env.VITE_SHOW_DEVELOPER_INFO?.toLowerCase()
);

export const VideoPlayer = ({
  video,
  isSetupOpen,
  onSetupOpenChange,
  isModelsOpen,
  onModelsOpenChange,
  modelsReady,
  isModelsChecking,
  isModelsExporting,
  setup,
  modelsPopup,
}: VideoPlayerParams) => {
  const containerRef = useRef<HTMLDivElement>(null);
  const videoRef = useRef<HTMLVideoElement>(null);
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const frameBufferRef = useRef<Array<FrameInfo>>([]);
  const loadingDetectionsRef = useRef(false);
  const loadNextRef = useRef<number>(null);
  const cursorRef = useRef<string>(null);
  const mouseRef = useRef({ x: 0, y: 0, isDown: false });
  const currentFrameRef = useRef<FrameInfo>(undefined);
  const previousFrameRef = useRef<FrameInfo>(undefined);
  const selectedPersonIdRef = useRef<number>(null);
  // Mirrors selectedPlayerId, so the drawing code only updates the state when the player changes
  const selectedPlayerIdRef = useRef<number>(null);
  // Clips left to play on behalf of the agent; the first one is playing
  const clipQueueRef = useRef<VideoClip[]>([]);
  const isClipSeekRef = useRef(false);

  const [videoSize, setVideoSize] = useState({ Width: 0, Height: 0 });
  const [isAgentOpen, setIsAgentOpen] = useState(false);
  const [isAgentAvailable, setIsAgentAvailable] = useState(false);
  const [isFullscreen, setIsFullscreen] = useState(false);
  const [selectedPlayerId, setSelectedPlayerId] = useState<number | null>(null);
  const [selectionVideo, setSelectionVideo] = useState(video);

  // A selection belongs to the video it was made in
  if (selectionVideo !== video) {
    setSelectionVideo(video);
    setSelectedPlayerId(null);
  }

  const updateSelectedPlayerId = useCallback((playerId: number | null) => {
    if (selectedPlayerIdRef.current !== playerId) {
      selectedPlayerIdRef.current = playerId;
      setSelectedPlayerId(playerId);
    }
  }, []);

  useEffect(() => {
    const handleFullscreenChange = () => {
      setIsFullscreen(document.fullscreenElement === containerRef.current);
    };

    document.addEventListener("fullscreenchange", handleFullscreenChange);

    return () => {
      document.removeEventListener("fullscreenchange", handleFullscreenChange);
    };
  }, []);

  useEffect(() => {
    const loadCapabilities = async () => {
      const response = await fetch(apiUrl("/capabilities"));

      if (!response.ok) return;

      const capabilities = zCapabilitiesResponse.parse(await response.json());

      setIsAgentAvailable(capabilities.agent);

      if (!capabilities.agent) {
        setIsAgentOpen(false);
      }
    };

    loadCapabilities();
  }, []);

  const toggleAgent = useCallback(() => setIsAgentOpen(isOpen => !isOpen), []);
  const toggleSetup = useCallback(() => onSetupOpenChange(!isSetupOpen), [isSetupOpen, onSetupOpenChange]);
  const closeSetup = useCallback(() => onSetupOpenChange(false), [onSetupOpenChange]);
  const toggleModels = useCallback(() => onModelsOpenChange(!isModelsOpen), [isModelsOpen, onModelsOpenChange]);

  const playerSize = video && videoSize.Width && videoSize.Height ? videoSize : EMPTY_PLAYER_SIZE;

  const clearCanvas = useCallback(
    () => {
      const canvas = canvasRef.current;

      if (!canvas) return;

      const ctx = canvas.getContext("2d");

      if (ctx) {
        ctx.clearRect(0, 0, canvas.width, canvas.height);
      }
    },
    []
  );

  const calculateInterpolationFactor = useCallback(
    (
      currentFrame: FrameInfo,
      previousFrame: FrameInfo | undefined,
      mediaTime: number,
    ): number => {
      if (!previousFrame || previousFrame.timestamp == currentFrame.timestamp) {
        return 0;
      }

      const interpolationFactor =
        (mediaTime - previousFrame.timestamp) /
        (currentFrame.timestamp - previousFrame.timestamp);
      
      return interpolationFactor;
    },
    []
  );

  const interpolateBbox = useCallback(
    (
      current: Detection,
      previous: Detection | undefined,
      interpolationFactor: number,
    ): number[] => {
      const [x1, y1, x2, y2] = current.bbox;

      if (!previous) {
        return [x1, y1, x2, y2];
      }

      const [px1, py1, px2, py2] = previous.bbox;

      return [
        px1 + (x1 - px1) * interpolationFactor,
        py1 + (y1 - py1) * interpolationFactor,
        px2 + (x2 - px2) * interpolationFactor,
        py2 + (y2 - py2) * interpolationFactor,
      ];
    },
    []
  );

  const isPointInsideBBox = useCallback(
    (
      x: number,
      y: number,
      bbox: number[],
    ) => {
      const [x1, y1, x2, y2] = bbox;

      return (
        x >= x1 &&
        x <= x2 &&
        y >= y1 &&
        y <= y2
      );
    },
    []
  );

  const drawObjectDetections = useCallback(
    (mediaTime: number, currentFrame: FrameInfo, previousFrame: FrameInfo | undefined) => {
      const canvas = canvasRef.current;
      const mouse = mouseRef.current;
      const selectedPersonId = selectedPersonIdRef.current;

      if (!canvas) return;

      const ctx = canvas.getContext("2d");
      if (!ctx) {
        console.error("Failed to get canvas context");
        return;
      }

      ctx.clearRect(0, 0, canvas.width, canvas.height);

      ctx.lineWidth = 2;
      ctx.font = "14px Arial";

      const interpolationFactor = calculateInterpolationFactor(currentFrame, previousFrame, mediaTime);

      currentFrame.detections.forEach((currentDetection) => {
        const previousDetection = previousFrame?.detections.find(d => d.id === currentDetection.id);
        const bbox = interpolateBbox(currentDetection, previousDetection, interpolationFactor);
        const [x1, y1, x2, y2] = bbox;

        const w = x2 - x1;
        const h = y2 - y1;

        // Box
        const isMouseInsideBBox = isPointInsideBBox(mouse.x, mouse.y, bbox);

        if(mouse.isDown && isMouseInsideBBox) {
          selectedPersonIdRef.current = currentDetection.id;
          // Selecting a person who is not an identified player hides the player details
          updateSelectedPlayerId(currentDetection.player_id);
        }
        else if (currentDetection.id === selectedPersonIdRef.current && currentDetection.player_id != null) {
          // The selected person may be identified as a player only in a later frame
          updateSelectedPlayerId(currentDetection.player_id);
        }

        if(SHOW_DEVELOPER_INFO ||
          (currentDetection.id && (isMouseInsideBBox || currentDetection.id === selectedPersonId)))
        {
          ctx.strokeRect(x1, y1, w, h);
        }

        // Label
        const typeClsName = currentDetection.type_cls != null ? PERSON_CLASS_NAMES[currentDetection.type_cls] : UNCLASSIFIED_CLASS_NAME;

        let personLabel: string | undefined = undefined;
        let personLabelBGColor: string | undefined = undefined;
        let personLabelFGColor: string | undefined = undefined;

        if (currentDetection.type_cls === PLAYER_CLASS_TYPE &&
            currentDetection.type_conf != null &&
            currentDetection.team_cls != null &&
            currentDetection.team_conf != null
          ) {
          const teamClsName = TEAM_CLASS_NAMES[currentDetection.team_cls];

          personLabel = currentDetection.player_jersey_num != null && currentDetection.player_name != null && currentDetection.player_jersey_conf != null ?
            SHOW_DEVELOPER_INFO ?
              `#${currentDetection.id} ${currentDetection.player_jersey_num} - ${currentDetection.player_name} (${currentDetection.player_jersey_conf.toFixed(2)}) - ${TEAM_CLASS_SHORT_NAMES[teamClsName]} (${currentDetection.team_conf.toFixed(2)})` :
              `${currentDetection.player_jersey_num} - ${currentDetection.player_name}`
            :
            SHOW_DEVELOPER_INFO ? `#${currentDetection.id} ${TEAM_CLASS_SHORT_NAMES[teamClsName]} (${currentDetection.team_conf.toFixed(2)})` : TEAM_CLASS_SHORT_NAMES[teamClsName];
          personLabelBGColor = TEAM_CLASS_BACKGROUND_COLORS[teamClsName];
          personLabelFGColor = TEAM_CLASS_FOREGROUND_COLORS[teamClsName];
        }
        else if (
          currentDetection.type_cls === REFEREE_CLASS_TYPE ||
          currentDetection.type_cls === OTHER_CLASS_TYPE && SHOW_DEVELOPER_INFO
        ) {
          personLabel = SHOW_DEVELOPER_INFO ?
            `#${currentDetection.id} ${typeClsName} (${currentDetection.type_conf !== null ? currentDetection.type_conf.toFixed(2) : ''})` :
            typeClsName;
          personLabelBGColor = PERSON_CLASS_BACKGROUND_COLORS[typeClsName];
          personLabelFGColor = PERSON_CLASS_FOREGROUND_COLORS[typeClsName];
        }

        if (personLabel != undefined && personLabelBGColor != undefined && personLabelFGColor != undefined) {
          const textWidth = ctx.measureText(personLabel).width;
          const textHeight = 16;

          ctx.fillStyle = personLabelBGColor;
          ctx.fillRect(x1, y1 - textHeight, textWidth + 4, textHeight);

          ctx.fillStyle = personLabelFGColor;
          ctx.fillText(personLabel, x1 + 2, y1 - 4);
        }
      });

      if(SHOW_DEVELOPER_INFO) {
        // Scene
        const sceneClsName = currentFrame.scene_cls != null ? SCENE_CLASS_NAMES[currentFrame.scene_cls] : UNCLASSIFIED_CLASS_NAME;
        const sceneLabel = `${sceneClsName} ${currentFrame.scene_conf ? `(${currentFrame.scene_conf.toFixed(2)})` : ''}`;

        ctx.font = "20px Arial";
        ctx.fillStyle = "#0f0";

        ctx.fillText(sceneLabel, 0, 20);
        ctx.fillText(`Media time: ${mediaTime.toFixed(1)}`, 0, 40);
        ctx.fillText(`Detection time: ${currentFrame.timestamp.toFixed(1)}`, 0, 60);

        if (currentFrame.replay_cls) {
          ctx.fillText(`REPLAY (${currentFrame.replay_conf.toFixed(2)})`, 0, 80);
        }

        if (currentFrame.scoring_cls) {
          ctx.font = "bold 20px Arial";
          ctx.fillStyle = "#f00";
          ctx.fillText(`GOAL (${currentFrame.scoring_conf.toFixed(2)})`, 0, !currentFrame.replay_cls ? 80 : 100);
        }
      }
    },
    [calculateInterpolationFactor, interpolateBbox, isPointInsideBBox, updateSelectedPlayerId]
  );

  const getFramesDetections = useCallback(async (mediaTime: number, cursor: string | null, framesCount: number) => {
    if (!video) {
      return null;
    }

    const url = apiUrl(
      `/video/${encodeURIComponent(video.fileName)}/detections`,
      {
        cursor: cursor ?? undefined,
        from: cursor ? undefined : mediaTime,
        framesCount,
      },
    );

    const response = await fetch(url, {
      method: "GET",
    });

    if(response.ok) {
      const responseJson = await response.json()
      const framesPage = zFramesPageInfo.parse(responseJson);

      console.log(`Frames detections received: ${framesPage.frames.length}`);

      return framesPage;
    } else {
      console.error("Failed to request frames detections");
    }

    return null;
  }, [video])

  const renderFrameAt = useCallback(
    (mediaTime: number) => {
      const frames = frameBufferRef.current;

      while (
        frames.length &&
        frames[0].timestamp < mediaTime - FRAME_DIFF_THRESHOLD
      ) {
        frames.shift();
      }

      let closestFrame: FrameInfo | undefined;
      let minDiff = Infinity;

      frames.forEach((frame) => {
        const diff = Math.abs(frame.timestamp - mediaTime);
        if (diff < minDiff) {
          minDiff = diff;
          closestFrame = frame;
        }
      });

      if (closestFrame && minDiff < FRAME_DIFF_THRESHOLD) {
        const previousFrame = currentFrameRef.current;

        if (previousFrame?.id !== closestFrame.id) {
          currentFrameRef.current = closestFrame;
          previousFrameRef.current = previousFrame;
        }

        if (currentFrameRef.current) {
          drawObjectDetections(mediaTime, currentFrameRef.current, previousFrameRef.current);
        }
      }
    },
    [drawObjectDetections]
  );

  const loadDetections = useCallback(
    async () => {
      const videoElement = videoRef.current;

      if (!videoElement) {
        return;
      }

      const mediaTime = videoElement.currentTime;
      const loadNext = loadNextRef.current;

      if (
        !loadingDetectionsRef.current &&
        (!loadNext || mediaTime > loadNext)
      ) {
        loadingDetectionsRef.current = true;

        try {
          const until = mediaTime + PRELOAD_DETECTIONS_INTERVALL_SECONDS;
          const framesCount = 100;

          let frames_page: FramesPageInfo | null;

          const frames: FrameInfo[] = [];

          do {
            const cursor = cursorRef.current;

            frames_page = await getFramesDetections(mediaTime, cursor, framesCount);

            if (!frames_page) {
              break;
            }

            frames.push(...frames_page.frames);

            if (!frames_page.next_cursor) {
              loadNextRef.current = Infinity;
            }

            cursorRef.current = frames_page.next_cursor;
          }
          while (((frames.length === 0) || (frames[frames.length - 1].timestamp < until)) && (frames_page.frames.length == framesCount));

          if (!frames.length) {
            return;
          }

          const middleDetection = frames[Math.floor(frames.length / 2)];

          frameBufferRef.current.push(...frames);
          loadNextRef.current = middleDetection.timestamp;
        } catch (error) {
          console.error(
            "Failed to load detections",
            error,
          );
        } finally {
          loadingDetectionsRef.current = false;
        }
      }
    },
    [getFramesDetections]
  )

  useEffect(() => {
    const videoElement = videoRef.current;
    
    if (!videoElement) {
      return;
    }

    if (video) {
      videoElement.src = video.url;
    }
    else {
      // An empty src attribute is a load error, so remove it to empty the player
      videoElement.removeAttribute("src");
      videoElement.load();
    }

    clipQueueRef.current = [];
    isClipSeekRef.current = false;
    selectedPersonIdRef.current = null;
    selectedPlayerIdRef.current = null;

    videoElement.onloadedmetadata = () => {
      setVideoSize({ Width: videoElement.videoWidth, Height: videoElement.videoHeight });

      const canvas = canvasRef.current;

      if(!canvas) return;

      canvas.width = videoElement.videoWidth;
      canvas.height = videoElement.videoHeight;
    }
    
    const renderFrame: VideoFrameRequestCallback = (_, metadata) => {
      const clipQueue = clipQueueRef.current;

      // Frames presented before the clip seek completes may be past the clip end, so ignore them
      if (clipQueue.length && !isClipSeekRef.current && metadata.mediaTime >= clipQueue[0].end) {
        clipQueue.shift();

        if (clipQueue.length) {
          isClipSeekRef.current = true;
          videoElement.currentTime = clipQueue[0].start;
        }
        else {
          videoElement.pause();
        }
      }

      renderFrameAt(metadata.mediaTime)

      videoElement.requestVideoFrameCallback(renderFrame);
    };

    videoElement.requestVideoFrameCallback(renderFrame);
  }, [video, renderFrameAt]);

  useEffect(() => {
    const videoElement = videoRef.current;

    if (!video || !videoElement) {
      return;
    }

    let cancelled = false;

    const preloadLoop = async () => {
      while (!cancelled) {
        await loadDetections();

        if (cancelled) {
           break;
        }

        await new Promise(resolve =>
          setTimeout(resolve, 1000),
        );
      }
    };

    preloadLoop();

    return () => {
      loadingDetectionsRef.current = false;
      loadNextRef.current = null;
      cursorRef.current = null;
      cancelled = true;
    };
  }, [video, loadDetections]);

  useEffect(() => {
      clearCanvas();
    },
    [video, clearCanvas]
  );

  const handleMouseMove = useCallback(
    (e: React.MouseEvent<HTMLVideoElement>) => {
      const videoElement = videoRef.current;
      const currentFrame = currentFrameRef.current;
      const previousFrame = previousFrameRef.current;

      if (!videoElement || !currentFrame) return;

      const rect = e.currentTarget.getBoundingClientRect();

      // The video is scaled to fit (letterboxed) in fullscreen, so map the mouse into video pixels
      const scale = videoElement.videoWidth && videoElement.videoHeight
        ? Math.min(rect.width / videoElement.videoWidth, rect.height / videoElement.videoHeight)
        : 1;
      const offsetX = (rect.width - videoElement.videoWidth * scale) / 2;
      const offsetY = (rect.height - videoElement.videoHeight * scale) / 2;

      mouseRef.current.x = (e.clientX - rect.left - offsetX) / scale;
      mouseRef.current.y = (e.clientY - rect.top - offsetY) / scale;

      if (videoElement.paused) {
        drawObjectDetections(
          videoElement.currentTime,
          currentFrame,
          previousFrame,
        );
      }
    },
    [drawObjectDetections]
  );

  const isMouseOnDetection = useCallback(
    (mediaTime: number, currentFrame: FrameInfo | undefined, previousFrame: FrameInfo | undefined) => {
      if (!currentFrame) return false;

      const mouse = mouseRef.current;
      // Hit test the boxes where they are drawn
      const interpolationFactor = calculateInterpolationFactor(currentFrame, previousFrame, mediaTime);

      return currentFrame.detections.some(currentDetection => {
        const previousDetection = previousFrame?.detections.find(d => d.id === currentDetection.id);
        const bbox = interpolateBbox(currentDetection, previousDetection, interpolationFactor);

        return isPointInsideBBox(mouse.x, mouse.y, bbox);
      });
    },
    [calculateInterpolationFactor, interpolateBbox, isPointInsideBBox]
  );

  const handleMouseDown = useCallback(
    () => {
      const videoElement = videoRef.current;
      const currentFrame = currentFrameRef.current;
      const previousFrame = previousFrameRef.current;

      if (!videoElement) return;

      // Clicking anywhere but on a person deselects the player
      if (!isMouseOnDetection(videoElement.currentTime, currentFrame, previousFrame)) {
        selectedPersonIdRef.current = null;
        updateSelectedPlayerId(null);
      }

      if (!currentFrame) return;

      mouseRef.current.isDown = true;

      if (videoElement.paused) {
        drawObjectDetections(
          videoElement.currentTime,
          currentFrame,
          previousFrame,
        );
      }
    },
    [drawObjectDetections, isMouseOnDetection, updateSelectedPlayerId]
  );

  const handleMouseUp = useCallback(
    () => {
      const videoElement = videoRef.current;
      const currentFrame = currentFrameRef.current;
      const previousFrame = previousFrameRef.current;

      if (!videoElement || !currentFrame) return;

      mouseRef.current.isDown = false;

      if (videoElement.paused) {
        drawObjectDetections(
          videoElement.currentTime,
          currentFrame,
          previousFrame,
        );
      }
    },
    [drawObjectDetections]
  );

  const handleSeeked = useCallback(
    async () => {
      const videoElement = videoRef.current;

      if (!videoElement) return;

      if (isClipSeekRef.current) {
        isClipSeekRef.current = false;
      }
      else {
        // A manual seek cancels the clips
        clipQueueRef.current = [];
      }

      cursorRef.current = null;
      loadNextRef.current = null;
      frameBufferRef.current = [];

      clearCanvas();

      if (videoElement.paused) {
        await loadDetections()

        renderFrameAt(videoElement.currentTime);
      }
    },
    [clearCanvas, loadDetections, renderFrameAt]
  )

  const handlePause = useCallback(
    () => {
      // Pausing (by the user or after the last clip) cancels the clips, so resuming plays on normally
      clipQueueRef.current = [];
    },
    []
  );

  const playClips = useCallback(
    async (clips: VideoClip[]) => {
      const videoElement = videoRef.current;

      if (!videoElement || !clips.length) return;

      clipQueueRef.current = [...clips];
      isClipSeekRef.current = true;

      videoElement.currentTime = clips[0].start;

      try {
        await videoElement.play();
      } catch (error) {
        console.error("Failed to play clips", error);
      }
    },
    []
  );

  return (
    <Flex
      ref={containerRef}
      position="relative"
      direction="column"
      width={isFullscreen ? "100%" : `${playerSize.Width}px`}
      height={isFullscreen ? "100%" : undefined}
      flexShrink={0}
      background="black"
    >
      {/* In fullscreen the video area takes the space left above the controls bar */}
      <Box
        position="relative"
        width="100%"
        height={isFullscreen ? undefined : `${playerSize.Height}px`}
        flex={isFullscreen ? "1" : undefined}
        minHeight={0}
        flexShrink={0}
        background="black"
        // Lets overlays size themselves to the video area with container query units
        containerType="size"
      >
        {/* <audio ref={audioRef} autoPlay /> */}
        <video
          ref={videoRef}
          autoPlay
          playsInline
          style={{
            display: "block",
            width: "100%",
            height: "100%"
          }}
          onMouseMove={handleMouseMove}
          onMouseDown={handleMouseDown}
          onMouseUp={handleMouseUp}
          onSeeked={handleSeeked}
          onPause={handlePause}
        />
        <canvas
          ref={canvasRef}
          style={{
            position: "absolute",
            inset: 0,
            width: "100%",
            height: "100%",
            // Letterbox the detections the same way as the video
            objectFit: "contain",
            pointerEvents: "none",
            zIndex: 1
          }}
        />
        {video && selectedPlayerId != null && (
          // Covers only the picture of the letterboxed video, so the details are never shown on the black bars
          <Box
            position="absolute"
            inset={0}
            margin="auto"
            width={`min(100cqw, 100cqh * ${playerSize.Width / playerSize.Height})`}
            height={`min(100cqh, 100cqw * ${playerSize.Height / playerSize.Width})`}
            pointerEvents="none"
            zIndex={2}
          >
            <PlayerDetails key={selectedPlayerId} playerId={selectedPlayerId} />
          </Box>
        )}
        {video && isAgentAvailable && <AgentChat key={video.fileName} isOpen={isAgentOpen} fileName={video.fileName} onPlayClips={playClips} />}
        <VideoSetupPopup isOpen={isSetupOpen} onClose={closeSetup}>
          {setup}
        </VideoSetupPopup>
        {modelsPopup}
      </Box>
      <VideoPlayerControls
        containerRef={containerRef}
        videoRef={videoRef}
        hasVideo={!!video}
        isFullscreen={isFullscreen}
        isAgentOpen={isAgentOpen}
        isAgentAvailable={isAgentAvailable}
        onToggleAgent={toggleAgent}
        isSetupOpen={isSetupOpen}
        onToggleSetup={toggleSetup}
        isModelsOpen={isModelsOpen}
        onToggleModels={toggleModels}
        modelsReady={modelsReady}
        isModelsChecking={isModelsChecking}
        isModelsExporting={isModelsExporting}
      />
    </Flex>
  );
}
