import { Box, createListCollection, Field, Fieldset, Flex, For, Input, RadioGroup, Select, type SelectValueChangeDetails } from "@chakra-ui/react"
import { useCallback, useEffect, useState } from "react";
import { TEAM_CLASS_NAMES, TEAM_NAMES, type Video, type VideoFormat } from "./types";
import { YoutubeVideoFormatControl } from "./YoutubeVideoFormatControl";

interface LocationSelectorParams {
  onLocationChanged: (location: Location) => void;
}

type Location = "file" | "url";

interface VideoLocation {
  label: string;
  value: Location;
}

const VIDEO_LOCATIONS: VideoLocation[] = [
  { label: "File", value: "file" },
  { label: "URL", value: "url" },
]

const LocationSelector = ({onLocationChanged}: LocationSelectorParams) => {
  return (
    <Field.Root>
      <Field.Label>
        Video
      </Field.Label>
      <RadioGroup.Root
        defaultValue="file"
        variant="outline"
        size="sm"
        display="flex"
        flexDirection="row"
        gap="2"
        onValueChange={(details) => {
          if (details.value) {
            onLocationChanged(details.value as Location)
          }
        }}
      >
      {VIDEO_LOCATIONS.map((location) => (
        <RadioGroup.Item key={location.value} value={location.value}>
          <RadioGroup.ItemHiddenInput />
          <RadioGroup.ItemIndicator />
          <RadioGroup.ItemText>{location.label}</RadioGroup.ItemText>
        </RadioGroup.Item>
      ))}
      </RadioGroup.Root>
    </Field.Root>
  );
}

const escapeRegex = (value: string): string =>
  value.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
const createTeamPattern = (team: string) => escapeRegex(team).replace(/_/g, "[_ ]+");
const teamsPattern = TEAM_CLASS_NAMES
  .map((team) => createTeamPattern(team))
  .join("|");
const titleTeamRegex = new RegExp(
  `(?<home>${teamsPattern}).+(?<away>${teamsPattern})`,
  "i"
);
const extractTeams = (value: string) => {
  const titleMatch = titleTeamRegex.exec(value)

  if (titleMatch && titleMatch.groups?.home && titleMatch.groups?.away) {
    let homeTeam: string | undefined = undefined;
    let awayTeam: string | undefined = undefined;

    for (const team of TEAM_CLASS_NAMES) {
      const teamPattern = createTeamPattern(team);
      const teamRegex = new RegExp(teamPattern, "i")

      const homeTeamMatch = teamRegex.exec(titleMatch.groups?.home)
      const awayTeamMatch = teamRegex.exec(titleMatch.groups?.away)

      if (homeTeamMatch) {
        homeTeam = team;
      }

      if (awayTeamMatch) {
        awayTeam = team;
      }

      if (homeTeam && awayTeam) {
        return { homeTeam, awayTeam };
      }
    }
  }

  return { homeTeam: undefined, awayTeam: undefined };
}

interface FileOrUrlChangedParams {
  url: string | undefined;
  fileName: string | undefined;
  homeTeam: string | undefined;
  awayTeam: string | undefined
}

interface FileInputParams {
  onFileChanged: (params: FileOrUrlChangedParams) => void
}

const FileInput = ({onFileChanged}: FileInputParams) => {
  const handleFileChange = useCallback(
    (e: React.ChangeEvent<HTMLInputElement>) => {
      const file = e.target.files?.[0];

      if (!file) return;

      const fileUrl = URL.createObjectURL(file)
      const fileName = file.name;
      const { homeTeam, awayTeam } = extractTeams(file.name);

      onFileChanged({ url: fileUrl, fileName, homeTeam, awayTeam })
    },
    [onFileChanged]
  );

  return (
    <Input type="file" accept="video/*" onChange={handleFileChange} />
  )
}

interface UrlInputParams {
  onUrlChanged: (params: FileOrUrlChangedParams) => void
}

const YOUTUBE_HOSTNAMES = ["youtube.com", "www.youtube.com", "m.youtube.com", "youtu.be", "www.youtu.be"]

const URLInput = ({onUrlChanged}: UrlInputParams) => {
  const [url, setUrl] = useState<string | undefined>(undefined);
  const [urlError, setUrlError] = useState("");
  const [isYoutubeUrl, setIsYoutubeUrl] = useState(false)
  const [selectedFormat, setSelectedFormat] = useState<VideoFormat | undefined>(undefined);

  const handleUrlChange = useCallback(
    (e: React.ChangeEvent<HTMLInputElement>) => {
      try {
        const url = e.target.value;

        if (!url) {
          setUrl(undefined);
          setUrlError("");
          setIsYoutubeUrl(false);
          setSelectedFormat(undefined)
          return
        }

        const parsedUrl = new URL(url);
        const isYoutubeURL = YOUTUBE_HOSTNAMES.includes(parsedUrl.hostname);

        if (!isYoutubeURL) {
          setUrl(url);
          setUrlError("Please enter a valid YouTube URL");
          setIsYoutubeUrl(isYoutubeURL);
          setSelectedFormat(undefined)
          return
        }

        setUrl(url);
        setUrlError("");
        setIsYoutubeUrl(isYoutubeURL);
        setSelectedFormat(undefined)
      }
      catch {
        setUrlError("Please enter a valid URL");
      }
    },
    []
  );

  useEffect(() => {
    const url = selectedFormat?.url;
    const fileName = selectedFormat ? `${selectedFormat.title}.${selectedFormat.extension}` : undefined;
    const { homeTeam, awayTeam } = selectedFormat ? extractTeams(selectedFormat.title) : { homeTeam: undefined, awayTeam: undefined };

    onUrlChanged({url, fileName, homeTeam, awayTeam});
  }, [selectedFormat, onUrlChanged]);

  return (
    <Flex direction="row" gap="2">
      <Field.Root invalid={!!urlError} flex="1">
        <Input type="url" placeholder="Video URL" onChange={handleUrlChange} />
        {urlError && (
          <Field.ErrorText>
            {urlError}
          </Field.ErrorText>
        )}
      </Field.Root>
      {url && isYoutubeUrl &&
        <Box width="33%" flexShrink={0}>
          <YoutubeVideoFormatControl
            url={url}
            key={url}
            selectedFormat={selectedFormat}
            onSelectedFormatChanged={setSelectedFormat}
          />
        </Box>
      }
    </Flex>
  )
}

interface TeamSelectorParams {
  url: string | undefined;
  homeTeam: string | undefined;
  awayTeam: string | undefined;
  onHomeTeamChanged: (team: string) => void;
  onAwayTeamChanged: (team: string) => void;
}

type Side = "home" | "away"

interface TeamSide {
  label: string;
  value: Side;
}

const SIDES: TeamSide[] = [
  { label: "Home", value: "home" },
  { label: "Away", value: "away" }
]

const TeamSelector = ({url, homeTeam, awayTeam, onHomeTeamChanged, onAwayTeamChanged}: TeamSelectorParams) => {
  const createTeamCollection = useCallback((side: Side) =>
    createListCollection({
      items: TEAM_NAMES.map((name, i) => ({
        label: name,
        value: TEAM_CLASS_NAMES[i],
        disabled:
          side === "home"
            ? TEAM_CLASS_NAMES[i] === awayTeam
            : TEAM_CLASS_NAMES[i] === homeTeam,
      })),
    }),
    [homeTeam, awayTeam]
  );

  const handleTeamChange = useCallback(
    (side: Side, details: SelectValueChangeDetails) => {
      const team = details.value[0];

      if (side === "home") {
        onHomeTeamChanged(team);
      } else {
        onAwayTeamChanged(team);
      }
    },
    [onHomeTeamChanged, onAwayTeamChanged]
  );

  return (
    <Flex direction="row" gap="4" width="100%">
      <For each={SIDES}>
        {(side) => {
          const collection = createTeamCollection(side.value)

          return (
            <Select.Root
              key={side.value}
              collection={collection}
              flex="1"
              minWidth="0"
              display="flex"
              flexDirection="column"
              gap="2"
              value={
                side.value === "home"
                  ? homeTeam ? [homeTeam] : []
                  : awayTeam ? [awayTeam] : []
              }
              disabled={!url}
              onValueChange={(details) => handleTeamChange(side.value, details)}
            >
              <Select.HiddenSelect />
              <Select.Label>{side.label} Team</Select.Label>
              <Select.Control width="100%">
                <Select.Trigger width="100%">
                  <Select.ValueText placeholder={`Select ${side.label} team`} />
                </Select.Trigger>
                <Select.IndicatorGroup>
                  <Select.Indicator />
                </Select.IndicatorGroup>
              </Select.Control>
              <Select.Positioner>
                <Select.Content>
                  {collection.items.map((team) => (
                    <Select.Item item={team} key={team.value}>
                      {team.label}
                      <Select.ItemIndicator />
                    </Select.Item>
                  ))}
                </Select.Content>
              </Select.Positioner>
            </Select.Root>
          );
        }}
      </For>
    </Flex>
  )
}

interface VideoControlParams {
  isVideoStarted: boolean;
  onVideoChanged: (video: Video | undefined) => void;
}

export const VideoControl = ({ isVideoStarted, onVideoChanged }: VideoControlParams) => {
  const [location, setLocation] = useState<Location>("file");
  const [url, setUrl] = useState<string | undefined>(undefined);
  const [fileName, setFileName] = useState<string | undefined>(undefined);
  const [homeTeam, setHomeTeam] = useState<string | undefined>(undefined);
  const [awayTeam, setAwayTeam] = useState<string | undefined>(undefined);

  useEffect(
    () => {
      if (!url || !fileName || !homeTeam || !awayTeam) {
        onVideoChanged(undefined);
        return
      }
      
      const isFile = location === "file"

      const video = { isFile, url, fileName, homeTeam, awayTeam }

      onVideoChanged(video);
    },
    [location, fileName, url, homeTeam, awayTeam, onVideoChanged]
  );

  const handleFileOrUrlChanged = useCallback(
    ({ url, fileName, homeTeam, awayTeam }: FileOrUrlChangedParams) => {
      setUrl(url)
      setFileName(fileName)
      setHomeTeam(homeTeam)
      setAwayTeam(awayTeam)
    },
    []
  );

  return (
    <Fieldset.Root disabled={isVideoStarted}>
      <Flex direction="column" gap="2">
        <LocationSelector onLocationChanged={setLocation}/>

        {location === "file" && <FileInput onFileChanged={handleFileOrUrlChanged} />}
        {location === "url" && <URLInput onUrlChanged={handleFileOrUrlChanged} />}

        <TeamSelector
          url={url}
          homeTeam={homeTeam}
          awayTeam={awayTeam}
          onHomeTeamChanged={setHomeTeam}
          onAwayTeamChanged={setAwayTeam}
        />
      </Flex>
    </Fieldset.Root>
  )
}
