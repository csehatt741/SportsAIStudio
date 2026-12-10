import { Box, Flex, Image, Skeleton, SkeletonCircle, Text } from "@chakra-ui/react";
import { Fragment, useEffect, useState } from "react";
import { z } from "zod";
import { apiUrl } from "./api";

const zPlayerDetails = z.object({
  name: z.string(),
  team_name: z.string(),
  jersey_number: z.number(),
  country: z.string(),
  picture_url: z.string(),
  position: z.string(),
  height: z.number(),
  weight: z.number(),
});

type PlayerDetailsInfo = z.infer<typeof zPlayerDetails>;

// Visible on the dark window, unlike the default placeholder color
const PLACEHOLDER_COLOR = "whiteAlpha.300";

// Loaded player details by player id, kept for the page's lifetime as they rarely change.
// Failed requests are not cached, so selecting the player again retries.
const playerDetailsCache = new Map<number, PlayerDetailsInfo>();

interface PlayerDetailsParams {
  playerId: number;
}

// Remount with a new key per player, so the details of the previous player are never shown
export const PlayerDetails = ({ playerId }: PlayerDetailsParams) => {
  // Cached details are shown right away, without the placeholders
  const [details, setDetails] = useState(() => playerDetailsCache.get(playerId) ?? null);
  const [hasError, setHasError] = useState(false);

  useEffect(() => {
    if (playerDetailsCache.has(playerId)) return;

    const abortController = new AbortController();

    const loadDetails = async () => {
      try {
        const response = await fetch(apiUrl(`/players/${playerId}`), {
          signal: abortController.signal,
        });

        if (!response.ok) {
          throw new Error(`Player details request failed with status ${response.status}`);
        }

        const loadedDetails = zPlayerDetails.parse(await response.json());

        playerDetailsCache.set(playerId, loadedDetails);
        setDetails(loadedDetails);
      } catch (error) {
        if (abortController.signal.aborted) return;

        console.error("Failed to load player details", error);
        setHasError(true);
      }
    };

    loadDetails();

    return () => abortController.abort();
  }, [playerId]);

  // Placeholders shaped like the details, so the window opens at its final size while loading
  const detailRows: Array<[string, string | null]> = [
    ["Jersey", details ? String(details.jersey_number) : null],
    ["Position", details?.position ?? null],
    ["Country", details?.country ?? null],
    ["Height", details ? `${details.height} cm` : null],
    ["Weight", details ? `${details.weight} kg` : null],
  ];

  return (
    <Flex
      direction="column"
      position="absolute"
      top={2}
      right={2}
      pointerEvents="auto"
      width="240px"
      maxWidth="calc(100% - 16px)"
      background="rgba(0, 0, 0, 0.8)"
      color="white"
      borderRadius="md"
      padding={2}
      gap={2}
      zIndex={2}
      textAlign="left"
    >
      <Flex alignItems="flex-start" gap={2}>
        {details ? (
          <Image
            src={details.picture_url}
            alt={details.name}
            boxSize="40px"
            borderRadius="full"
            background="gray.700"
            flexShrink={0}
          />
        ) : (
          <SkeletonCircle size="40px" background={PLACEHOLDER_COLOR} variant={hasError ? "none" : "pulse"} />
        )}
        <Flex direction="column" flex={1} minWidth={0} gap={1}>
          {details ? (
            <>
              <Text fontWeight="bold" truncate>{details.name}</Text>
              <Text fontSize="sm" color="gray.300" truncate>{details.team_name}</Text>
            </>
          ) : hasError ? (
            <Text fontSize="sm" color="red.300">Failed to load player details</Text>
          ) : (
            <>
              <Skeleton height="16px" width="80%" marginY="4px" background={PLACEHOLDER_COLOR} />
              <Skeleton height="12px" width="50%" marginY="4px" background={PLACEHOLDER_COLOR} />
            </>
          )}
        </Flex>      </Flex>
      <Box as="dl" display="grid" gridTemplateColumns="auto 1fr" columnGap={3} rowGap={0.5} fontSize="sm">
        {detailRows.map(([label, value]) => (
          <Fragment key={label}>
            <Text as="dt" color="gray.400">{label}</Text>
            {value != null ? (
              <Text as="dd">{value}</Text>
            ) : (
              <Box as="dd" display="flex" alignItems="center">
                <Skeleton height="10px" width="60%" background={PLACEHOLDER_COLOR} variant={hasError ? "none" : "pulse"} />
              </Box>
            )}
          </Fragment>
        ))}
      </Box>
    </Flex>
  );
};
