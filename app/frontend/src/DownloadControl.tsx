import { Field, Flex, Input } from "@chakra-ui/react";
import type { VideoFormat } from "./types";
import { useState } from "react";
import { YoutubeVideoFormatControl } from "./YoutubeVideoFormatControl";

export const DownloadControl = () => {
  const [url, setUrl] = useState<string | undefined>(undefined);
  const [selectedFormat, setSelectedFormat] = useState<VideoFormat | undefined>(undefined);

  const handleUrlChanged = (value: string) => {
    setUrl(value);
    setSelectedFormat(undefined);
  };

  return (
    <Flex direction="row" gap="2">
      <Field.Root>
        <Field.Label>
          Video URL
        </Field.Label>
        <Input type="url" placeholder="Enter video URL" value={url} onChange={(e) => handleUrlChanged(e.target.value)} />
      </Field.Root>
      <Field.Root>
        <Field.Label>
          Video Format
        </Field.Label>
        <YoutubeVideoFormatControl
          url={url}
          key={url}
          selectedFormat={selectedFormat}
          onSelectedFormatChanged={setSelectedFormat}
        />
      </Field.Root>
      <Field.Root>
        <Field.Label>
          Download URL
        </Field.Label>
        <Input type="url" placeholder="Select format" value={selectedFormat?.url} disabled />
      </Field.Root>
    </Flex>
  )
}
