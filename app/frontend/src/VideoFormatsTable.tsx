import { RadioGroup, Table } from "@chakra-ui/react";
import type { VideoFormat } from "./types";

interface VideoFormatsTableParams {
  availableFormats: VideoFormat[] | undefined;
  selectedFormat: VideoFormat | undefined;
  selectedFormatChanged: (format: VideoFormat) => void
}

export const VideoFormatsTable = ({availableFormats, selectedFormat, selectedFormatChanged}: VideoFormatsTableParams) => {
  return (
    <Table.ScrollArea borderWidth="1px" rounded="md" height="xs" hidden={!availableFormats}>
      <RadioGroup.Root
        value={selectedFormat?.id ?? null}
        onValueChange={(details) => {
          const selectedFormat = availableFormats?.find(format => format.id === details.value);
          if(!selectedFormat) return;

          selectedFormatChanged(selectedFormat!);
        }}
      >
        <Table.Root size="sm" interactive stickyHeader>
          <Table.Header>
            <Table.Row bg="bg.subtle">
              <Table.ColumnHeader textAlign="center" />
              <Table.ColumnHeader textAlign="center">Video Codec</Table.ColumnHeader>
              <Table.ColumnHeader textAlign="center">Audio Codec</Table.ColumnHeader>
              <Table.ColumnHeader textAlign="center">Note</Table.ColumnHeader>
              <Table.ColumnHeader textAlign="center">Size</Table.ColumnHeader>
            </Table.Row>
          </Table.Header>
          <Table.Body>          
            {availableFormats?.sort((a, b) => a.size - b.size).map((format) => (
              <Table.Row key={format.id} data-selected={selectedFormat?.id === format.id ? "" : undefined}>
                <Table.Cell width="40px">
                  <RadioGroup.Item key={format.id} value={format.id}>
                    <RadioGroup.ItemHiddenInput />
                    <RadioGroup.ItemIndicator />
                  </RadioGroup.Item>
                </Table.Cell>
                <Table.Cell>{format.vcodec}</Table.Cell>
                <Table.Cell>{format.acodec}</Table.Cell>
                <Table.Cell>{format.note}</Table.Cell>
                <Table.Cell>{format.size ? `${(format.size / 1048576).toFixed(2)} MB` : null}</Table.Cell>
              </Table.Row>
            ))}
          </Table.Body>
        </Table.Root>
      </RadioGroup.Root>
    </Table.ScrollArea>
  )
}
