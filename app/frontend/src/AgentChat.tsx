import { Box, Button, Flex, Text, Textarea } from "@chakra-ui/react";
import { useEffect, useRef, useState } from "react";
import { z } from "zod";

import Markdown from "react-markdown";
import remarkGfm from "remark-gfm";

import { formatTime } from "./utils";
import type { VideoClip } from "./types";

interface ChatMessage {
  role: "user" | "agent" | "error";
  content: string;
  clips?: VideoClip[];
}

interface AgentChatParams {
  isOpen: boolean;
  fileName: string;
  onPlayClips: (clips: VideoClip[]) => void;
}

const zAgentChatResponse = z.object({
  message: z.string(),
  actions: z.array(z.object({
    start: z.number(),
    end: z.number(),
  })),
});

export const AgentChat = ({ isOpen, fileName, onPlayClips }: AgentChatParams) => {
  const [messages, setMessages] = useState<ChatMessage[]>([]);
  const [newMessage, setNewMessage] = useState("");
  const [isSending, setIsSending] = useState(false);
  const messagesEndRef = useRef<HTMLDivElement>(null);

  const canSend = newMessage.trim().length > 0 && !isSending;

  useEffect(() => {
    messagesEndRef.current?.scrollIntoView({ block: "end" });
  }, [messages, isOpen]);

  const sendMessage = async () => {
    const message = newMessage.trim();

    if (!message || isSending) return;

    setMessages(prev => [...prev, { role: "user", content: message }]);
    setNewMessage("");
    setIsSending(true);

    try {
      const url = new URL(
        `http://localhost:8000/video/${encodeURIComponent(fileName)}/agent/chat`,
      );

      const response = await fetch(url, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ message }),
      });

      if (!response.ok) {
        throw new Error(`Agent request failed with status ${response.status}`);
      }

      const reply = zAgentChatResponse.parse(await response.json());
      const clips = reply.actions;

      setMessages(prev => [...prev, { role: "agent", content: reply.message, clips }]);

      if (clips.length) {
        onPlayClips(clips);
      }
    } catch (error) {
      console.error("Failed to send agent chat message", error);
      setMessages(prev => [...prev, { role: "error", content: "Failed to get a response from the agent" }]);
    } finally {
      setIsSending(false);
    }
  };

  const handleKeyDown = (e: React.KeyboardEvent<HTMLTextAreaElement>) => {
    // Keep keystrokes (e.g. Space) from reaching the video controls
    e.stopPropagation();

    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      sendMessage();
    }
  };

  return (
    <Flex
      display={isOpen ? "flex" : "none"}
      direction="column"
      position="absolute"
      bottom={2}
      right={2}
      maxHeight="50%"
      width="360px"
      maxWidth="calc(100% - 16px)"
      background="rgba(0, 0, 0, 0.8)"
      borderRadius="md"
      padding={2}
      gap={2}
      zIndex={2}
    >
      <Flex direction="column" flex={1} gap={2} overflowY="auto" minHeight={0}>
        {messages.map((m, i) => (
          <Box
            key={i}
            alignSelf={m.role === "user" ? "flex-end" : "flex-start"}
            maxWidth="85%"
            background={m.role === "user" ? "blue.600" : m.role === "error" ? "red.700" : "gray.700"}
            color="white"
            borderRadius="md"
            paddingX={2}
            paddingY={1}
            fontSize="sm"
            whiteSpace={m.role === "agent" ? "normal" : "pre-wrap"}
          >
            {m.role === "agent" ? (
              <Markdown
                remarkPlugins={[remarkGfm]}
                components={{
                  a: ({ href, children }) => <a href={href} target="_blank" rel="noopener noreferrer">{children}</a>,
                }}
              >
                {m.content}
              </Markdown>
            ) : (
              m.content
            )}
            {m.clips && m.clips.length > 0 && (
              <Flex direction="column" alignItems="flex-start" gap={1} marginTop={1}>
                {m.clips.length > 1 && (
                  <Button
                    onClick={() => onPlayClips(m.clips ?? [])}
                    size="2xs"
                    variant="subtle"
                    title="Play all clips"
                  >
                    ▶ All
                  </Button>
                )}
                <Flex gap={1} wrap="wrap">
                  {m.clips.map((clip, j) => (
                    <Button
                      key={j}
                      onClick={() => onPlayClips([clip])}
                      size="2xs"
                      variant="subtle"
                      title="Play clip"
                    >
                      ▶ {formatTime(clip.start)}–{formatTime(clip.end)}
                    </Button>
                  ))}
                </Flex>
              </Flex>
            )}
          </Box>
        ))}
        {isSending && (
          <Text color="gray.400" fontSize="sm" alignSelf="flex-start">Agent is thinking...</Text>
        )}
        <div ref={messagesEndRef} />
      </Flex>

      <Flex gap={2} alignItems="flex-end">
        <Textarea
          value={newMessage}
          onChange={e => setNewMessage(e.target.value)}
          onKeyDown={handleKeyDown}
          placeholder="Ask the agent..."
          size="sm"
          rows={2}
          resize="none"
          color="white"
          background="gray.800"
        />
        <Button
          onClick={sendMessage}
          disabled={!canSend}
          size="sm"
        >
          Send
        </Button>
      </Flex>
    </Flex>
  );
};
