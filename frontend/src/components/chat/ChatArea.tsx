"use client";

import { useEffect, useRef } from "react";
import { Message, Source } from "@/lib/types";
import MessageBubble from "./MessageBubble";

interface ChatAreaProps {
  messages: Message[];
  streamingContent: string;
  streamingSources: Source[];
}

export default function ChatArea({ messages, streamingContent, streamingSources }: ChatAreaProps) {
  const bottomRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages, streamingContent]);

  return (
    <div className="flex-1 overflow-y-auto p-6">
      {messages.length === 0 && !streamingContent && (
        <div className="flex h-full items-center justify-center text-gray-400">
          <p>Ask a question about your documentation</p>
        </div>
      )}
      {messages.map((msg) => (
        <MessageBubble key={msg.id} message={msg} />
      ))}
      {streamingContent && (
        <MessageBubble
          message={{
            id: "streaming",
            role: "assistant",
            content: streamingContent,
            sources: streamingSources.length > 0 ? streamingSources : null,
            created_at: new Date().toISOString(),
          }}
        />
      )}
      <div ref={bottomRef} />
    </div>
  );
}
