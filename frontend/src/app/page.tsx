"use client";

import { useEffect, useState, useCallback } from "react";
import ChatSidebar from "@/components/chat/ChatSidebar";
import ChatArea from "@/components/chat/ChatArea";
import ChatInput from "@/components/chat/ChatInput";
import { Conversation, Message, Source } from "@/lib/types";
import { fetchConversations, fetchMessages, sendMessage } from "@/lib/api";

export default function Home() {
  const [conversations, setConversations] = useState<Conversation[]>([]);
  const [activeConversationId, setActiveConversationId] = useState<string | null>(null);
  const [messages, setMessages] = useState<Message[]>([]);
  const [streamingContent, setStreamingContent] = useState("");
  const [streamingSources, setStreamingSources] = useState<Source[]>([]);
  const [isStreaming, setIsStreaming] = useState(false);

  const loadConversations = useCallback(async () => {
    const data = await fetchConversations();
    setConversations(data.conversations);
  }, []);

  useEffect(() => {
    loadConversations();
  }, [loadConversations]);

  const handleSelectConversation = async (id: string) => {
    setActiveConversationId(id);
    const data = await fetchMessages(id);
    setMessages(data.messages);
  };

  const handleNewChat = () => {
    setActiveConversationId(null);
    setMessages([]);
  };

  const handleSend = async (message: string) => {
    const userMessage: Message = {
      id: `temp-${Date.now()}`,
      role: "user",
      content: message,
      sources: null,
      created_at: new Date().toISOString(),
    };
    setMessages((prev) => [...prev, userMessage]);
    setIsStreaming(true);
    setStreamingContent("");
    setStreamingSources([]);

    let newConversationId = activeConversationId;

    await sendMessage(message, activeConversationId, (event) => {
      switch (event.type) {
        case "conversation_id":
          newConversationId = event.data as string;
          setActiveConversationId(newConversationId);
          break;
        case "sources":
          setStreamingSources(event.data as Source[]);
          break;
        case "token":
          setStreamingContent((prev) => prev + (event.data as string));
          break;
        case "done":
          break;
      }
    });

    // After streaming is done, reload messages and conversations
    if (newConversationId) {
      const data = await fetchMessages(newConversationId);
      setMessages(data.messages);
    }
    setStreamingContent("");
    setStreamingSources([]);
    setIsStreaming(false);
    loadConversations();
  };

  return (
    <div className="flex h-screen">
      <ChatSidebar
        conversations={conversations}
        activeId={activeConversationId}
        onSelect={handleSelectConversation}
        onNew={handleNewChat}
      />
      <div className="flex flex-1 flex-col">
        <ChatArea
          messages={messages}
          streamingContent={streamingContent}
          streamingSources={streamingSources}
        />
        <ChatInput onSend={handleSend} disabled={isStreaming} />
      </div>
    </div>
  );
}
