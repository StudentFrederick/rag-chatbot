"use client";

import Link from "next/link";
import { Conversation } from "@/lib/types";

interface ChatSidebarProps {
  conversations: Conversation[];
  activeId: string | null;
  onSelect: (id: string) => void;
  onNew: () => void;
}

export default function ChatSidebar({ conversations, activeId, onSelect, onNew }: ChatSidebarProps) {
  return (
    <div className="w-64 border-r dark:border-gray-700 bg-gray-50 dark:bg-gray-900 flex flex-col h-full">
      <div className="p-4">
        <button
          onClick={onNew}
          className="w-full rounded-lg border dark:border-gray-600 px-4 py-2 text-sm hover:bg-gray-100 dark:hover:bg-gray-800"
        >
          + New Chat
        </button>
      </div>
      <div className="flex-1 overflow-y-auto">
        {conversations.map((conv) => (
          <button
            key={conv.id}
            onClick={() => onSelect(conv.id)}
            className={`w-full text-left px-4 py-3 text-sm truncate hover:bg-gray-100 dark:hover:bg-gray-800 ${
              activeId === conv.id ? "bg-gray-200 dark:bg-gray-700" : ""
            }`}
          >
            {conv.title}
          </button>
        ))}
      </div>
      <div className="border-t dark:border-gray-700 p-4">
        <Link href="/documents" className="text-sm text-gray-500 hover:text-gray-700 dark:hover:text-gray-300">
          Manage Documents
        </Link>
      </div>
    </div>
  );
}
