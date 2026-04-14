"use client";

import { useState } from "react";
import { Source } from "@/lib/types";

export default function SourceCitation({ sources }: { sources: Source[] }) {
  const [expanded, setExpanded] = useState(false);

  if (!sources || sources.length === 0) return null;

  return (
    <div className="mt-2">
      <button
        onClick={() => setExpanded(!expanded)}
        className="text-sm text-blue-600 dark:text-blue-400 hover:underline"
      >
        {expanded ? "Hide" : "Show"} {sources.length} source{sources.length > 1 ? "s" : ""}
      </button>
      {expanded && (
        <ul className="mt-1 space-y-1">
          {sources.map((source, i) => (
            <li key={i} className="text-xs text-gray-500 dark:text-gray-400 bg-gray-100 dark:bg-gray-800 rounded px-2 py-1">
              {source.filename} (relevance: {(source.score * 100).toFixed(0)}%)
            </li>
          ))}
        </ul>
      )}
    </div>
  );
}
