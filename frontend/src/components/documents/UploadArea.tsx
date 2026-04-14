"use client";

import { useCallback, useState } from "react";
import { uploadDocument } from "@/lib/api";

interface UploadAreaProps {
  onUploadComplete: () => void;
}

export default function UploadArea({ onUploadComplete }: UploadAreaProps) {
  const [isDragging, setIsDragging] = useState(false);
  const [uploading, setUploading] = useState(false);

  const handleFiles = useCallback(
    async (files: FileList) => {
      setUploading(true);
      for (const file of Array.from(files)) {
        await uploadDocument(file);
      }
      setUploading(false);
      onUploadComplete();
    },
    [onUploadComplete]
  );

  const handleDrop = (e: React.DragEvent) => {
    e.preventDefault();
    setIsDragging(false);
    if (e.dataTransfer.files.length > 0) {
      handleFiles(e.dataTransfer.files);
    }
  };

  return (
    <div
      onDragOver={(e) => { e.preventDefault(); setIsDragging(true); }}
      onDragLeave={() => setIsDragging(false)}
      onDrop={handleDrop}
      className={`border-2 border-dashed rounded-lg p-8 text-center transition-colors ${
        isDragging
          ? "border-blue-500 bg-blue-50 dark:bg-blue-900/20"
          : "border-gray-300 dark:border-gray-600"
      }`}
    >
      {uploading ? (
        <p className="text-gray-500">Uploading...</p>
      ) : (
        <>
          <p className="text-gray-500 mb-2">Drag & drop files here</p>
          <p className="text-sm text-gray-400">PDF, Markdown, DOCX, HTML, TXT</p>
          <label className="mt-4 inline-block cursor-pointer rounded-lg bg-blue-600 px-4 py-2 text-sm text-white hover:bg-blue-700">
            Browse files
            <input
              type="file"
              multiple
              accept=".pdf,.md,.docx,.html,.htm,.txt"
              className="hidden"
              onChange={(e) => e.target.files && handleFiles(e.target.files)}
            />
          </label>
        </>
      )}
    </div>
  );
}
