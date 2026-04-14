"use client";

import { useEffect, useState, useCallback } from "react";
import Link from "next/link";
import UploadArea from "@/components/documents/UploadArea";
import DocumentTable from "@/components/documents/DocumentTable";
import { DocumentInfo } from "@/lib/types";
import { fetchDocuments } from "@/lib/api";

export default function DocumentsPage() {
  const [documents, setDocuments] = useState<DocumentInfo[]>([]);

  const loadDocuments = useCallback(async () => {
    const data = await fetchDocuments();
    setDocuments(data.documents);
  }, []);

  useEffect(() => {
    loadDocuments();
  }, [loadDocuments]);

  return (
    <div className="max-w-4xl mx-auto p-8">
      <div className="flex items-center justify-between mb-8">
        <h1 className="text-2xl font-bold">Documents</h1>
        <Link href="/" className="text-blue-600 hover:underline text-sm">
          Back to Chat
        </Link>
      </div>
      <UploadArea onUploadComplete={loadDocuments} />
      <div className="mt-8">
        <DocumentTable documents={documents} onRefresh={loadDocuments} />
      </div>
    </div>
  );
}
