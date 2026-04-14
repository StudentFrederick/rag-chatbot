"use client";

import { DocumentInfo } from "@/lib/types";
import { deleteDocument } from "@/lib/api";

interface DocumentTableProps {
  documents: DocumentInfo[];
  onRefresh: () => void;
}

const STATUS_DISPLAY = {
  processing: { label: "Processing", className: "text-yellow-600" },
  indexed: { label: "Indexed", className: "text-green-600" },
  failed: { label: "Failed", className: "text-red-600" },
};

export default function DocumentTable({ documents, onRefresh }: DocumentTableProps) {
  const handleDelete = async (id: string) => {
    await deleteDocument(id);
    onRefresh();
  };

  if (documents.length === 0) {
    return <p className="text-gray-400 text-center py-8">No documents uploaded yet.</p>;
  }

  return (
    <table className="w-full text-sm">
      <thead>
        <tr className="border-b dark:border-gray-700 text-left text-gray-500">
          <th className="pb-2 font-medium">Name</th>
          <th className="pb-2 font-medium">Format</th>
          <th className="pb-2 font-medium">Status</th>
          <th className="pb-2 font-medium">Chunks</th>
          <th className="pb-2 font-medium">Date</th>
          <th className="pb-2 font-medium"></th>
        </tr>
      </thead>
      <tbody>
        {documents.map((doc) => {
          const status = STATUS_DISPLAY[doc.status];
          return (
            <tr key={doc.id} className="border-b dark:border-gray-800">
              <td className="py-3">{doc.filename}</td>
              <td className="py-3 uppercase">{doc.format}</td>
              <td className={`py-3 ${status.className}`}>{status.label}</td>
              <td className="py-3">{doc.chunk_count}</td>
              <td className="py-3">{new Date(doc.created_at).toLocaleDateString()}</td>
              <td className="py-3">
                <button
                  onClick={() => handleDelete(doc.id)}
                  className="text-red-500 hover:text-red-700 text-xs"
                >
                  Delete
                </button>
              </td>
            </tr>
          );
        })}
      </tbody>
    </table>
  );
}
