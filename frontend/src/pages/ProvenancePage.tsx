import { useEffect, useState } from 'react';
import { FileCheck2, Info, Loader2, Upload } from 'lucide-react';
import { DashboardLayout } from '../components/DashboardLayout';
import { apiClient } from '../lib/api';

interface ProvenanceItem {
  id: number;
  original_filename: string;
  media_format: string;
  file_size_bytes: number;
  sha256_hash: string;
  credential_status: 'valid' | 'invalid' | 'unavailable' | 'unsupported' | string;
  c2pa_detected: boolean;
  signature_verified: boolean;
  summary: string;
  details: Record<string, unknown> | null;
  disclaimer: string;
  created_at: string;
}

export function ProvenancePage() {
  const [file, setFile] = useState<File | null>(null);
  const [busy, setBusy] = useState(false);
  const [latest, setLatest] = useState<ProvenanceItem | null>(null);
  const [history, setHistory] = useState<ProvenanceItem[]>([]);

  const load = async () => {
    const res = await apiClient.get<ProvenanceItem[]>('/provenance');
    setHistory(res.data);
  };

  useEffect(() => {
    load().catch(() => setHistory([]));
  }, []);

  const verify = async () => {
    if (!file) return;
    setBusy(true);
    try {
      const fd = new FormData();
      fd.append('file', file);
      const res = await apiClient.post<ProvenanceItem>('/provenance/verify', fd, {
        headers: { 'Content-Type': 'multipart/form-data' },
      });
      setLatest(res.data);
      await load();
    } finally {
      setBusy(false);
    }
  };

  const badgeStyle = (s: string) => {
    if (s === 'valid') return 'bg-emerald-500/15 text-emerald-300 border-emerald-500/30';
    if (s === 'invalid') return 'bg-rose-500/15 text-rose-300 border-rose-500/30';
    if (s === 'unsupported') return 'bg-amber-500/15 text-amber-300 border-amber-500/30';
    return 'bg-navy-800 text-slate-300 border-navy-600';
  };

  return (
    <DashboardLayout>
      <div className="space-y-6">
        <div>
          <h1 className="flex items-center gap-2 text-2xl font-bold text-white">
            <FileCheck2 className="h-6 w-6 text-emerald-400" /> Media Authenticity &amp; Provenance Verification
          </h1>
          <p className="text-sm text-slate-400">
            Inspect JPEG APP11 JUMBF, PNG caBX, MP4/MOV C2PA UUID boxes, XMP editing metadata, and SHA-256 hashes.
          </p>
        </div>

        <div className="cyber-card flex flex-wrap items-center gap-4 p-6">
          <label className="inline-flex cursor-pointer items-center gap-2 rounded-xl border border-navy-700 bg-navy-950 px-4 py-2.5 text-xs text-slate-200 hover:border-emerald-500/50">
            <Upload className="h-4 w-4 text-emerald-400" />
            {file ? file.name : 'Choose image, video, or audio file'}
            <input type="file" className="hidden" onChange={(e) => setFile(e.target.files?.[0] || null)} />
          </label>
          <button type="button" disabled={!file || busy} onClick={verify} className="inline-flex items-center gap-2 rounded-xl bg-cyber-gradient px-5 py-2.5 text-xs font-semibold text-white disabled:opacity-50">
            {busy ? <Loader2 className="h-4 w-4 animate-spin" /> : <FileCheck2 className="h-4 w-4" />}
            {busy ? 'Inspecting...' : 'Verify Provenance'}
          </button>
        </div>

        {latest && (
          <div className="cyber-card space-y-4 p-6">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <h2 className="text-lg font-semibold text-white">{latest.original_filename}</h2>
              <span className={`rounded-full border px-3 py-1 text-xs font-semibold uppercase ${badgeStyle(latest.credential_status)}`}>
                Status: {latest.credential_status}
              </span>
            </div>
            <p className="text-sm text-slate-300">{latest.summary}</p>
            <div className="grid gap-3 sm:grid-cols-3 text-xs">
              <div className="rounded-xl bg-navy-950 p-3"><p className="text-slate-500">Format</p><p className="font-mono text-white">{latest.media_format}</p></div>
              <div className="rounded-xl bg-navy-950 p-3"><p className="text-slate-500">C2PA Marker</p><p className="font-mono text-white">{latest.c2pa_detected ? 'Detected' : 'Not found'}</p></div>
              <div className="rounded-xl bg-navy-950 p-3"><p className="text-slate-500">SHA-256</p><p className="truncate font-mono text-cyan-300" title={latest.sha256_hash}>{latest.sha256_hash}</p></div>
            </div>
            <div className="flex items-start gap-2 rounded-xl border border-indigo-500/20 bg-navy-950/80 p-3 text-xs text-slate-300">
              <Info className="mt-0.5 h-4 w-4 shrink-0 text-cyan-400" />
              <p>{latest.disclaimer}</p>
            </div>
          </div>
        )}

        <div className="cyber-card overflow-hidden">
          <div className="border-b border-navy-700 px-6 py-4 font-semibold text-white">Verification History</div>
          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs">
              <thead className="bg-navy-950/70 text-slate-400">
                <tr><th className="px-5 py-3">File</th><th className="px-5 py-3">Format</th><th className="px-5 py-3">Status</th><th className="px-5 py-3">C2PA</th></tr>
              </thead>
              <tbody className="divide-y divide-navy-800">
                {history.map((h) => (
                  <tr key={h.id}>
                    <td className="px-5 py-2.5 text-white">{h.original_filename}</td>
                    <td className="px-5 py-2.5 font-mono text-slate-400">{h.media_format}</td>
                    <td className="px-5 py-2.5"><span className={`rounded-full border px-2 py-0.5 text-[10px] uppercase ${badgeStyle(h.credential_status)}`}>{h.credential_status}</span></td>
                    <td className="px-5 py-2.5 font-mono text-slate-300">{h.c2pa_detected ? 'Yes' : 'No'}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      </div>
    </DashboardLayout>
  );
}
