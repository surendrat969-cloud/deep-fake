import { useEffect, useState } from 'react';
import { Link } from 'react-router-dom';
import { Download, Files, Loader2, RefreshCw, Upload } from 'lucide-react';
import { DashboardLayout } from '../components/DashboardLayout';
import { StatusBadge } from '../components/StatusBadge';
import { apiClient, buildAuthMediaUrl } from '../lib/api';

interface BulkItem {
  id: number;
  original_filename: string;
  detection_id: number | null;
  status: string;
  prediction_label: string | null;
  confidence_score: number | null;
  error_message: string | null;
}

interface BulkBatch {
  id: number;
  batch_code: string;
  model_name: string;
  status: string;
  total_files: number;
  completed_files: number;
  failed_files: number;
  progress_percent: number;
  csv_url: string;
  pdf_url: string;
  items: BulkItem[];
}

export function BulkDetectionPage() {
  const [files, setFiles] = useState<FileList | null>(null);
  const [batch, setBatch] = useState<BulkBatch | null>(null);
  const [batches, setBatches] = useState<BulkBatch[]>([]);
  const [filter, setFilter] = useState('');
  const [busy, setBusy] = useState(false);

  const loadList = async () => {
    const res = await apiClient.get<BulkBatch[]>('/bulk');
    setBatches(res.data);
  };

  useEffect(() => {
    loadList().catch(() => setBatches([]));
  }, []);

  useEffect(() => {
    if (!batch || !['pending', 'processing'].includes(batch.status)) return;
    const t = window.setInterval(async () => {
      const res = await apiClient.get<BulkBatch>(`/bulk/${batch.id}`);
      setBatch(res.data);
      if (!['pending', 'processing'].includes(res.data.status)) loadList();
    }, 1500);
    return () => window.clearInterval(t);
  }, [batch]);

  const startBulk = async () => {
    if (!files || files.length === 0) return;
    setBusy(true);
    try {
      const fd = new FormData();
      Array.from(files).forEach((f) => fd.append('files', f));
      const res = await apiClient.post<BulkBatch>('/bulk/upload', fd, {
        headers: { 'Content-Type': 'multipart/form-data' },
      });
      setBatch(res.data);
    } finally {
      setBusy(false);
    }
  };

  const retryFailed = async () => {
    if (!batch) return;
    const res = await apiClient.post<BulkBatch>(`/bulk/${batch.id}/retry-failed`);
    setBatch(res.data);
  };

  const visibleItems = (batch?.items || []).filter((it) => !filter || it.prediction_label === filter || it.status === filter);

  return (
    <DashboardLayout>
      <div className="space-y-6">
        <div>
          <h1 className="flex items-center gap-2 text-2xl font-bold text-white">
            <Files className="h-6 w-6 text-cyan-400" /> Bulk Media Detection
          </h1>
          <p className="text-sm text-slate-400">
            Upload up to 20 images per batch for background processing, retry failed items, and export combined CSV or PDF summaries.
          </p>
        </div>

        <div className="cyber-card flex flex-wrap items-center gap-4 p-6">
          <label className="inline-flex cursor-pointer items-center gap-2 rounded-xl border border-navy-700 bg-navy-950 px-4 py-2.5 text-xs text-slate-200">
            <Upload className="h-4 w-4 text-cyan-400" />
            {files ? `${files.length} image(s) selected` : 'Select multiple images (max 20)'}
            <input type="file" multiple accept=".jpg,.jpeg,.png,.webp" className="hidden" onChange={(e) => setFiles(e.target.files)} />
          </label>
          <button type="button" disabled={!files || busy} onClick={startBulk} className="inline-flex items-center gap-2 rounded-xl bg-cyber-gradient px-5 py-2.5 text-xs font-semibold text-white disabled:opacity-50">
            {busy ? <Loader2 className="h-4 w-4 animate-spin" /> : <Files className="h-4 w-4" />}
            Start Bulk Analysis
          </button>
        </div>

        {batch && (
          <div className="cyber-card space-y-4 p-6">
            <div className="flex flex-wrap items-center justify-between gap-3">
              <div>
                <p className="font-mono text-sm font-bold text-white">{batch.batch_code}</p>
                <p className="text-xs text-slate-400">
                  Progress: {batch.progress_percent}% &bull; Done: {batch.completed_files} &bull; Failed: {batch.failed_files}
                </p>
              </div>
              <div className="flex flex-wrap items-center gap-2">
                <select value={filter} onChange={(e) => setFilter(e.target.value)} className="rounded-lg border border-navy-700 bg-navy-950 px-2.5 py-1.5 text-xs text-white">
                  <option value="">All Items</option><option value="real">Authentic</option><option value="fake">Manipulated</option><option value="failed">Failed</option>
                </select>
                {batch.failed_files > 0 && (
                  <button onClick={retryFailed} className="inline-flex items-center gap-1 rounded-lg border border-amber-500/40 bg-amber-500/15 px-3 py-1.5 text-xs text-amber-200">
                    <RefreshCw className="h-3.5 w-3.5" /> Retry Failed
                  </button>
                )}
                <a href={buildAuthMediaUrl(batch.csv_url)} className="inline-flex items-center gap-1 rounded-lg border border-cyan-500/40 bg-cyan-500/15 px-3 py-1.5 text-xs text-cyan-200"><Download className="h-3.5 w-3.5" /> CSV</a>
                <a href={buildAuthMediaUrl(batch.pdf_url)} target="_blank" rel="noreferrer" className="inline-flex items-center gap-1 rounded-lg border border-indigo-500/40 bg-indigo-500/15 px-3 py-1.5 text-xs text-indigo-200"><Download className="h-3.5 w-3.5" /> PDF</a>
              </div>
            </div>
            <div className="h-2 overflow-hidden rounded-full bg-navy-800">
              <div className="h-full bg-cyber-gradient transition-all" style={{ width: `${batch.progress_percent}%` }} />
            </div>
            <div className="overflow-x-auto">
              <table className="w-full text-left text-xs">
                <thead className="bg-navy-950/70 text-slate-400">
                  <tr><th className="px-4 py-2.5">File</th><th className="px-4 py-2.5">Status / Verdict</th><th className="px-4 py-2.5">Confidence</th><th className="px-4 py-2.5">Link</th></tr>
                </thead>
                <tbody className="divide-y divide-navy-800">
                  {visibleItems.map((it) => (
                    <tr key={it.id}>
                      <td className="px-4 py-2 text-white">{it.original_filename}</td>
                      <td className="px-4 py-2"><StatusBadge status={it.status} predictionLabel={it.prediction_label} /></td>
                      <td className="px-4 py-2 font-mono text-slate-300">{it.confidence_score !== null ? `${(it.confidence_score * 100).toFixed(1)}%` : (it.error_message || '—')}</td>
                      <td className="px-4 py-2">{it.detection_id ? <Link to={`/results/${it.detection_id}`} className="text-indigo-400 hover:underline">Result #{it.detection_id}</Link> : '—'}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        )}

        {batches.length > 0 && (
          <div className="cyber-card overflow-hidden">
            <div className="border-b border-navy-700 px-6 py-3 font-semibold text-white">Past Bulk Batches</div>
            <div className="divide-y divide-navy-800">
              {batches.map((b) => (
                <button key={b.id} onClick={() => setBatch(b)} className="flex w-full items-center justify-between px-6 py-3 text-left text-xs hover:bg-navy-800/30">
                  <span className="font-mono text-indigo-300">{b.batch_code}</span>
                  <span className="text-slate-400">{b.completed_files}/{b.total_files} done ({b.status})</span>
                </button>
              ))}
            </div>
          </div>
        )}
      </div>
    </DashboardLayout>
  );
}
