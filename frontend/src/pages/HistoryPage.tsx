import { useCallback, useEffect, useState } from 'react';
import { Link } from 'react-router-dom';
import { Eye, FileText, Search, Trash2 } from 'lucide-react';
import { DashboardLayout } from '../components/DashboardLayout';
import { StatusBadge } from '../components/StatusBadge';
import { apiClient, buildAuthMediaUrl } from '../lib/api';
import type { DetectionListResponse, DetectionResult, ReportItem } from '../types';

export function HistoryPage() {
  const [items, setItems] = useState<DetectionResult[]>([]);
  const [total, setTotal] = useState(0);
  const [search, setSearch] = useState('');
  const [mediaType, setMediaType] = useState('');
  const [prediction, setPrediction] = useState('');
  const [dateFrom, setDateFrom] = useState('');
  const [dateTo, setDateTo] = useState('');
  const [loading, setLoading] = useState(true);

  const loadHistory = useCallback(async () => {
    setLoading(true);
    try {
      const params: Record<string, string> = { page_size: '50' };
      if (search.trim()) params.search = search.trim();
      if (mediaType) params.media_type = mediaType;
      if (prediction) params.prediction_label = prediction;
      if (dateFrom) params.date_from = dateFrom;
      if (dateTo) params.date_to = dateTo;
      const res = await apiClient.get<DetectionListResponse>('/detections', { params });
      setItems(res.data.items);
      setTotal(res.data.total);
    } finally {
      setLoading(false);
    }
  }, [search, mediaType, prediction, dateFrom, dateTo]);

  useEffect(() => {
    loadHistory();
  }, [loadHistory]);

  const remove = async (id: number) => {
    if (!window.confirm('Delete this detection record and its generated files?')) return;
    await apiClient.delete(`/detections/${id}`);
    loadHistory();
  };

  const generateReport = async (id: number) => {
    const res = await apiClient.post<ReportItem>(`/detections/${id}/report`);
    window.open(buildAuthMediaUrl(res.data.download_url), '_blank', 'noopener,noreferrer');
    loadHistory();
  };

  return (
    <DashboardLayout>
      <div className="space-y-6">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div>
            <h1 className="text-2xl font-bold text-white">Detection History</h1>
            <p className="text-sm text-slate-400">
              Showing {items.length} of {total} personal analysis records
            </p>
          </div>
        </div>

        <div className="cyber-card grid gap-3 p-4 sm:grid-cols-2 lg:grid-cols-6">
          <div className="relative lg:col-span-2">
            <Search className="absolute left-3 top-2.5 h-4 w-4 text-slate-500" />
            <input
              value={search}
              onChange={(e) => setSearch(e.target.value)}
              placeholder="Search filename or model..."
              className="w-full rounded-xl border border-navy-700 bg-navy-950 py-2 pl-9 pr-3 text-sm text-white outline-none focus:border-indigo-500"
            />
          </div>
          <select
            value={mediaType}
            onChange={(e) => setMediaType(e.target.value)}
            className="rounded-xl border border-navy-700 bg-navy-950 px-3 py-2 text-sm text-white outline-none"
          >
            <option value="">All Media</option>
            <option value="image">Images</option>
            <option value="video">Videos</option>
            <option value="audio">Audio</option>
          </select>
          <select
            value={prediction}
            onChange={(e) => setPrediction(e.target.value)}
            className="rounded-xl border border-navy-700 bg-navy-950 px-3 py-2 text-sm text-white outline-none"
          >
            <option value="">All Classifications</option>
            <option value="real">Authentic</option>
            <option value="fake">Manipulated</option>
          </select>
          <input
            type="date"
            value={dateFrom}
            onChange={(e) => setDateFrom(e.target.value)}
            title="From date"
            className="rounded-xl border border-navy-700 bg-navy-950 px-3 py-2 text-xs text-white outline-none"
          />
          <input
            type="date"
            value={dateTo}
            onChange={(e) => setDateTo(e.target.value)}
            title="To date"
            className="rounded-xl border border-navy-700 bg-navy-950 px-3 py-2 text-xs text-white outline-none"
          />
        </div>

        <div className="cyber-card overflow-hidden">
          {loading ? (
            <p className="p-8 text-center text-sm text-slate-400">Loading history...</p>
          ) : items.length === 0 ? (
            <p className="p-10 text-center text-sm text-slate-500">
              No matching records found.
            </p>
          ) : (
            <div className="overflow-x-auto">
              <table className="w-full text-left text-xs">
                <thead className="bg-navy-950/70 text-slate-400">
                  <tr>
                    <th className="px-5 py-3">ID</th>
                    <th className="px-5 py-3">File</th>
                    <th className="px-5 py-3">Type</th>
                    <th className="px-5 py-3">Model</th>
                    <th className="px-5 py-3">Result</th>
                    <th className="px-5 py-3">Confidence</th>
                    <th className="px-5 py-3 text-right">Actions</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-navy-800">
                  {items.map((det) => (
                    <tr key={det.id} className="hover:bg-navy-800/40">
                      <td className="px-5 py-3 font-mono text-slate-400">#{det.id}</td>
                      <td className="px-5 py-3 font-medium text-white">
                        {det.original_filename || 'media'}
                      </td>
                      <td className="px-5 py-3 uppercase text-slate-400">{det.media_type}</td>
                      <td className="px-5 py-3 font-mono text-slate-300">{det.model_name}</td>
                      <td className="px-5 py-3">
                        <StatusBadge
                          status={det.status}
                          predictionLabel={det.prediction_label}
                        />
                      </td>
                      <td className="px-5 py-3 font-mono text-slate-300">
                        {det.confidence_score !== null
                          ? `${(det.confidence_score * 100).toFixed(1)}%`
                          : '—'}
                      </td>
                      <td className="px-5 py-3">
                        <div className="flex items-center justify-end gap-2">
                          <Link
                            to={`/results/${det.id}`}
                            className="rounded-lg border border-navy-700 p-1.5 text-slate-300 hover:border-indigo-500 hover:text-indigo-300"
                            title="View result"
                          >
                            <Eye className="h-3.5 w-3.5" />
                          </Link>
                          <button
                            onClick={() => generateReport(det.id)}
                            className="rounded-lg border border-navy-700 p-1.5 text-slate-300 hover:border-cyan-500 hover:text-cyan-300"
                            title="Download PDF report"
                          >
                            <FileText className="h-3.5 w-3.5" />
                          </button>
                          <button
                            onClick={() => remove(det.id)}
                            className="rounded-lg border border-navy-700 p-1.5 text-slate-400 hover:border-rose-500 hover:text-rose-300"
                            title="Delete record"
                          >
                            <Trash2 className="h-3.5 w-3.5" />
                          </button>
                        </div>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </div>
      </div>
    </DashboardLayout>
  );
}
