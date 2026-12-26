import { useEffect, useState } from 'react';
import { BarChart3, Download, Loader2, Play } from 'lucide-react';
import { Bar, BarChart, CartesianGrid, Legend, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts';
import { DashboardLayout } from '../components/DashboardLayout';
import { apiClient, buildAuthMediaUrl } from '../lib/api';

interface BenchmarkItem {
  id: number;
  name: string;
  experiment_type: string;
  summary: string;
  report_url: string;
  results: { models?: Array<Record<string, unknown>> } | null;
  created_at: string;
}

export function BenchmarksPage() {
  const [items, setItems] = useState<BenchmarkItem[]>([]);
  const [runs, setRuns] = useState(3);
  const [busy, setBusy] = useState(false);

  const load = async () => {
    const res = await apiClient.get<BenchmarkItem[]>('/benchmarks');
    setItems(res.data);
  };

  useEffect(() => {
    load().catch(() => setItems([]));
  }, []);

  const runLatency = async () => {
    setBusy(true);
    try {
      await apiClient.post('/benchmarks/latency', {
        name: `Inference Latency Probe (${runs} runs)`,
        runs_per_model: runs,
      });
      await load();
    } finally {
      setBusy(false);
    }
  };

  const latestLatency = items.find((i) => i.experiment_type === 'latency_probe');
  const latencyChartData = (latestLatency?.results?.models || [])
    .filter((m) => m.status === 'measured')
    .map((m) => ({
      name: String(m.model_name),
      mean_ms: Number(m.mean_ms || 0),
      p95_ms: Number(m.p95_ms || 0),
    }));

  return (
    <DashboardLayout>
      <div className="space-y-6">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div>
            <h1 className="flex items-center gap-2 text-2xl font-bold text-white">
              <BarChart3 className="h-6 w-6 text-indigo-400" /> Advanced Model Benchmark Testing
            </h1>
            <p className="text-sm text-slate-400">
              Real latency profiling across all available models and held-out dataset evaluation (never invents accuracy).
            </p>
          </div>
          <div className="flex items-center gap-2">
            <select value={runs} onChange={(e) => setRuns(Number(e.target.value))} className="rounded-xl border border-navy-700 bg-navy-950 px-3 py-2 text-xs text-white">
              <option value={2}>2 runs</option>
              <option value={3}>3 runs</option>
              <option value={5}>5 runs</option>
            </select>
            <button type="button" disabled={busy} onClick={runLatency} className="inline-flex items-center gap-2 rounded-xl bg-cyber-gradient px-4 py-2 text-xs font-semibold text-white disabled:opacity-50">
              {busy ? <Loader2 className="h-3.5 w-3.5 animate-spin" /> : <Play className="h-3.5 w-3.5" />}
              Run Latency Benchmark
            </button>
          </div>
        </div>

        {latencyChartData.length > 0 && (
          <div className="cyber-card p-6">
            <h2 className="mb-4 font-semibold text-white">Measured Inference Latency (ms)</h2>
            <div className="h-64 w-full">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={latencyChartData}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#1a274d" />
                  <XAxis dataKey="name" stroke="#94a3b8" fontSize={11} />
                  <YAxis stroke="#94a3b8" fontSize={11} unit=" ms" />
                  <Tooltip contentStyle={{ backgroundColor: '#0b1124', borderColor: '#1a274d', borderRadius: '12px' }} />
                  <Legend />
                  <Bar dataKey="mean_ms" fill="#3b82f6" name="Mean (ms)" radius={[4, 4, 0, 0]} />
                  <Bar dataKey="p95_ms" fill="#8b5cf6" name="P95 (ms)" radius={[4, 4, 0, 0]} />
                </BarChart>
              </ResponsiveContainer>
            </div>
          </div>
        )}

        <div className="cyber-card overflow-hidden">
          <div className="border-b border-navy-700 px-6 py-4 font-semibold text-white">Stored Benchmark Experiments</div>
          <div className="divide-y divide-navy-800">
            {items.length === 0 ? (
              <p className="p-8 text-center text-sm text-slate-500">No experiments recorded yet. Click &ldquo;Run Latency Benchmark&rdquo; above.</p>
            ) : (
              items.map((exp) => (
                <div key={exp.id} className="flex flex-wrap items-center justify-between gap-3 px-6 py-4">
                  <div>
                    <p className="font-semibold text-white">{exp.name}</p>
                    <p className="text-xs text-slate-400">{exp.summary} &bull; {new Date(exp.created_at).toLocaleString()}</p>
                  </div>
                  <a href={buildAuthMediaUrl(exp.report_url)} target="_blank" rel="noreferrer" className="inline-flex items-center gap-1.5 rounded-xl border border-indigo-500/40 bg-indigo-500/15 px-3 py-1.5 text-xs text-indigo-200 hover:bg-indigo-500/25">
                    <Download className="h-3.5 w-3.5" /> PDF Report
                  </a>
                </div>
              ))
            )}
          </div>
        </div>
      </div>
    </DashboardLayout>
  );
}
