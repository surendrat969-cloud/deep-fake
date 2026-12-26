import { useEffect, useState } from 'react';
import { Activity, Loader2, Upload } from 'lucide-react';
import { Bar, BarChart, CartesianGrid, Cell, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts';
import { DashboardLayout } from '../components/DashboardLayout';
import { apiClient } from '../lib/api';

interface RobustnessItem {
  id: number;
  media_type: string;
  model_name: string;
  original_prediction: string | null;
  original_confidence: number | null;
  flip_rate: number;
  max_confidence_drop: number;
  summary: string;
  results: {
    tests?: Array<{ label: string; prediction_label: string; confidence_score: number; fake_probability: number; flipped: boolean }>;
    limitations?: string;
  } | null;
  created_at: string;
}

export function RobustnessPage() {
  const [file, setFile] = useState<File | null>(null);
  const [mode, setMode] = useState<'image' | 'audio'>('image');
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [latest, setLatest] = useState<RobustnessItem | null>(null);

  useEffect(() => {
    apiClient.get<RobustnessItem[]>('/robustness').then((r) => setLatest(r.data[0] || null)).catch(() => null);
  }, []);

  const run = async () => {
    if (!file) return;
    setError(null);
    setBusy(true);
    try {
      const fd = new FormData();
      fd.append('file', file);
      const endpoint = mode === 'image' ? '/robustness/test-image' : '/robustness/test-audio';
      const res = await apiClient.post<RobustnessItem>(endpoint, fd, {
        headers: { 'Content-Type': 'multipart/form-data' },
      });
      setLatest(res.data);
    } catch (err: unknown) {
      setError((err as { response?: { data?: { detail?: string } } })?.response?.data?.detail || 'Robustness test failed.');
    } finally {
      setBusy(false);
    }
  };

  const chartData = (latest?.results?.tests || []).map((t) => ({
    name: t.label,
    fakePct: Number((t.fake_probability * 100).toFixed(1)),
    flipped: t.flipped,
  }));

  return (
    <DashboardLayout>
      <div className="space-y-6">
        <div>
          <h1 className="flex items-center gap-2 text-2xl font-bold text-white">
            <Activity className="h-6 w-6 text-amber-400" /> Model Robustness Testing
          </h1>
          <p className="text-sm text-slate-400">
            Test sensitivity to JPEG compression, resizing, noise, blur, brightness/contrast (images), or noise &amp; low-pass filtering (audio).
          </p>
        </div>

        {error && <div className="rounded-xl border border-rose-500/30 bg-rose-500/10 p-3 text-xs text-rose-200">{error}</div>}

        <div className="cyber-card flex flex-wrap items-center gap-3 p-6">
          <select value={mode} onChange={(e) => { setMode(e.target.value as 'image' | 'audio'); setFile(null); }} className="rounded-xl border border-navy-700 bg-navy-950 px-3 py-2 text-xs text-white">
            <option value="image">Image Perturbation Suite (9 tests)</option>
            <option value="audio">Audio Perturbation Suite (4 tests)</option>
          </select>
          <label className="inline-flex cursor-pointer items-center gap-2 rounded-xl border border-navy-700 bg-navy-950 px-4 py-2 text-xs text-slate-200">
            <Upload className="h-4 w-4 text-amber-400" />
            {file ? file.name : `Choose ${mode}`}
            <input type="file" accept={mode === 'image' ? '.jpg,.jpeg,.png,.webp' : '.wav,.mp3'} className="hidden" onChange={(e) => setFile(e.target.files?.[0] || null)} />
          </label>
          <button type="button" disabled={!file || busy} onClick={run} className="inline-flex items-center gap-2 rounded-xl bg-cyber-gradient px-5 py-2 text-xs font-semibold text-white disabled:opacity-50">
            {busy ? <Loader2 className="h-4 w-4 animate-spin" /> : <Activity className="h-4 w-4" />}
            {busy ? 'Testing...' : 'Run Robustness Test'}
          </button>
        </div>

        {latest && (
          <div className="cyber-card space-y-4 p-6">
            <p className="text-sm font-medium text-white">{latest.summary}</p>
            <div className="grid gap-3 sm:grid-cols-3 text-xs">
              <div className="rounded-xl bg-navy-950 p-3"><p className="text-slate-500">Original Prediction</p><p className="font-mono text-white uppercase">{latest.original_prediction} ({((latest.original_confidence || 0) * 100).toFixed(1)}%)</p></div>
              <div className="rounded-xl bg-navy-950 p-3"><p className="text-slate-500">Flip Rate</p><p className="font-mono text-amber-300">{(latest.flip_rate * 100).toFixed(1)}%</p></div>
              <div className="rounded-xl bg-navy-950 p-3"><p className="text-slate-500">Max Confidence Drop</p><p className="font-mono text-rose-300">{(latest.max_confidence_drop * 100).toFixed(1)}%</p></div>
            </div>
            {chartData.length > 0 && (
              <div className="h-64 w-full">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart data={chartData}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#1a274d" />
                    <XAxis dataKey="name" stroke="#94a3b8" fontSize={10} angle={-15} textAnchor="end" height={55} />
                    <YAxis stroke="#94a3b8" fontSize={11} domain={[0, 100]} unit="%" />
                    <Tooltip contentStyle={{ backgroundColor: '#0b1124', borderColor: '#1a274d', borderRadius: '12px' }} />
                    <Bar dataKey="fakePct" name="P(Fake) %">
                      {chartData.map((entry, idx) => (
                        <Cell key={idx} fill={entry.flipped ? '#f59e0b' : '#6366f1'} />
                      ))}
                    </Bar>
                  </BarChart>
                </ResponsiveContainer>
              </div>
            )}
          </div>
        )}
      </div>
    </DashboardLayout>
  );
}
