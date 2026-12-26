import { useEffect, useState } from 'react';
import { Layers, Loader2, ShieldCheck } from 'lucide-react';
import { DashboardLayout } from '../components/DashboardLayout';
import { StatusBadge } from '../components/StatusBadge';
import { apiClient } from '../lib/api';

interface MultimodalItem {
  id: number;
  source_type: string;
  status: string;
  fusion_method: string;
  visual_weight: number;
  audio_weight: number;
  combined_fake_probability: number | null;
  combined_real_probability: number | null;
  prediction_label: string | null;
  verdict_text: string | null;
  av_consistency: string | null;
  details: { visual?: Record<string, unknown>; audio?: Record<string, unknown>; extracted_video_audio?: boolean } | null;
  limitations_note: string;
  created_at: string;
}

export function MultimodalPage() {
  const [imageFile, setImageFile] = useState<File | null>(null);
  const [videoFile, setVideoFile] = useState<File | null>(null);
  const [audioFile, setAudioFile] = useState<File | null>(null);
  const [wVisual, setWVisual] = useState(0.6);
  const [wAudio, setWAudio] = useState(0.4);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [latest, setLatest] = useState<MultimodalItem | null>(null);
  const [history, setHistory] = useState<MultimodalItem[]>([]);

  const loadHistory = async () => {
    const res = await apiClient.get<MultimodalItem[]>('/multimodal');
    setHistory(res.data);
  };

  useEffect(() => {
    loadHistory().catch(() => setHistory([]));
  }, []);

  const submit = async () => {
    if (!imageFile && !videoFile && !audioFile) {
      setError('Select at least an image, video, or audio file.');
      return;
    }
    setError(null);
    setBusy(true);
    try {
      const fd = new FormData();
      if (imageFile) fd.append('image_file', imageFile);
      if (videoFile) fd.append('video_file', videoFile);
      if (audioFile) fd.append('audio_file', audioFile);
      fd.append('visual_weight', String(wVisual));
      fd.append('audio_weight', String(wAudio));
      const res = await apiClient.post<MultimodalItem>('/multimodal/analyze', fd, {
        headers: { 'Content-Type': 'multipart/form-data' },
      });
      setLatest(res.data);
      await loadHistory();
    } catch (err: unknown) {
      setError((err as { response?: { data?: { detail?: string } } })?.response?.data?.detail || 'Multimodal analysis failed.');
    } finally {
      setBusy(false);
    }
  };

  return (
    <DashboardLayout>
      <div className="space-y-6">
        <div>
          <h1 className="flex items-center gap-2 text-2xl font-bold text-white">
            <Layers className="h-6 w-6 text-violet-400" /> Multimodal Deepfake Detection
          </h1>
          <p className="text-sm text-slate-400">
            Combine image/video visual inference (ViT) with audio anti-spoofing (Wav2Vec2 ASVspoof) using documented weighted probability fusion.
          </p>
        </div>

        {error && <div className="rounded-xl border border-rose-500/30 bg-rose-500/10 p-3 text-xs text-rose-200">{error}</div>}

        <div className="cyber-card space-y-5 p-6">
          <div className="grid gap-4 md:grid-cols-3">
            <label className="rounded-xl border border-navy-700 bg-navy-950 p-4 text-xs">
              <span className="font-semibold text-indigo-300">Image (optional)</span>
              <input type="file" accept=".jpg,.jpeg,.png,.webp" className="mt-2 block w-full text-[11px] text-slate-300" onChange={(e) => { setImageFile(e.target.files?.[0] || null); setVideoFile(null); }} />
            </label>
            <label className="rounded-xl border border-navy-700 bg-navy-950 p-4 text-xs">
              <span className="font-semibold text-violet-300">Video (optional, extracts audio)</span>
              <input type="file" accept=".mp4,.mov,.avi" className="mt-2 block w-full text-[11px] text-slate-300" onChange={(e) => { setVideoFile(e.target.files?.[0] || null); setImageFile(null); }} />
            </label>
            <label className="rounded-xl border border-navy-700 bg-navy-950 p-4 text-xs">
              <span className="font-semibold text-cyan-300">Audio WAV/MP3 (optional)</span>
              <input type="file" accept=".wav,.mp3" className="mt-2 block w-full text-[11px] text-slate-300" onChange={(e) => setAudioFile(e.target.files?.[0] || null)} />
            </label>
          </div>

          <div className="grid gap-4 sm:grid-cols-2 text-xs">
            <div>
              <p className="mb-1 text-slate-300">Visual Weight: <span className="font-mono text-indigo-300">{wVisual.toFixed(2)}</span></p>
              <input type="range" min={0.1} max={1} step={0.05} value={wVisual} onChange={(e) => setWVisual(Number(e.target.value))} className="w-full accent-indigo-500" />
            </div>
            <div>
              <p className="mb-1 text-slate-300">Audio Weight: <span className="font-mono text-cyan-300">{wAudio.toFixed(2)}</span></p>
              <input type="range" min={0.1} max={1} step={0.05} value={wAudio} onChange={(e) => setWAudio(Number(e.target.value))} className="w-full accent-cyan-400" />
            </div>
          </div>

          <button type="button" disabled={busy} onClick={submit} className="inline-flex items-center gap-2 rounded-xl bg-cyber-gradient px-5 py-2.5 text-sm font-semibold text-white disabled:opacity-50">
            {busy ? <Loader2 className="h-4 w-4 animate-spin" /> : <ShieldCheck className="h-4 w-4" />}
            {busy ? 'Running Multimodal Fusion...' : 'Run Multimodal Analysis'}
          </button>
        </div>

        {latest && (
          <div className="cyber-card space-y-4 p-6">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <h2 className="text-lg font-bold text-white">{latest.verdict_text}</h2>
              <StatusBadge status={latest.status} predictionLabel={latest.prediction_label} />
            </div>
            <p className="font-mono text-xs text-slate-400">
              Fusion: {latest.fusion_method} &bull; Consistency: <span className="text-cyan-300">{latest.av_consistency}</span>
            </p>
            <div className="grid gap-3 sm:grid-cols-2 text-xs">
              <div className="rounded-xl bg-navy-950 p-3">
                <p className="text-slate-500">Visual Output</p>
                <pre className="mt-1 overflow-x-auto font-mono text-[11px] text-indigo-200">{JSON.stringify(latest.details?.visual ?? 'N/A', null, 2)}</pre>
              </div>
              <div className="rounded-xl bg-navy-950 p-3">
                <p className="text-slate-500">Audio Output</p>
                <pre className="mt-1 overflow-x-auto font-mono text-[11px] text-cyan-200">{JSON.stringify(latest.details?.audio ?? 'N/A', null, 2)}</pre>
              </div>
            </div>
            <p className="text-xs text-slate-400">{latest.limitations_note}</p>
          </div>
        )}

        <div className="cyber-card overflow-hidden">
          <div className="border-b border-navy-700 px-6 py-4 font-semibold text-white">Recent Multimodal Runs</div>
          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs">
              <thead className="bg-navy-950/70 text-slate-400">
                <tr>
                  <th className="px-5 py-3">ID</th><th className="px-5 py-3">Source</th><th className="px-5 py-3">Verdict</th><th className="px-5 py-3">Fake Prob</th><th className="px-5 py-3">Consistency</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-navy-800">
                {history.map((h) => (
                  <tr key={h.id}>
                    <td className="px-5 py-2.5 font-mono text-slate-400">#{h.id}</td>
                    <td className="px-5 py-2.5 text-slate-300">{h.source_type}</td>
                    <td className="px-5 py-2.5"><StatusBadge status={h.status} predictionLabel={h.prediction_label} /></td>
                    <td className="px-5 py-2.5 font-mono text-slate-200">{h.combined_fake_probability !== null ? `${(h.combined_fake_probability * 100).toFixed(1)}%` : '—'}</td>
                    <td className="px-5 py-2.5 font-mono text-cyan-300">{h.av_consistency}</td>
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
