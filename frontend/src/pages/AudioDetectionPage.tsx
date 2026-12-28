import { useEffect, useState, type DragEvent } from 'react';
import { useNavigate } from 'react-router-dom';
import { AlertCircle, AudioWaveform, CheckCircle2, Loader2, ShieldCheck, Upload } from 'lucide-react';
import { DashboardLayout } from '../components/DashboardLayout';
import { apiClient } from '../lib/api';
import type { DetectionResult, ModelInfo } from '../types';

export function AudioDetectionPage() {
  const navigate = useNavigate();
  const [models, setModels] = useState<ModelInfo[]>([]);
  const [selectedModel, setSelectedModel] = useState('wav2vec2_asvspoof');
  const [windowSeconds, setWindowSeconds] = useState(4.0);
  const [file, setFile] = useState<File | null>(null);
  const [previewUrl, setPreviewUrl] = useState<string | null>(null);
  const [dragActive, setDragActive] = useState(false);
  const [progress, setProgress] = useState(0);
  const [statusText, setStatusText] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);

  useEffect(() => {
    apiClient
      .get<ModelInfo[]>('/dashboard/models')
      .then((res) => {
        const audioModels = res.data.filter(
          (m) => m.name.includes('wav2vec') || m.name.includes('audio')
        );
        setModels(audioModels);
        const trained = audioModels.find((m) => m.training_status === 'trained');
        if (trained) setSelectedModel(trained.name);
      })
      .catch(() => setModels([]));
  }, []);

  const pickFile = (f: File) => {
    setError(null);
    const ext = f.name.split('.').pop()?.toLowerCase() || '';
    if (!['wav', 'mp3'].includes(ext)) {
      setError('Invalid format. Allowed audio types: WAV, MP3.');
      return;
    }
    if (f.size > 25 * 1024 * 1024) {
      setError('Audio file exceeds the 25 MB limit.');
      return;
    }
    setFile(f);
    setPreviewUrl(URL.createObjectURL(f));
  };

  const onDrop = (e: DragEvent) => {
    e.preventDefault();
    setDragActive(false);
    const dropped = e.dataTransfer.files?.[0];
    if (dropped) pickFile(dropped);
  };

  const analyze = async () => {
    if (!file) return;
    setError(null);
    setBusy(true);
    setProgress(0);
    setStatusText('Uploading audio, extracting acoustic features & spectrogram...');
    try {
      const formData = new FormData();
      formData.append('file', file);
      const up = await apiClient.post<{ id: number }>('/audio/upload', formData, {
        headers: { 'Content-Type': 'multipart/form-data' },
        onUploadProgress: (evt) => {
          if (evt.total) setProgress(Math.round((evt.loaded / evt.total) * 100));
        },
      });
      setStatusText('Running Wav2Vec2 ASVspoof audio deepfake inference...');
      const an = await apiClient.post<DetectionResult>(`/audio/${up.data.id}/analyze`, {
        model_name: selectedModel,
        window_seconds: windowSeconds,
        max_windows: 8,
      });
      navigate(`/results/${an.data.id}`);
    } catch (err: unknown) {
      setError(
        (err as { response?: { data?: { detail?: string } } })?.response?.data?.detail ||
          'Audio upload or analysis failed.'
      );
    } finally {
      setBusy(false);
      setStatusText(null);
    }
  };

  const activeObj = models.find((m) => m.name === selectedModel);

  return (
    <DashboardLayout>
      <div className="space-y-6">
        <div>
          <h1 className="flex items-center gap-2.5 text-2xl font-bold text-white">
            <AudioWaveform className="h-6 w-6 text-cyan-400" /> AI Audio Deepfake Detection
          </h1>
          <p className="mt-1 text-sm text-slate-400">
            Upload WAV or MP3 speech clips to extract MFCC &amp; spectral features, render waveform &amp;
            mel-spectrogram plots, and run real Wav2Vec2 ASVspoof anti-spoofing inference.
          </p>
        </div>

        {error && (
          <div className="flex items-center gap-2 rounded-xl border border-rose-500/30 bg-rose-500/10 p-3.5 text-xs text-rose-200">
            <AlertCircle className="h-4 w-4 shrink-0 text-rose-400" /> {error}
          </div>
        )}

        <div className="grid gap-6 lg:grid-cols-3">
          <div className="cyber-card p-6 lg:col-span-2">
            <div
              onDragOver={(e) => {
                e.preventDefault();
                setDragActive(true);
              }}
              onDragLeave={() => setDragActive(false)}
              onDrop={onDrop}
              className={`flex min-h-[260px] flex-col items-center justify-center rounded-2xl border-2 border-dashed p-6 text-center transition ${
                dragActive
                  ? 'border-cyan-400 bg-cyan-500/10'
                  : 'border-navy-700 bg-navy-950/60 hover:border-cyan-500/50'
              }`}
            >
              {previewUrl && file ? (
                <div className="w-full max-w-md space-y-4">
                  <div className="mx-auto flex h-14 w-14 items-center justify-center rounded-2xl bg-cyan-500/15 text-cyan-300">
                    <AudioWaveform className="h-7 w-7" />
                  </div>
                  <p className="text-sm font-medium text-white">{file.name}</p>
                  <p className="text-xs text-slate-400">
                    {(file.size / 1024).toFixed(1)} KB &bull; {file.type || 'audio'}
                  </p>
                  <audio controls src={previewUrl} className="w-full" />
                  {!busy && (
                    <button
                      type="button"
                      onClick={() => {
                        setFile(null);
                        setPreviewUrl(null);
                      }}
                      className="text-xs text-cyan-400 hover:underline"
                    >
                      Choose another audio file
                    </button>
                  )}
                </div>
              ) : (
                <>
                  <div className="mb-4 flex h-14 w-14 items-center justify-center rounded-2xl bg-cyan-500/15 text-cyan-400">
                    <Upload className="h-7 w-7" />
                  </div>
                  <p className="text-sm font-medium text-white">Drag and drop a WAV or MP3 file</p>
                  <p className="mt-1 text-xs text-slate-400">WAV or MP3 &bull; Max 25 MB &bull; Max 300s</p>
                  <label className="mt-4 cursor-pointer rounded-xl border border-cyan-500/40 bg-cyan-500/15 px-4 py-2 text-xs font-semibold text-cyan-200 hover:bg-cyan-500/25">
                    Browse Audio
                    <input
                      type="file"
                      accept=".wav,.mp3,audio/wav,audio/mpeg"
                      className="hidden"
                      onChange={(e) => {
                        const f = e.target.files?.[0];
                        if (f) pickFile(f);
                      }}
                    />
                  </label>
                </>
              )}
            </div>

            {busy && (
              <div className="mt-4 space-y-2">
                <div className="flex items-center justify-between text-xs text-slate-300">
                  <span className="flex items-center gap-2">
                    <Loader2 className="h-4 w-4 animate-spin text-cyan-400" />
                    {statusText}
                  </span>
                  <span className="font-mono">{progress}%</span>
                </div>
                <div className="h-2 overflow-hidden rounded-full bg-navy-800">
                  <div
                    className="h-full bg-cyber-gradient transition-all"
                    style={{ width: `${Math.max(progress, 15)}%` }}
                  />
                </div>
              </div>
            )}
          </div>

          <div className="cyber-card space-y-5 p-6">
            <div>
              <label className="mb-2 block text-xs font-semibold uppercase tracking-wider text-slate-400">
                Audio Model
              </label>
              <select
                value={selectedModel}
                onChange={(e) => setSelectedModel(e.target.value)}
                className="w-full rounded-xl border border-navy-700 bg-navy-950 px-3 py-2.5 text-sm text-white outline-none focus:border-cyan-500"
              >
                {models.map((m) => (
                  <option
                    key={m.name}
                    value={m.name}
                    disabled={m.training_status !== 'trained'}
                  >
                    {m.architecture} {m.training_status === 'trained' ? '(Ready)' : '(Not Trained — Phase 2)'}
                  </option>
                ))}
                {models.length === 0 && (
                  <option value="wav2vec2_asvspoof">Wav2Vec2 ASVspoof</option>
                )}
              </select>
              {activeObj && (
                <p
                  className={`mt-2 text-[11px] ${
                    activeObj.training_status === 'trained' ? 'text-emerald-400' : 'text-amber-300'
                  }`}
                >
                  {activeObj.training_status === 'trained' ? (
                    <span className="inline-flex items-center gap-1">
                      <CheckCircle2 className="h-3.5 w-3.5" /> Pretrained checkpoint verified offline
                    </span>
                  ) : (
                    'No trained checkpoint yet — API will return model_not_trained honestly.'
                  )}
                </p>
              )}
            </div>

            <div>
              <label className="mb-1 flex items-center justify-between text-xs text-slate-300">
                <span>Analysis Window</span>
                <span className="font-mono text-cyan-300">{windowSeconds.toFixed(1)}s chunks</span>
              </label>
              <input
                type="range"
                min={2}
                max={10}
                step={1}
                value={windowSeconds}
                onChange={(e) => setWindowSeconds(Number(e.target.value))}
                className="w-full accent-cyan-400"
              />
            </div>

            <div className="rounded-xl border border-indigo-500/20 bg-navy-950/80 p-3 text-[11px] text-slate-300">
              Longer clips are scanned across sliding time windows so suspicious voice segments can
              be located alongside the waveform and mel-spectrogram.
            </div>

            <button
              type="button"
              disabled={!file || busy}
              onClick={analyze}
              className="flex w-full items-center justify-center gap-2 rounded-xl bg-cyber-gradient py-3 text-sm font-semibold text-white shadow-lg shadow-indigo-500/20 disabled:opacity-50"
            >
              <ShieldCheck className="h-4 w-4" />
              {busy ? 'Analyzing Audio...' : 'Analyze Audio'}
            </button>
          </div>
        </div>
      </div>
    </DashboardLayout>
  );
}
