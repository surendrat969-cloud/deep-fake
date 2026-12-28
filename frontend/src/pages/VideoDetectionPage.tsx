import { useEffect, useState, type DragEvent } from 'react';
import { useNavigate } from 'react-router-dom';
import { AlertCircle, Loader2, ShieldCheck, Upload, Video } from 'lucide-react';
import { DashboardLayout } from '../components/DashboardLayout';
import { apiClient } from '../lib/api';
import type { DetectionResult, ModelInfo } from '../types';

export function VideoDetectionPage() {
  const navigate = useNavigate();
  const [models, setModels] = useState<ModelInfo[]>([]);
  const [selectedModel, setSelectedModel] = useState('vit_deepfake_dima806');
  const [intervalSec, setIntervalSec] = useState(1.0);
  const [file, setFile] = useState<File | null>(null);
  const [previewUrl, setPreviewUrl] = useState<string | null>(null);
  const [dragActive, setDragActive] = useState(false);
  const [uploadProgress, setUploadProgress] = useState(0);
  const [processingDet, setProcessingDet] = useState<DetectionResult | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);

  useEffect(() => {
    apiClient
      .get<ModelInfo[]>('/dashboard/models')
      .then((res) => {
        const videoModels = res.data
          .filter((m) => !m.name.includes('wav2vec') && !m.name.includes('audio'))
          .sort((a, b) => Number(b.training_status === 'trained') - Number(a.training_status === 'trained'));
        setModels(videoModels);
        const preferred =
          videoModels.find((m) => m.is_active && m.training_status === 'trained') ||
          videoModels.find((m) => m.training_status === 'trained');
        if (preferred) setSelectedModel(preferred.name);
      })
      .catch(() => setModels([]));
  }, []);

  // Poll backend while video is processing
  useEffect(() => {
    if (!processingDet) return;
    if (!['pending', 'processing'].includes(processingDet.status)) {
      navigate(`/results/${processingDet.id}`);
      return;
    }
    const timer = window.setInterval(async () => {
      try {
        const res = await apiClient.get<DetectionResult>(`/detections/${processingDet.id}`);
        setProcessingDet(res.data);
      } catch {
        window.clearInterval(timer);
      }
    }, 1500);
    return () => window.clearInterval(timer);
  }, [processingDet, navigate]);

  const pickFile = (f: File) => {
    setError(null);
    const ext = f.name.split('.').pop()?.toLowerCase() || '';
    if (!['mp4', 'mov', 'avi'].includes(ext)) {
      setError('Invalid video format. Allowed: MP4, MOV, AVI.');
      return;
    }
    if (f.size > 100 * 1024 * 1024) {
      setError('Video exceeds 100 MB limit.');
      return;
    }
    setFile(f);
    setPreviewUrl(URL.createObjectURL(f));
  };

  const onDrop = (e: DragEvent) => {
    e.preventDefault();
    setDragActive(false);
    const f = e.dataTransfer.files?.[0];
    if (f) pickFile(f);
  };

  const startAnalysis = async () => {
    if (!file) return;
    setError(null);
    setBusy(true);
    setUploadProgress(0);
    try {
      const formData = new FormData();
      formData.append('file', file);
      const up = await apiClient.post<{ id: number }>('/videos/upload', formData, {
        headers: { 'Content-Type': 'multipart/form-data' },
        onUploadProgress: (evt) => {
          if (evt.total) setUploadProgress(Math.round((evt.loaded / evt.total) * 100));
        },
      });
      const an = await apiClient.post<DetectionResult>(`/videos/${up.data.id}/analyze`, {
        model_name: selectedModel,
        sample_interval_seconds: intervalSec,
        max_frames: 30,
      });
      setProcessingDet(an.data);
    } catch (err: unknown) {
      setError(
        (err as { response?: { data?: { detail?: string } } })?.response?.data?.detail ||
          'Video upload or analysis failed.'
      );
      setBusy(false);
    }
  };

  return (
    <DashboardLayout>
      <div className="space-y-6">
        <div>
          <h1 className="flex items-center gap-2.5 text-2xl font-bold text-white">
            <Video className="h-6 w-6 text-violet-400" /> Video Deepfake Detection
          </h1>
          <p className="mt-1 text-sm text-slate-400">
            Upload MP4, MOV, or AVI videos. Frames are sampled via OpenCV and queued via Celery/Redis
            (or background worker fallback) for frame-level inspection.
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
              className={`flex min-h-[290px] flex-col items-center justify-center rounded-2xl border-2 border-dashed p-6 text-center transition ${
                dragActive
                  ? 'border-violet-400 bg-violet-500/10'
                  : 'border-navy-700 bg-navy-950/60 hover:border-violet-500/50'
              }`}
            >
              {previewUrl ? (
                <div className="w-full space-y-3">
                  <video src={previewUrl} controls className="mx-auto max-h-64 rounded-xl" />
                  <p className="text-xs text-slate-300">
                    {file?.name} &bull; {((file?.size || 0) / (1024 * 1024)).toFixed(2)} MB
                  </p>
                  {!busy && (
                    <button
                      type="button"
                      onClick={() => {
                        setFile(null);
                        setPreviewUrl(null);
                      }}
                      className="text-xs text-violet-400 hover:underline"
                    >
                      Remove video
                    </button>
                  )}
                </div>
              ) : (
                <>
                  <div className="mb-4 flex h-14 w-14 items-center justify-center rounded-2xl bg-violet-500/15 text-violet-400">
                    <Upload className="h-7 w-7" />
                  </div>
                  <p className="text-sm font-medium text-white">Drag and drop a video here</p>
                  <p className="mt-1 text-xs text-slate-400">MP4, MOV, or AVI &bull; Max 100 MB</p>
                  <label className="mt-4 cursor-pointer rounded-xl border border-violet-500/40 bg-violet-500/15 px-4 py-2 text-xs font-semibold text-violet-200 hover:bg-violet-500/25">
                    Browse Video
                    <input
                      type="file"
                      accept=".mp4,.mov,.avi"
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
                    <Loader2 className="h-4 w-4 animate-spin text-violet-400" />
                    {processingDet
                      ? `Extracting & analyzing frames (${processingDet.status})...`
                      : 'Uploading video...'}
                  </span>
                  <span className="font-mono">
                    {processingDet ? processingDet.progress_percent : uploadProgress}%
                  </span>
                </div>
                <div className="h-2 overflow-hidden rounded-full bg-navy-800">
                  <div
                    className="h-full bg-cyber-gradient transition-all"
                    style={{
                      width: `${processingDet ? processingDet.progress_percent : uploadProgress}%`,
                    }}
                  />
                </div>
              </div>
            )}
          </div>

          <div className="cyber-card space-y-5 p-6">
            <div>
              <label className="mb-2 block text-xs font-semibold uppercase tracking-wider text-slate-400">
                Frame Classifier
              </label>
              <select
                value={selectedModel}
                onChange={(e) => setSelectedModel(e.target.value)}
                className="w-full rounded-xl border border-navy-700 bg-navy-950 px-3 py-2.5 text-sm text-white outline-none focus:border-violet-500"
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
                {!models.length && <option value="vit_deepfake_dima806">ViT Deepfake vs Real (Ready)</option>}
              </select>
            </div>

            <div>
              <label className="mb-1 flex items-center justify-between text-xs text-slate-300">
                <span>Sample Interval</span>
                <span className="font-mono text-violet-300">Every {intervalSec.toFixed(1)}s</span>
              </label>
              <input
                type="range"
                min={0.5}
                max={5}
                step={0.5}
                value={intervalSec}
                onChange={(e) => setIntervalSec(Number(e.target.value))}
                className="w-full accent-violet-500"
              />
            </div>

            <div className="rounded-xl border border-amber-500/20 bg-amber-500/10 p-3 text-[11px] text-amber-200">
              Frame-based sampling evaluates visual frames only and does not prove whole-video or
              audio-track authenticity.
            </div>

            <button
              type="button"
              disabled={!file || busy}
              onClick={startAnalysis}
              className="flex w-full items-center justify-center gap-2 rounded-xl bg-cyber-gradient py-3 text-sm font-semibold text-white disabled:opacity-50"
            >
              <ShieldCheck className="h-4 w-4" />
              {busy ? 'Processing Video...' : 'Extract & Analyze'}
            </button>
          </div>
        </div>
      </div>
    </DashboardLayout>
  );
}
