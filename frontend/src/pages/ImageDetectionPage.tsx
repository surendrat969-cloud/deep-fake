import { useEffect, useState, type DragEvent } from 'react';
import { useNavigate } from 'react-router-dom';
import { AlertCircle, CheckCircle2, Image as ImageIcon, Loader2, ShieldCheck, Upload } from 'lucide-react';
import { DashboardLayout } from '../components/DashboardLayout';
import { apiClient } from '../lib/api';
import type { DetectionResult, ModelInfo } from '../types';

export function ImageDetectionPage() {
  const navigate = useNavigate();
  const [models, setModels] = useState<ModelInfo[]>([]);
  const [selectedModel, setSelectedModel] = useState('vit_deepfake_dima806');
  const [generateGradcam, setGenerateGradcam] = useState(true);
  const [generateShap, setGenerateShap] = useState(false);

  const [file, setFile] = useState<File | null>(null);
  const [preview, setPreview] = useState<string | null>(null);
  const [dragActive, setDragActive] = useState(false);
  const [progress, setProgress] = useState(0);
  const [statusText, setStatusText] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);

  useEffect(() => {
    apiClient
      .get<ModelInfo[]>('/dashboard/models')
      .then((res) => {
        const imageModels = res.data
          .filter((m) => !m.name.includes('wav2vec') && !m.name.includes('audio'))
          .sort((a, b) => Number(b.training_status === 'trained') - Number(a.training_status === 'trained'));
        setModels(imageModels);
        const preferred =
          imageModels.find((m) => m.is_active && m.training_status === 'trained') ||
          imageModels.find((m) => m.training_status === 'trained');
        if (preferred) setSelectedModel(preferred.name);
      })
      .catch(() => setModels([]));
  }, []);

  const pickFile = (f: File) => {
    setError(null);
    const allowed = ['image/jpeg', 'image/jpg', 'image/png', 'image/webp'];
    const ext = f.name.split('.').pop()?.toLowerCase() || '';
    const validExt = ['jpg', 'jpeg', 'png', 'webp'].includes(ext);
    if (!allowed.includes(f.type) && !validExt) {
      setError('Invalid format. Allowed types: JPG, JPEG, PNG, WEBP.');
      return;
    }
    if (f.size > 15 * 1024 * 1024) {
      setError('Image exceeds the 15 MB limit.');
      return;
    }
    setFile(f);
    setPreview(URL.createObjectURL(f));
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
    setStatusText('Uploading and verifying image signature...');
    try {
      const formData = new FormData();
      formData.append('file', file);
      const uploadRes = await apiClient.post<{ id: number }>('/images/upload', formData, {
        headers: { 'Content-Type': 'multipart/form-data' },
        onUploadProgress: (evt) => {
          if (evt.total) setProgress(Math.round((evt.loaded / evt.total) * 100));
        },
      });
      setStatusText('Running OpenCV face detection & PyTorch inference...');
      const analyzeRes = await apiClient.post<DetectionResult>(
        `/images/${uploadRes.data.id}/analyze`,
        {
          model_name: selectedModel,
          generate_gradcam: generateGradcam,
          generate_shap: generateShap,
        }
      );
      navigate(`/results/${analyzeRes.data.id}`);
    } catch (err: unknown) {
      setError(
        (err as { response?: { data?: { detail?: string } } })?.response?.data?.detail ||
          'Analysis failed. Ensure the backend is running.'
      );
    } finally {
      setBusy(false);
      setStatusText(null);
    }
  };

  const activeModelObj = models.find((m) => m.name === selectedModel);

  return (
    <DashboardLayout>
      <div className="space-y-6">
        <div>
          <h1 className="flex items-center gap-2.5 text-2xl font-bold text-white">
            <ImageIcon className="h-6 w-6 text-indigo-400" /> Image Deepfake Detection
          </h1>
          <p className="mt-1 text-sm text-slate-400">
            Upload JPG, JPEG, PNG, or WEBP images for signature validation, face detection, PyTorch
            inference, and Grad-CAM / SHAP explainability.
          </p>
        </div>

        {error && (
          <div className="flex items-center gap-2 rounded-xl border border-rose-500/30 bg-rose-500/10 p-3.5 text-xs text-rose-200">
            <AlertCircle className="h-4 w-4 shrink-0 text-rose-400" /> {error}
          </div>
        )}

        <div className="grid gap-6 lg:grid-cols-3">
          {/* Dropzone */}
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
                  ? 'border-indigo-400 bg-indigo-500/10'
                  : 'border-navy-700 bg-navy-950/60 hover:border-indigo-500/50'
              }`}
            >
              {preview ? (
                <div className="w-full space-y-3">
                  <img
                    src={preview}
                    alt="Upload preview"
                    className="mx-auto max-h-64 rounded-xl object-contain"
                  />
                  <p className="text-xs text-slate-300">
                    {file?.name} &bull; {((file?.size || 0) / 1024).toFixed(1)} KB
                  </p>
                  <button
                    type="button"
                    onClick={() => {
                      setFile(null);
                      setPreview(null);
                    }}
                    className="text-xs text-indigo-400 hover:underline"
                  >
                    Choose another image
                  </button>
                </div>
              ) : (
                <>
                  <div className="mb-4 flex h-14 w-14 items-center justify-center rounded-2xl bg-indigo-500/15 text-indigo-400">
                    <Upload className="h-7 w-7" />
                  </div>
                  <p className="text-sm font-medium text-white">Drag and drop an image here</p>
                  <p className="mt-1 text-xs text-slate-400">JPG, JPEG, PNG, or WEBP &bull; Max 15 MB</p>
                  <label className="mt-4 cursor-pointer rounded-xl border border-indigo-500/40 bg-indigo-500/15 px-4 py-2 text-xs font-semibold text-indigo-200 hover:bg-indigo-500/25">
                    Browse File
                    <input
                      type="file"
                      accept=".jpg,.jpeg,.png,.webp"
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
                    <Loader2 className="h-4 w-4 animate-spin text-indigo-400" />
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

          {/* Options */}
          <div className="cyber-card space-y-5 p-6">
            <div>
              <label className="mb-2 block text-xs font-semibold uppercase tracking-wider text-slate-400">
                Detection Model
              </label>
              <select
                value={selectedModel}
                onChange={(e) => setSelectedModel(e.target.value)}
                className="w-full rounded-xl border border-navy-700 bg-navy-950 px-3 py-2.5 text-sm text-white outline-none focus:border-indigo-500"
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
              {activeModelObj && (
                <p
                  className={`mt-2 text-[11px] ${
                    activeModelObj.training_status === 'trained'
                      ? 'text-emerald-400'
                      : 'text-amber-300'
                  }`}
                >
                  {activeModelObj.training_status === 'trained' ? (
                    <span className="inline-flex items-center gap-1">
                      <CheckCircle2 className="h-3.5 w-3.5" /> Checkpoint verified on disk
                    </span>
                  ) : (
                    'No trained checkpoint yet — API will return honest model_not_trained status.'
                  )}
                </p>
              )}
            </div>

            <div className="space-y-3 border-t border-navy-700 pt-4">
              <p className="text-xs font-semibold uppercase tracking-wider text-slate-400">
                Explainable AI
              </p>
              <label className="flex cursor-pointer items-center gap-2.5 text-xs text-slate-300">
                <input
                  type="checkbox"
                  checked={generateGradcam}
                  onChange={(e) => setGenerateGradcam(e.target.checked)}
                  className="accent-indigo-500"
                />
                Generate Grad-CAM / Attention Heatmap
              </label>
              <label className="flex cursor-pointer items-center gap-2.5 text-xs text-slate-300">
                <input
                  type="checkbox"
                  checked={generateShap}
                  onChange={(e) => setGenerateShap(e.target.checked)}
                  className="accent-indigo-500"
                />
                Compute SHAP Region Attributions (slower)
              </label>
            </div>

            <button
              type="button"
              disabled={!file || busy}
              onClick={analyze}
              className="flex w-full items-center justify-center gap-2 rounded-xl bg-cyber-gradient py-3 text-sm font-semibold text-white shadow-lg shadow-indigo-500/20 disabled:opacity-50"
            >
              <ShieldCheck className="h-4 w-4" />
              {busy ? 'Analyzing...' : 'Analyze Image'}
            </button>
          </div>
        </div>
      </div>
    </DashboardLayout>
  );
}
