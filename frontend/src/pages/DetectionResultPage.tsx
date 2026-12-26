import { useEffect, useState } from 'react';
import { Link, useParams } from 'react-router-dom';
import { AlertTriangle, ArrowLeft, AudioWaveform, Cpu, Download, FileText, Info, Loader2, Video } from 'lucide-react';
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  Legend,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import { DashboardLayout } from '../components/DashboardLayout';
import { ExplanationAssistant } from '../components/ExplanationAssistant';
import { ForensicsPanel } from '../components/ForensicsPanel';
import { GradCamViewer } from '../components/GradCamViewer';
import { StatusBadge } from '../components/StatusBadge';
import { apiClient, buildAuthMediaUrl } from '../lib/api';
import type {
  DetectionResult,
  ImageForensicsResponse,
  ModelComparisonResponse,
  ReportItem,
} from '../types';

export function DetectionResultPage() {
  const { id } = useParams<{ id: string }>();
  const [det, setDet] = useState<DetectionResult | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [reportBusy, setReportBusy] = useState(false);
  const [comparison, setComparison] = useState<ModelComparisonResponse | null>(null);
  const [compareBusy, setCompareBusy] = useState(false);
  const [frameOrigToggle, setFrameOrigToggle] = useState<Record<number, boolean>>({});

  const fetchDet = async () => {
    try {
      const res = await apiClient.get<DetectionResult>(`/detections/${id}`);
      const data = res.data;
      // Lazily populate EXIF & forensics for older uploads created before Phase 2
      if (
        data.media_type === 'image' &&
        data.image_id &&
        (!data.exif_metadata || !data.forensic_metrics)
      ) {
        try {
          const fRes = await apiClient.get<ImageForensicsResponse>(
            `/images/${data.image_id}/forensics`
          );
          data.exif_metadata = fRes.data.exif_metadata;
          data.forensic_metrics = fRes.data.forensic_metrics;
          data.ela_url = fRes.data.ela_url;
          data.face_boxes_url = fRes.data.face_boxes_url;
        } catch {
          // Ignore lazy forensics error so primary result still renders
        }
      }
      setDet(data);
    } catch {
      setError('Detection record not found or access denied.');
    }
  };

  useEffect(() => {
    fetchDet();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [id]);

  const exportPdf = async () => {
    if (!det) return;
    setReportBusy(true);
    try {
      const res = await apiClient.post<ReportItem>(`/detections/${det.id}/report`);
      window.open(buildAuthMediaUrl(res.data.download_url), '_blank', 'noopener,noreferrer');
      await fetchDet();
    } finally {
      setReportBusy(false);
    }
  };

  const runModelComparison = async () => {
    if (!det?.image_id) return;
    setCompareBusy(true);
    try {
      const res = await apiClient.post<ModelComparisonResponse>(
        `/images/${det.image_id}/compare`
      );
      setComparison(res.data);
    } finally {
      setCompareBusy(false);
    }
  };

  return (
    <DashboardLayout>
      <div className="space-y-6">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <Link to="/history" className="inline-flex items-center gap-1.5 text-xs text-slate-400 hover:text-white">
            <ArrowLeft className="h-4 w-4" /> Back to History
          </Link>
          {det && (
            <button
              onClick={exportPdf}
              disabled={reportBusy}
              className="inline-flex items-center gap-2 rounded-xl bg-cyber-gradient px-4 py-2 text-xs font-semibold text-white"
            >
              <FileText className="h-4 w-4" />
              {reportBusy ? 'Generating PDF...' : 'Generate PDF Report'}
            </button>
          )}
        </div>

        {error && (
          <div className="cyber-card p-6 text-sm text-rose-300">{error}</div>
        )}

        {!det && !error && (
          <div className="cyber-card p-10 text-center text-sm text-slate-400">
            Loading detection record...
          </div>
        )}

        {det && (
          <>
            {/* Verdict Header */}
            <div className="cyber-card space-y-4 p-6">
              <div className="flex flex-wrap items-start justify-between gap-4">
                <div>
                  <div className="mb-2 flex items-center gap-2">
                    <span className="font-mono text-xs text-slate-400">Detection #{det.id}</span>
                    <StatusBadge status={det.status} predictionLabel={det.prediction_label} />
                  </div>
                  <h1 className="text-2xl font-bold text-white">
                    {det.verdict_text ||
                      (det.status === 'model_not_trained'
                        ? 'Model Checkpoint Required'
                        : det.status.toUpperCase())}
                  </h1>
                  <p className="mt-1 text-xs text-slate-400">
                    {det.original_filename} &bull; {det.media_type.toUpperCase()} &bull; Model:{' '}
                    <span className="font-mono text-indigo-300">
                      {det.model_name} v{det.model_version}
                    </span>
                  </p>
                </div>

                {det.confidence_score !== null && (
                  <div className="rounded-2xl border border-navy-700 bg-navy-950 px-5 py-3 text-right">
                    <p className="text-[11px] uppercase tracking-wider text-slate-400">Confidence</p>
                    <p className="font-mono text-3xl font-bold text-white">
                      {(det.confidence_score * 100).toFixed(1)}%
                    </p>
                  </div>
                )}
              </div>

              {det.status === 'model_not_trained' && (
                <div className="flex items-start gap-2.5 rounded-xl border border-amber-500/30 bg-amber-500/10 p-4 text-xs text-amber-200">
                  <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0 text-amber-400" />
                  <div>
                    <p className="font-semibold">Honest Inference Notice — No Predictions Fabricated</p>
                    <p className="mt-1">{det.summary || det.error_message}</p>
                    <p className="mt-2 font-mono text-[11px] text-amber-300">
                      Train checkpoint: python ml/training/train.py --model {det.model_name}
                    </p>
                  </div>
                </div>
              )}

              {det.summary && det.status !== 'model_not_trained' && (
                <p className="text-sm text-slate-300">{det.summary}</p>
              )}

              <div className="grid gap-3 pt-2 text-xs sm:grid-cols-4">
                <div className="rounded-xl bg-navy-950 p-3">
                  <p className="text-slate-500">Device</p>
                  <p className="font-mono text-slate-200">{det.inference_device || 'N/A'}</p>
                </div>
                <div className="rounded-xl bg-navy-950 p-3">
                  <p className="text-slate-500">Latency</p>
                  <p className="font-mono text-slate-200">
                    {det.inference_time_ms !== null ? `${det.inference_time_ms} ms` : 'N/A'}
                  </p>
                </div>
                <div className="rounded-xl bg-navy-950 p-3">
                  <p className="text-slate-500">Faces Detected</p>
                  <p className="font-mono text-slate-200">{det.faces_detected ?? 'See frames'}</p>
                </div>
                <div className="rounded-xl bg-navy-950 p-3">
                  <p className="text-slate-500">Timestamp</p>
                  <p className="font-mono text-slate-200">
                    {new Date(det.created_at).toLocaleString()}
                  </p>
                </div>
              </div>
            </div>

            {/* Grad-CAM Viewer */}
            {det.gradcam_explanations.map((g) => (
              <GradCamViewer
                key={g.id}
                originalUrl={det.media_url}
                heatmapUrl={g.heatmap_url}
                overlayUrl={g.overlay_url}
                method={g.method}
                targetLayer={g.target_layer}
                caveatNote={g.caveat_note}
              />
            ))}

            {/* Original image preview when no Grad-CAM exists */}
            {det.media_type === 'image' && det.gradcam_explanations.length === 0 && det.media_url && (
              <div className="cyber-card p-6">
                <h3 className="mb-3 font-semibold text-white">Uploaded Image Preview</h3>
                <img
                  src={buildAuthMediaUrl(det.media_url)}
                  alt="Uploaded media"
                  className="max-h-96 rounded-xl border border-navy-700 object-contain"
                />
              </div>
            )}

            {/* SHAP Visualization */}
            {det.shap_explanations.map((s) => (
              <div key={s.id} className="cyber-card space-y-4 p-6">
                <h3 className="text-lg font-semibold text-white">SHAP Region Contributions</h3>
                {s.plot_url && (
                  <img
                    src={buildAuthMediaUrl(s.plot_url)}
                    alt="SHAP attribution plot"
                    className="w-full max-w-2xl rounded-xl border border-navy-700"
                  />
                )}
                {s.feature_contributions && s.feature_contributions.length > 0 && (
                  <div className="h-60 w-full">
                    <ResponsiveContainer width="100%" height="100%">
                      <BarChart data={s.feature_contributions.slice(0, 10)}>
                        <CartesianGrid strokeDasharray="3 3" stroke="#1a274d" />
                        <XAxis dataKey="region" stroke="#94a3b8" fontSize={11} />
                        <YAxis stroke="#94a3b8" fontSize={11} />
                        <Tooltip
                          contentStyle={{
                            backgroundColor: '#0b1124',
                            borderColor: '#1a274d',
                            borderRadius: '12px',
                          }}
                        />
                        <Bar dataKey="contribution" name="SHAP Value">
                          {s.feature_contributions.slice(0, 10).map((entry, idx) => (
                            <Cell
                              key={idx}
                              fill={entry.contribution >= 0 ? '#f43f5e' : '#10b981'}
                            />
                          ))}
                        </Bar>
                      </BarChart>
                    </ResponsiveContainer>
                  </div>
                )}
                <p className="text-xs text-amber-200">{s.caveat_note}</p>
              </div>
            ))}

            {/* Multi-Model Comparison (Phase 4) */}
            {det.media_type === 'image' && det.image_id && (
              <div className="cyber-card space-y-4 p-6">
                <div className="flex flex-wrap items-center justify-between gap-3">
                  <div>
                    <h3 className="flex items-center gap-2 text-lg font-semibold text-white">
                      <Cpu className="h-5 w-5 text-violet-400" />
                      Multi-Model Comparison
                    </h3>
                    <p className="text-xs text-slate-400">
                      Run every registered model on this exact image for honest side-by-side comparison
                    </p>
                  </div>
                  <button
                    type="button"
                    disabled={compareBusy}
                    onClick={runModelComparison}
                    className="inline-flex items-center gap-2 rounded-xl border border-violet-500/40 bg-violet-500/15 px-4 py-2 text-xs font-semibold text-violet-200 hover:bg-violet-500/25 disabled:opacity-50"
                  >
                    {compareBusy ? <Loader2 className="h-3.5 w-3.5 animate-spin" /> : <Cpu className="h-3.5 w-3.5" />}
                    {compareBusy ? 'Comparing Models...' : 'Compare All Models'}
                  </button>
                </div>

                {comparison && (
                  <div className="space-y-4">
                    <div className="flex flex-wrap items-center gap-2 text-xs">
                      <span className="text-slate-400">
                        Models evaluated: <span className="font-mono text-white">{comparison.models_completed}</span>
                      </span>
                      <span
                        className={`rounded-full px-2.5 py-0.5 font-medium ${
                          comparison.agreement === 'unanimous'
                            ? 'bg-emerald-500/15 text-emerald-300'
                            : comparison.agreement === 'disagreement'
                            ? 'bg-amber-500/15 text-amber-300'
                            : 'bg-navy-800 text-slate-300'
                        }`}
                      >
                        Agreement: {comparison.agreement.replace('_', ' ')}
                      </span>
                    </div>

                    {comparison.results.some((r) => r.status === 'completed') && (
                      <div className="h-60 w-full">
                        <ResponsiveContainer width="100%" height="100%">
                          <BarChart
                            data={comparison.results
                              .filter((r) => r.status === 'completed')
                              .map((r) => ({
                                name: r.model_name,
                                realPct: Number(((r.real_probability || 0) * 100).toFixed(2)),
                                fakePct: Number(((r.fake_probability || 0) * 100).toFixed(2)),
                              }))}
                          >
                            <CartesianGrid strokeDasharray="3 3" stroke="#1a274d" />
                            <XAxis dataKey="name" stroke="#94a3b8" fontSize={11} />
                            <YAxis stroke="#94a3b8" fontSize={11} domain={[0, 100]} unit="%" />
                            <Tooltip
                              contentStyle={{
                                backgroundColor: '#0b1124',
                                borderColor: '#1a274d',
                                borderRadius: '12px',
                              }}
                            />
                            <Legend />
                            <Bar dataKey="realPct" fill="#10b981" name="P(Real) %" radius={[4, 4, 0, 0]} />
                            <Bar dataKey="fakePct" fill="#f43f5e" name="P(Fake) %" radius={[4, 4, 0, 0]} />
                          </BarChart>
                        </ResponsiveContainer>
                      </div>
                    )}

                    <div className="overflow-x-auto">
                      <table className="w-full text-left text-xs">
                        <thead className="bg-navy-950/70 text-slate-400">
                          <tr>
                            <th className="px-4 py-2.5">Model</th>
                            <th className="px-4 py-2.5">Status</th>
                            <th className="px-4 py-2.5">Verdict</th>
                            <th className="px-4 py-2.5">Real / Fake</th>
                            <th className="px-4 py-2.5">Latency</th>
                          </tr>
                        </thead>
                        <tbody className="divide-y divide-navy-800">
                          {comparison.results.map((r) => (
                            <tr key={r.model_name}>
                              <td className="px-4 py-2.5 font-mono text-white">{r.model_name}</td>
                              <td className="px-4 py-2.5">
                                <StatusBadge status={r.status} predictionLabel={r.prediction_label} />
                              </td>
                              <td className="px-4 py-2.5 text-slate-300">{r.verdict_text}</td>
                              <td className="px-4 py-2.5 font-mono text-slate-300">
                                {r.real_probability !== null && r.fake_probability !== null
                                  ? `${(r.real_probability * 100).toFixed(1)}% / ${(r.fake_probability * 100).toFixed(1)}%`
                                  : '—'}
                              </td>
                              <td className="px-4 py-2.5 font-mono text-slate-400">
                                {r.inference_time_ms !== null ? `${r.inference_time_ms} ms` : '—'}
                              </td>
                            </tr>
                          ))}
                        </tbody>
                      </table>
                    </div>
                  </div>
                )}
              </div>
            )}

            {/* Advanced Image Forensics & EXIF Metadata (Phase 2) */}
            {det.media_type === 'image' && (
              <ForensicsPanel
                exif={det.exif_metadata}
                forensics={det.forensic_metrics}
                elaUrl={det.ela_url}
                faceBoxesUrl={det.face_boxes_url}
              />
            )}

            {/* Audio Analysis Results (Phase 19) */}
            {det.media_type === 'audio' && (
              <div className="space-y-6">
                {det.media_url && (
                  <div className="cyber-card space-y-3 p-6">
                    <h3 className="flex items-center gap-2 text-lg font-semibold text-white">
                      <AudioWaveform className="h-5 w-5 text-cyan-400" /> Uploaded Audio Player
                    </h3>
                    <audio controls src={buildAuthMediaUrl(det.media_url)} className="w-full" />
                    <p className="font-mono text-xs text-slate-400">
                      Duration: {det.duration_seconds ?? 'N/A'}s &bull; Sample Rate:{' '}
                      {det.sample_rate ?? 'N/A'} Hz &bull; Channels: {det.channels ?? 'N/A'}
                    </p>
                  </div>
                )}

                {(det.waveform_url || det.spectrogram_url) && (
                  <div className="grid gap-6">
                    {det.waveform_url && (
                      <div className="cyber-card space-y-3 p-6">
                        <h3 className="font-semibold text-white">Waveform Visualization</h3>
                        <img
                          src={buildAuthMediaUrl(det.waveform_url)}
                          alt="Audio waveform"
                          className="w-full rounded-xl border border-navy-700"
                        />
                      </div>
                    )}
                    {det.spectrogram_url && (
                      <div className="cyber-card space-y-3 p-6">
                        <h3 className="font-semibold text-white">Log-Mel Spectrogram</h3>
                        <img
                          src={buildAuthMediaUrl(det.spectrogram_url)}
                          alt="Log-mel spectrogram"
                          className="w-full rounded-xl border border-navy-700"
                        />
                      </div>
                    )}
                  </div>
                )}

                {det.audio_features && (
                  <div className="cyber-card space-y-5 p-6">
                    <h3 className="font-semibold text-white">Extracted Acoustic Features</h3>
                    <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-4 text-xs">
                      {[
                        { label: 'RMS Energy', val: det.audio_features.rms_energy_mean },
                        { label: 'Dynamic Range', val: `${det.audio_features.dynamic_range_db} dB` },
                        { label: 'Silence Ratio', val: `${(det.audio_features.silence_ratio * 100).toFixed(1)}%` },
                        { label: 'Zero-Crossing Rate', val: det.audio_features.zero_crossing_rate_mean },
                        { label: 'Spectral Centroid', val: `${det.audio_features.spectral_centroid_hz_mean} Hz` },
                        { label: 'Spectral Rolloff', val: `${det.audio_features.spectral_rolloff_hz_mean} Hz` },
                        { label: 'Spectral Bandwidth', val: `${det.audio_features.spectral_bandwidth_hz_mean} Hz` },
                        { label: 'Spectral Flatness', val: det.audio_features.spectral_flatness_mean },
                      ].map((item) => (
                        <div key={item.label} className="rounded-xl border border-navy-700 bg-navy-950 p-3">
                          <p className="text-slate-500">{item.label}</p>
                          <p className="mt-1 font-mono text-sm font-semibold text-white">{item.val}</p>
                        </div>
                      ))}
                    </div>

                    {det.audio_features.mfcc_means.length > 0 && (
                      <div className="space-y-2">
                        <p className="text-xs font-medium text-slate-300">MFCC Mean Coefficients (1–13)</p>
                        <div className="h-52 w-full">
                          <ResponsiveContainer width="100%" height="100%">
                            <BarChart
                              data={det.audio_features.mfcc_means.map((v, idx) => ({
                                coeff: `C${idx + 1}`,
                                value: v,
                              }))}
                            >
                              <CartesianGrid strokeDasharray="3 3" stroke="#1a274d" />
                              <XAxis dataKey="coeff" stroke="#94a3b8" fontSize={11} />
                              <YAxis stroke="#94a3b8" fontSize={11} />
                              <Tooltip
                                contentStyle={{
                                  backgroundColor: '#0b1124',
                                  borderColor: '#1a274d',
                                  borderRadius: '12px',
                                }}
                              />
                              <Bar dataKey="value" fill="#06b6d4" name="Mean MFCC" radius={[4, 4, 0, 0]} />
                            </BarChart>
                          </ResponsiveContainer>
                        </div>
                      </div>
                    )}

                    <ul className="space-y-1.5 rounded-xl border border-navy-700 bg-navy-950/70 p-4 text-xs text-slate-300">
                      {det.audio_features.observations.map((obs, idx) => (
                        <li key={idx}>• {obs}</li>
                      ))}
                    </ul>

                    <div className="flex items-start gap-2 rounded-xl border border-indigo-500/20 bg-navy-950/80 p-3 text-xs text-slate-300">
                      <Info className="mt-0.5 h-4 w-4 shrink-0 text-cyan-400" />
                      <p>{det.audio_features.disclaimer}</p>
                    </div>
                  </div>
                )}

                {det.segment_results && det.segment_results.length > 0 && (
                  <div className="cyber-card overflow-hidden">
                    <div className="border-b border-navy-700 px-6 py-4">
                      <h3 className="font-semibold text-white">Time-Window Prediction Timeline</h3>
                    </div>
                    <div className="overflow-x-auto">
                      <table className="w-full text-left text-xs">
                        <thead className="bg-navy-950/70 text-slate-400">
                          <tr>
                            <th className="px-5 py-3">Window</th>
                            <th className="px-5 py-3">Start – End</th>
                            <th className="px-5 py-3">P(Real)</th>
                            <th className="px-5 py-3">P(Fake)</th>
                            <th className="px-5 py-3">Status</th>
                          </tr>
                        </thead>
                        <tbody className="divide-y divide-navy-800">
                          {det.segment_results.map((s) => (
                            <tr key={s.segment_index}>
                              <td className="px-5 py-2.5 font-mono text-slate-300">#{s.segment_index}</td>
                              <td className="px-5 py-2.5 font-mono text-slate-200">
                                {s.start_seconds.toFixed(2)}s – {s.end_seconds.toFixed(2)}s
                              </td>
                              <td className="px-5 py-2.5 font-mono text-emerald-300">
                                {(s.real_probability * 100).toFixed(1)}%
                              </td>
                              <td className="px-5 py-2.5 font-mono text-rose-300">
                                {(s.fake_probability * 100).toFixed(1)}%
                              </td>
                              <td className="px-5 py-2.5">
                                <span
                                  className={`rounded-full px-2.5 py-0.5 text-[10px] font-semibold ${
                                    s.is_suspicious
                                      ? 'bg-rose-500/15 text-rose-300'
                                      : 'bg-emerald-500/15 text-emerald-300'
                                  }`}
                                >
                                  {s.is_suspicious ? 'SUSPICIOUS' : 'BONAFIDE'}
                                </span>
                              </td>
                            </tr>
                          ))}
                        </tbody>
                      </table>
                    </div>
                  </div>
                )}
              </div>
            )}

            {/* Video Timeline Frames (Phase 7 upgraded) */}
            {det.media_type === 'video' && (
              <div className="cyber-card space-y-4 p-6">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <h3 className="flex items-center gap-2 text-lg font-semibold text-white">
                    <Video className="h-5 w-5 text-violet-400" /> Extracted Frame Timeline
                  </h3>
                  <p className="font-mono text-xs text-slate-400">
                    Extracted: {det.frames_extracted} | Analyzed: {det.frames_analyzed} | Suspicious:{' '}
                    {det.suspicious_frames_count}
                  </p>
                </div>

                {/* Suspicious Timestamp Quick-Jump */}
                {det.frames.some((f) => f.is_suspicious) && (
                  <div className="flex flex-wrap items-center gap-2 rounded-xl border border-rose-500/25 bg-rose-500/10 p-3 text-xs">
                    <span className="font-semibold text-rose-300">Suspicious Timestamps:</span>
                    {det.frames
                      .filter((f) => f.is_suspicious)
                      .map((f) => (
                        <a
                          key={f.id}
                          href={`#frame-card-${f.frame_index}`}
                          className="rounded-lg border border-rose-500/40 bg-navy-950 px-2.5 py-1 font-mono text-[11px] text-rose-200 hover:bg-rose-500/20"
                        >
                          {(f.timestamp_ms / 1000).toFixed(2)}s (#{f.frame_index})
                        </a>
                      ))}
                  </div>
                )}

                <div className="grid gap-4 sm:grid-cols-2 md:grid-cols-3 lg:grid-cols-4">
                  {det.frames.map((f) => {
                    const showOriginal = Boolean(frameOrigToggle[f.id]);
                    const imgSrc = f.gradcam_url && !showOriginal ? f.gradcam_url : f.frame_url;
                    return (
                      <div
                        id={`frame-card-${f.frame_index}`}
                        key={f.id}
                        className={`overflow-hidden rounded-xl border ${
                          f.is_suspicious ? 'border-rose-500/60' : 'border-navy-700'
                        } bg-navy-950`}
                      >
                        <img
                          src={buildAuthMediaUrl(imgSrc)}
                          alt={`Frame ${f.frame_index}`}
                          className="h-32 w-full object-cover"
                        />
                        <div className="space-y-1 p-2.5 text-[11px]">
                          <div className="flex items-center justify-between font-mono text-slate-300">
                            <span>#{f.frame_index}</span>
                            <span>{(f.timestamp_ms / 1000).toFixed(2)}s</span>
                          </div>
                          <p className="text-slate-400">Faces: {f.faces_detected}</p>
                          <p
                            className={`font-semibold ${
                              f.prediction_label === 'fake'
                                ? 'text-rose-400'
                                : f.prediction_label === 'real'
                                ? 'text-emerald-400'
                                : 'text-slate-500'
                            }`}
                          >
                            {f.prediction_label
                              ? `${f.prediction_label.toUpperCase()} (${((f.confidence_score || 0) * 100).toFixed(1)}%)`
                              : 'Not classified'}
                          </p>
                          {f.gradcam_url && (
                            <button
                              type="button"
                              onClick={() =>
                                setFrameOrigToggle((prev) => ({
                                  ...prev,
                                  [f.id]: !prev[f.id],
                                }))
                              }
                              className="mt-1 w-full rounded border border-indigo-500/30 bg-indigo-500/10 py-0.5 text-[10px] font-medium text-indigo-200 hover:bg-indigo-500/20"
                            >
                              {showOriginal ? 'Show Heatmap' : 'Show Original'}
                            </button>
                          )}
                        </div>
                      </div>
                    );
                  })}
                </div>
              </div>
            )}

            {/* AI Explanation Assistant (Phase 5) */}
            <ExplanationAssistant detectionId={det.id} />

            {/* Reports & Limitations */}
            {det.reports.length > 0 && (
              <div className="cyber-card space-y-2 p-6">
                <h3 className="font-semibold text-white">Generated PDF Reports</h3>
                {det.reports.map((r) => (
                  <a
                    key={r.id}
                    href={buildAuthMediaUrl(r.download_url)}
                    target="_blank"
                    rel="noreferrer"
                    className="flex items-center justify-between rounded-xl border border-navy-700 bg-navy-950 px-4 py-2.5 text-xs hover:border-indigo-500"
                  >
                    <span className="font-mono text-slate-200">{r.report_filename}</span>
                    <span className="inline-flex items-center gap-1.5 text-indigo-400">
                      <Download className="h-3.5 w-3.5" /> {(r.file_size_bytes / 1024).toFixed(1)} KB
                    </span>
                  </a>
                ))}
              </div>
            )}

            {det.limitations_note && (
              <div className="flex items-start gap-2 rounded-xl border border-navy-700 bg-navy-900/60 p-4 text-xs text-slate-400">
                <Info className="mt-0.5 h-4 w-4 shrink-0 text-cyan-400" />
                <p>{det.limitations_note}</p>
              </div>
            )}
          </>
        )}
      </div>
    </DashboardLayout>
  );
}
