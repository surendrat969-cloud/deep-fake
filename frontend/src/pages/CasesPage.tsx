import { useCallback, useEffect, useState, type FormEvent } from 'react';
import { Briefcase, Download, Plus, StickyNote } from 'lucide-react';
import { DashboardLayout } from '../components/DashboardLayout';
import { apiClient, buildAuthMediaUrl } from '../lib/api';

interface ForensicCase {
  id: number;
  case_code: string;
  title: string;
  description: string | null;
  status: string;
  priority: string;
  report_url: string;
  evidence: { id: number; detection_id: number | null; label: string; media_type: string }[];
  notes: { id: number; author_email: string; content: string; created_at: string }[];
  created_at: string;
}

export function CasesPage() {
  const [cases, setCases] = useState<ForensicCase[]>([]);
  const [selected, setSelected] = useState<ForensicCase | null>(null);
  const [title, setTitle] = useState('');
  const [priority, setPriority] = useState('medium');
  const [detIdInput, setDetIdInput] = useState('');
  const [noteInput, setNoteInput] = useState('');

  const load = useCallback(async () => {
    const res = await apiClient.get<ForensicCase[]>('/cases');
    setCases(res.data);
    if (selected) {
      setSelected(res.data.find((c) => c.id === selected.id) || null);
    }
  }, [selected?.id]);

  useEffect(() => {
    load().catch(() => setCases([]));
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  const createCase = async (e: FormEvent) => {
    e.preventDefault();
    if (!title.trim()) return;
    const res = await apiClient.post<ForensicCase>('/cases', { title, priority });
    setTitle('');
    setSelected(res.data);
    await load();
  };

  const addEvidence = async () => {
    if (!selected || !detIdInput) return;
    const res = await apiClient.post<ForensicCase>(`/cases/${selected.id}/evidence`, {
      detection_id: Number(detIdInput),
    });
    setDetIdInput('');
    setSelected(res.data);
    await load();
  };

  const addNote = async () => {
    if (!selected || !noteInput.trim()) return;
    const res = await apiClient.post<ForensicCase>(`/cases/${selected.id}/notes`, { content: noteInput });
    setNoteInput('');
    setSelected(res.data);
    await load();
  };

  const setStatus = async (status: string) => {
    if (!selected) return;
    const res = await apiClient.patch<ForensicCase>(`/cases/${selected.id}`, { status });
    setSelected(res.data);
    await load();
  };

  return (
    <DashboardLayout>
      <div className="space-y-6">
        <div>
          <h1 className="flex items-center gap-2 text-2xl font-bold text-white">
            <Briefcase className="h-6 w-6 text-indigo-400" /> Digital Forensic Case Management
          </h1>
          <p className="text-sm text-slate-400">
            Create investigation cases, link detection evidence, add timestamped notes, and export Case Summary PDFs.
          </p>
        </div>

        <form onSubmit={createCase} className="cyber-card flex flex-wrap gap-3 p-5">
          <input required value={title} onChange={(e) => setTitle(e.target.value)} placeholder="New investigation case title..." className="flex-1 rounded-xl border border-navy-700 bg-navy-950 px-3.5 py-2 text-sm text-white outline-none focus:border-indigo-500" />
          <select value={priority} onChange={(e) => setPriority(e.target.value)} className="rounded-xl border border-navy-700 bg-navy-950 px-3 py-2 text-xs text-white">
            <option value="low">Low</option><option value="medium">Medium</option><option value="high">High</option><option value="critical">Critical</option>
          </select>
          <button type="submit" className="inline-flex items-center gap-1.5 rounded-xl bg-cyber-gradient px-4 py-2 text-xs font-semibold text-white">
            <Plus className="h-4 w-4" /> Create Case
          </button>
        </form>

        <div className="grid gap-6 lg:grid-cols-3">
          <div className="cyber-card divide-y divide-navy-800 overflow-hidden">
            {cases.length === 0 ? (
              <p className="p-6 text-xs text-slate-500">No forensic cases yet.</p>
            ) : (
              cases.map((c) => (
                <button key={c.id} onClick={() => setSelected(c)} className={`w-full p-4 text-left transition hover:bg-navy-800/40 ${selected?.id === c.id ? 'bg-indigo-500/15' : ''}`}>
                  <p className="font-mono text-[11px] text-indigo-300">{c.case_code}</p>
                  <p className="font-medium text-white">{c.title}</p>
                  <p className="mt-0.5 text-[10px] uppercase text-slate-400">{c.status} &bull; {c.priority} &bull; {c.evidence.length} evidence</p>
                </button>
              ))
            )}
          </div>

          <div className="cyber-card space-y-5 p-6 lg:col-span-2">
            {!selected ? (
              <p className="py-12 text-center text-sm text-slate-500">Select a case to inspect evidence &amp; notes.</p>
            ) : (
              <>
                <div className="flex flex-wrap items-center justify-between gap-2 border-b border-navy-700 pb-4">
                  <div>
                    <p className="font-mono text-xs text-indigo-300">{selected.case_code}</p>
                    <h2 className="text-xl font-bold text-white">{selected.title}</h2>
                  </div>
                  <div className="flex flex-wrap items-center gap-2">
                    <select value={selected.status} onChange={(e) => setStatus(e.target.value)} className="rounded-lg border border-navy-700 bg-navy-950 px-2.5 py-1.5 text-xs text-white">
                      <option value="open">Open</option><option value="in_progress">In Progress</option><option value="closed">Closed</option>
                    </select>
                    <a href={buildAuthMediaUrl(selected.report_url)} target="_blank" rel="noreferrer" className="inline-flex items-center gap-1.5 rounded-lg border border-indigo-500/40 bg-indigo-500/15 px-3 py-1.5 text-xs text-indigo-200">
                      <Download className="h-3.5 w-3.5" /> Case PDF
                    </a>
                  </div>
                </div>

                <div className="space-y-2">
                  <p className="text-xs font-semibold text-slate-300">Linked Detection Evidence</p>
                  <div className="flex gap-2">
                    <input value={detIdInput} onChange={(e) => setDetIdInput(e.target.value)} placeholder="Detection ID (e.g. 6)" className="w-48 rounded-lg border border-navy-700 bg-navy-950 px-3 py-1.5 text-xs text-white" />
                    <button onClick={addEvidence} className="rounded-lg border border-cyan-500/40 bg-cyan-500/15 px-3 py-1.5 text-xs text-cyan-200">Attach</button>
                  </div>
                  <div className="space-y-1">
                    {selected.evidence.map((e) => (
                      <div key={e.id} className="flex items-center justify-between rounded-lg bg-navy-950 px-3 py-2 text-xs">
                        <span className="text-slate-200">{e.label}</span>
                        <span className="font-mono text-slate-400">#{e.detection_id} ({e.media_type})</span>
                      </div>
                    ))}
                  </div>
                </div>

                <div className="space-y-2">
                  <p className="flex items-center gap-1.5 text-xs font-semibold text-slate-300"><StickyNote className="h-3.5 w-3.5 text-amber-400" /> Investigator Notes</p>
                  <div className="flex gap-2">
                    <input value={noteInput} onChange={(e) => setNoteInput(e.target.value)} placeholder="Add observation or finding..." className="flex-1 rounded-lg border border-navy-700 bg-navy-950 px-3 py-1.5 text-xs text-white" />
                    <button onClick={addNote} className="rounded-lg border border-indigo-500/40 bg-indigo-500/15 px-3 py-1.5 text-xs text-indigo-200">Add Note</button>
                  </div>
                  <div className="space-y-1.5">
                    {selected.notes.map((n) => (
                      <div key={n.id} className="rounded-lg bg-navy-950 p-3 text-xs">
                        <p className="text-[10px] text-slate-500">{n.author_email} &bull; {new Date(n.created_at).toLocaleString()}</p>
                        <p className="mt-1 text-slate-200">{n.content}</p>
                      </div>
                    ))}
                  </div>
                </div>
              </>
            )}
          </div>
        </div>
      </div>
    </DashboardLayout>
  );
}
