import { Link, NavLink } from 'react-router-dom';
import {
  Activity,
  AudioWaveform,
  BarChart3,
  Briefcase,
  Cpu,
  Eye,
  FileCheck2,
  Files,
  FileText,
  History,
  Image as ImageIcon,
  Layers,
  LayoutDashboard,
  Shield,
  User,
  Users,
  Video,
} from 'lucide-react';
import type { ReactNode } from 'react';
import { useAuth } from '../context/AuthContext';

export function DashboardLayout({ children }: { children: ReactNode }) {
  const { user } = useAuth();

  const itemClass = ({ isActive }: { isActive: boolean }) =>
    `flex items-center gap-2.5 rounded-xl px-3 py-2 text-sm font-medium transition ${
      isActive
        ? 'bg-indigo-500/20 text-indigo-300 border border-indigo-500/30'
        : 'text-slate-400 hover:bg-navy-800 hover:text-slate-100 border border-transparent'
    }`;

  return (
    <div className="mx-auto flex max-w-7xl flex-col gap-6 px-4 py-8 sm:px-6 lg:flex-row">
      <aside className="w-full shrink-0 lg:w-60">
        <div className="cyber-card sticky top-24 space-y-6 p-4">
          <div>
            <p className="mb-2 px-3 text-[10px] font-semibold uppercase tracking-wider text-slate-500">
              Detection Studio
            </p>
            <nav className="space-y-1">
              <NavLink to="/dashboard" className={itemClass}><LayoutDashboard className="h-4 w-4" /> Dashboard</NavLink>
              <NavLink to="/detect/image" className={itemClass}><ImageIcon className="h-4 w-4" /> Image Detection</NavLink>
              <NavLink to="/detect/video" className={itemClass}><Video className="h-4 w-4" /> Video Detection</NavLink>
              <NavLink to="/detect/audio" className={itemClass}><AudioWaveform className="h-4 w-4" /> Audio Detection</NavLink>
              <NavLink to="/explainable-ai" className={itemClass}><Eye className="h-4 w-4" /> Explainable AI</NavLink>
              <NavLink to="/history" className={itemClass}><History className="h-4 w-4" /> History</NavLink>
              <NavLink to="/reports" className={itemClass}><FileText className="h-4 w-4" /> Reports</NavLink>
              <NavLink to="/profile" className={itemClass}><User className="h-4 w-4" /> Profile</NavLink>
            </nav>
          </div>

          <div className="border-t border-navy-700 pt-4">
            <p className="mb-2 px-3 text-[10px] font-semibold uppercase tracking-wider text-cyan-400">
              Forensics Suite
            </p>
            <nav className="space-y-1">
              <NavLink to="/multimodal" className={itemClass}><Layers className="h-4 w-4" /> Multimodal</NavLink>
              <NavLink to="/provenance" className={itemClass}><FileCheck2 className="h-4 w-4" /> Provenance (C2PA)</NavLink>
              <NavLink to="/benchmarks" className={itemClass}><BarChart3 className="h-4 w-4" /> Benchmarks</NavLink>
              <NavLink to="/robustness" className={itemClass}><Activity className="h-4 w-4" /> Robustness</NavLink>
              <NavLink to="/cases" className={itemClass}><Briefcase className="h-4 w-4" /> Forensic Cases</NavLink>
              <NavLink to="/bulk" className={itemClass}><Files className="h-4 w-4" /> Bulk Detection</NavLink>
            </nav>
          </div>

          {user?.role === 'admin' && (
            <div className="border-t border-navy-700 pt-4">
              <p className="mb-2 px-3 text-[10px] font-semibold uppercase tracking-wider text-violet-400">
                Administration
              </p>
              <nav className="space-y-1">
                <NavLink to="/admin" end className={itemClass}><Shield className="h-4 w-4" /> Admin Overview</NavLink>
                <NavLink to="/admin/users" className={itemClass}><Users className="h-4 w-4" /> User Management</NavLink>
                <NavLink to="/admin/models" className={itemClass}><Cpu className="h-4 w-4" /> Model Management</NavLink>
                <NavLink to="/admin/analytics" className={itemClass}><BarChart3 className="h-4 w-4" /> Analytics &amp; Logs</NavLink>
              </nav>
            </div>
          )}

          <div className="rounded-xl border border-navy-700 bg-navy-950/70 p-3 text-xs text-slate-400">
            <p className="mb-1 flex items-center gap-1.5 font-medium text-slate-200">
              <Activity className="h-3.5 w-3.5 text-cyan-400" /> Honest Inference
            </p>
            No fabricated predictions. Un-trained models report status transparently.
            <Link to="/about" className="mt-1 block text-indigo-400 hover:underline">
              Learn more &rarr;
            </Link>
          </div>
        </div>
      </aside>
      <main className="min-w-0 flex-1">{children}</main>
    </div>
  );
}
