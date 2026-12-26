import { useState } from 'react';
import { Link, NavLink, useNavigate } from 'react-router-dom';
import { LayoutDashboard, LogOut, Menu, ShieldCheck, User as UserIcon, X } from 'lucide-react';
import { useAuth } from '../context/AuthContext';

export function Navbar() {
  const { user, logout } = useAuth();
  const navigate = useNavigate();
  const [open, setOpen] = useState(false);

  const linkClass = ({ isActive }: { isActive: boolean }) =>
    `text-sm font-medium transition ${
      isActive ? 'text-indigo-400' : 'text-slate-300 hover:text-white'
    }`;

  const handleLogout = async () => {
    await logout();
    navigate('/');
    setOpen(false);
  };

  return (
    <header className="sticky top-0 z-50 border-b border-navy-700/70 bg-obsidian/85 backdrop-blur-xl">
      <div className="mx-auto flex max-w-7xl items-center justify-between px-4 py-3.5 sm:px-6">
        <Link to="/" className="flex items-center gap-2.5">
          <div className="flex h-9 w-9 items-center justify-center rounded-xl bg-cyber-gradient shadow-lg shadow-indigo-500/25">
            <ShieldCheck className="h-5 w-5 text-white" />
          </div>
          <div className="leading-tight">
            <p className="text-sm font-bold tracking-tight text-white">DeepTrust XAI</p>
            <p className="text-[10px] text-slate-400">Explainable Deepfake Detection</p>
          </div>
        </Link>

        <nav className="hidden items-center gap-6 lg:flex">
          <NavLink to="/" end className={linkClass}>Home</NavLink>
          <NavLink to="/features" className={linkClass}>Features</NavLink>
          <NavLink to="/detect/image" className={linkClass}>Image</NavLink>
          <NavLink to="/detect/video" className={linkClass}>Video</NavLink>
          <NavLink to="/detect/audio" className={linkClass}>Audio</NavLink>
          <NavLink to="/explainable-ai" className={linkClass}>Explainable AI</NavLink>
          <NavLink to="/about" className={linkClass}>About</NavLink>
          <NavLink to="/contact" className={linkClass}>Contact</NavLink>
        </nav>

        <div className="hidden items-center gap-3 lg:flex">
          {user ? (
            <>
              <Link
                to="/dashboard"
                className="inline-flex items-center gap-1.5 rounded-lg border border-navy-700 bg-navy-900 px-3 py-1.5 text-xs font-medium text-slate-200 hover:border-indigo-500/50 hover:text-white"
              >
                <LayoutDashboard className="h-3.5 w-3.5 text-indigo-400" /> Dashboard
              </Link>
              {user.role === 'admin' && (
                <Link
                  to="/admin"
                  className="rounded-lg border border-violet-500/40 bg-violet-500/10 px-3 py-1.5 text-xs font-medium text-violet-300 hover:bg-violet-500/20"
                >
                  Admin
                </Link>
              )}
              <Link
                to="/profile"
                className="flex h-8 w-8 items-center justify-center rounded-lg border border-navy-700 bg-navy-900 text-slate-300 hover:text-white"
                title={user.full_name}
              >
                <UserIcon className="h-4 w-4" />
              </Link>
              <button
                onClick={handleLogout}
                className="flex h-8 w-8 items-center justify-center rounded-lg border border-navy-700 bg-navy-900 text-slate-400 hover:border-rose-500/50 hover:text-rose-300"
                title="Sign out"
              >
                <LogOut className="h-4 w-4" />
              </button>
            </>
          ) : (
            <>
              <Link to="/login" className="text-sm font-medium text-slate-300 hover:text-white">
                Login
              </Link>
              <Link
                to="/register"
                className="rounded-xl bg-cyber-gradient px-4 py-2 text-xs font-semibold text-white shadow-lg shadow-indigo-500/25 transition hover:opacity-95"
              >
                Start Detection
              </Link>
            </>
          )}
        </div>

        <button
          className="rounded-lg border border-navy-700 p-2 text-slate-300 lg:hidden"
          onClick={() => setOpen((v) => !v)}
          aria-label="Toggle menu"
        >
          {open ? <X className="h-5 w-5" /> : <Menu className="h-5 w-5" />}
        </button>
      </div>

      {open && (
        <div className="border-t border-navy-700 bg-navy-950 px-4 py-4 lg:hidden">
          <div className="flex flex-col gap-3">
            <NavLink to="/" end className={linkClass} onClick={() => setOpen(false)}>Home</NavLink>
            <NavLink to="/features" className={linkClass} onClick={() => setOpen(false)}>Features</NavLink>
            <NavLink to="/detect/image" className={linkClass} onClick={() => setOpen(false)}>Image Detection</NavLink>
            <NavLink to="/detect/video" className={linkClass} onClick={() => setOpen(false)}>Video Detection</NavLink>
            <NavLink to="/detect/audio" className={linkClass} onClick={() => setOpen(false)}>Audio Detection</NavLink>
            <NavLink to="/explainable-ai" className={linkClass} onClick={() => setOpen(false)}>Explainable AI</NavLink>
            <NavLink to="/about" className={linkClass} onClick={() => setOpen(false)}>About</NavLink>
            <NavLink to="/contact" className={linkClass} onClick={() => setOpen(false)}>Contact</NavLink>
            <hr className="border-navy-700" />
            {user ? (
              <>
                <Link to="/dashboard" className="text-sm text-indigo-300" onClick={() => setOpen(false)}>Dashboard</Link>
                <Link to="/history" className="text-sm text-slate-300" onClick={() => setOpen(false)}>Detection History</Link>
                <Link to="/reports" className="text-sm text-slate-300" onClick={() => setOpen(false)}>Reports</Link>
                <Link to="/profile" className="text-sm text-slate-300" onClick={() => setOpen(false)}>Profile</Link>
                {user.role === 'admin' && (
                  <Link to="/admin" className="text-sm text-violet-300" onClick={() => setOpen(false)}>Admin Dashboard</Link>
                )}
                <button onClick={handleLogout} className="text-left text-sm text-rose-400">Sign Out</button>
              </>
            ) : (
              <>
                <Link to="/login" className="text-sm text-slate-300" onClick={() => setOpen(false)}>Login</Link>
                <Link to="/register" className="text-sm font-semibold text-indigo-400" onClick={() => setOpen(false)}>Create Account</Link>
              </>
            )}
          </div>
        </div>
      )}
    </header>
  );
}
