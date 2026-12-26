import axios from 'axios';

function normalizeApiBaseUrl(raw: string | undefined): string {
  const base = (raw || 'http://localhost:8000/api/v1').trim().replace(/\/+$/, '');
  return base.endsWith('/api/v1') ? base : `${base}/api/v1`;
}

export const API_BASE_URL = normalizeApiBaseUrl(import.meta.env.VITE_API_BASE_URL);

const ORIGIN_BASE = API_BASE_URL.replace(/\/api\/v1\/?$/, '');

export const ACCESS_TOKEN_KEY = 'edds_access_token';
export const REFRESH_TOKEN_KEY = 'edds_refresh_token';

export const apiClient = axios.create({
  baseURL: API_BASE_URL,
  timeout: 60000,
  headers: {
    'Content-Type': 'application/json',
  },
});

apiClient.interceptors.request.use((config) => {
  const token = localStorage.getItem(ACCESS_TOKEN_KEY);
  if (token) {
    config.headers.Authorization = `Bearer ${token}`;
  }
  return config;
});

apiClient.interceptors.response.use(
  (response) => response,
  async (error) => {
    const original = error.config;
    if (
      error.response?.status === 401 &&
      !original?._retry &&
      !original?.url?.includes('/auth/login') &&
      !original?.url?.includes('/auth/refresh')
    ) {
      const refresh = localStorage.getItem(REFRESH_TOKEN_KEY);
      if (refresh) {
        original._retry = true;
        try {
          const res = await axios.post(`${API_BASE_URL}/auth/refresh`, {
            refresh_token: refresh,
          });
          localStorage.setItem(ACCESS_TOKEN_KEY, res.data.access_token);
          localStorage.setItem(REFRESH_TOKEN_KEY, res.data.refresh_token);
          original.headers.Authorization = `Bearer ${res.data.access_token}`;
          return apiClient(original);
        } catch {
          localStorage.removeItem(ACCESS_TOKEN_KEY);
          localStorage.removeItem(REFRESH_TOKEN_KEY);
        }
      }
    }
    return Promise.reject(error);
  }
);

/** Build an authenticated URL for <img>, <video>, and direct PDF download links. */
export function buildAuthMediaUrl(path: string | null | undefined): string {
  if (!path) return '';
  const token = localStorage.getItem(ACCESS_TOKEN_KEY);
  const full = path.startsWith('http') ? path : `${ORIGIN_BASE}${path}`;
  if (!token) return full;
  const sep = full.includes('?') ? '&' : '?';
  return `${full}${sep}token=${encodeURIComponent(token)}`;
}
