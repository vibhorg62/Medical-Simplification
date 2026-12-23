import { HealthStatus, SimplifyResponse } from '../types/api';

const API_BASE = import.meta.env.VITE_API_BASE_URL || '/api';

export async function fetchHealth(): Promise<HealthStatus> {
  try {
    const res = await fetch(`${API_BASE}/health`);
    if (!res.ok) {
      throw new Error(`Health check failed: HTTP ${res.status}`);
    }
    return await res.json();
  } catch (err) {
    // If proxy failed, try direct connection to backend at :8000
    if (API_BASE === '/api') {
      const directRes = await fetch('http://127.0.0.1:8000/health');
      if (!directRes.ok) {
        throw new Error(`Health check failed: HTTP ${directRes.status}`);
      }
      return await directRes.json();
    }
    throw err;
  }
}

export async function simplifyMedicalText(text: string): Promise<SimplifyResponse> {
  const trimmed = text.trim();
  if (!trimmed) {
    throw new Error('Please enter medical text before requesting simplification.');
  }

  let endpoint = `${API_BASE}/simplify`;
  try {
    const res = await fetch(endpoint, {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
      },
      body: JSON.stringify({ text: trimmed }),
    });

    if (!res.ok) {
      const errorData = await res.json().catch(() => ({}));
      const msg = errorData.detail || `Server error (HTTP ${res.status})`;
      throw new Error(msg);
    }

    return await res.json();
  } catch (err: any) {
    // Fallback attempt to direct backend if proxy is not routing
    if (API_BASE === '/api' && err.message.includes('Failed to fetch')) {
      const directRes = await fetch('http://127.0.0.1:8000/simplify', {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
        },
        body: JSON.stringify({ text: trimmed }),
      });

      if (!directRes.ok) {
        const errorData = await directRes.json().catch(() => ({}));
        throw new Error(errorData.detail || `Server error (HTTP ${directRes.status})`);
      }

      return await directRes.json();
    }
    throw err;
  }
}
