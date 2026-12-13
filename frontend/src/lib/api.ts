export interface TemporalInfo {
  occurrence_prob: number | null;
  shape_k: number | null;
  scale_lambda: number | null;
  survival_horizon: number | null;
  hazard_now: number | null;
  median_onset: number | null;
  mean_onset: number | null;
  conditional_next: number | null;
  overdue_factor: number | null;
  tail_alpha: number | null;
  severity_mean: number | null;
  tail_es: number | null;
  risk_score: number | null;
}

export interface Actor {
  name: string;
  role: string;
  influence: number;
  age?: number | null;
  tenure_years?: number | null;
  stress?: number | null;
}

export interface Citation {
  title: string;
  url: string;
  snippet: string;
  source: string;
  retrieved_at: string;
}

export interface UserSource {
  title: string;
  url: string;
  text: string;
}

export interface PsychEvent {
  name: string;
  description: string;
  probability: number;
  magnitude: number;
  trend: "rising" | "stable" | "declining" | "volatile";
  radiant: boolean;
  year: number;
  date: string;
  duration: string;
  temporal?: TemporalInfo | null;
  probability_ci?: number[] | null;
  actors?: Actor[];
  citations?: Citation[];
}

export interface PredictionNode {
  id: string;
  depth: number;
  parent_id: string | null;
  branch_type: "same" | "max" | "min";
  event: PsychEvent;
  stability_index: number;
  /** Optimistic/pessimistic branch probabilities as the model computed them.
   *  Null for predictions saved before the backend stopped discarding them. */
  p_max?: number | null;
  p_min?: number | null;
  children: PredictionNode[];
}

export interface PredictionResult {
  prediction_id: string;
  prompt_used: string;
  prediction_depth: number;
  coherence_index: number;
  summary: string;
  graph_nodes: PredictionNode[];
  context_used: string[];
  sources?: Citation[];
  model_used: string;
  timestamp: number;
}

const API_BASE = process.env.NEXT_PUBLIC_API_URL || "http://localhost:8000";

export async function generatePrediction(
  prompt: string,
  depth: number,
  model?: string,
  extraSources?: UserSource[]
): Promise<PredictionResult> {
  const res = await fetch(`${API_BASE}/predict`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      prompt,
      prediction_depth: depth,
      model,
      extra_sources: extraSources ?? [],
    }),
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({ detail: "Unknown error" }));
    throw new Error(err.detail || `HTTP ${res.status}`);
  }
  const json = await res.json();
  return json.data as PredictionResult;
}

export async function fetchModels(): Promise<{ models: string[]; ollama_available: boolean }> {
  const res = await fetch(`${API_BASE}/models`);
  return res.json();
}

export async function fetchPrediction(id: string): Promise<PredictionResult> {
  const res = await fetch(`${API_BASE}/predictions/${id}`);
  if (!res.ok) {
    const err = await res.json().catch(() => ({ detail: "Unknown error" }));
    throw new Error(err.detail || `HTTP ${res.status}`);
  }
  const json = await res.json();
  return json.data as PredictionResult;
}
