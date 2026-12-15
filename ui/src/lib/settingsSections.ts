import type { ChangeEvent } from 'react'
import type { SxProps, Theme } from '@mui/material/styles'

import type { SettingsData } from '../api/types'
import type { SettingsDraft } from '../hooks/useSettingsDraft'
import { FAVICON_KEYS } from './favicon'
import { SECRET_SET } from './settingsDraft'

/** Card sx for a Settings section: the border turns amber while it has unsaved edits. */
export const settingsCardSx = (dirty: boolean): SxProps<Theme> => ({
  mb: 2,
  scrollMarginTop: { xs: 120, md: 120 },
  borderColor: dirty ? 'warning.main' : undefined,
})

/** TextField props bound to one draft key: value, change handler and the inline error. */
export const draftField = (draft: SettingsDraft, key: string, helper?: string) => ({
  value: draft.value(key),
  onChange: (e: ChangeEvent<HTMLInputElement | HTMLTextAreaElement>) => draft.set(key, e.target.value),
  error: !!draft.errors[key],
  helperText: draft.errors[key] ?? helper,
})

/** Settings key for the instance name. */
export const NAME_KEY = 'instance_name'

/** Settings key that lets the dashboard name win over -name / AST_INSTANCE_NAME. */
export const OVERRIDE_KEY = 'instance_name_override'

/**
 * The General card's saved values. With an external name and no stored one, the name starts as
 * the current name so checking the override box does not look like a rename.
 */
export const generalSaved = (data: SettingsData): Record<string, string> => ({
  [NAME_KEY]: data.InstanceNameExternal ? data.InstanceName || data.InstanceNameEffective || '' : (data.InstanceName ?? ''),
  [OVERRIDE_KEY]: String(!!data.InstanceNameOverride),
  [FAVICON_KEYS.mode]: data.InstanceFaviconMode || 'default',
  [FAVICON_KEYS.color]: data.InstanceFaviconColor ?? '',
  [FAVICON_KEYS.badge]: data.InstanceFaviconBadge ?? '',
  [FAVICON_KEYS.override]: String(!!data.InstanceFaviconOverride),
})

/** The Performance card's saved values; the probe interval only when the server reports it. */
export const performanceSaved = (data: SettingsData): Record<string, string> => ({
  idle_unload_minutes: String(data.IdleUnloadMinutes),
  EMBED_REMOTE_TIMEOUT: data.EmbedRemoteTimeout ?? '',
  ...(data.EmbedProbeIntervalSec != null ? { embed_probe_interval_seconds: String(data.EmbedProbeIntervalSec) } : {}),
})

export const virtualContextSaved = (data: SettingsData): Record<string, string> => ({
  context_max_notes_session: String(data.ContextMaxNotesSession),
  context_max_tokens_session: String(data.ContextMaxTokensSession),
  context_max_notes_global: String(data.ContextMaxNotesGlobal),
  context_max_tokens_global: String(data.ContextMaxTokensGlobal),
})

/** Embedding secrets: the API only says whether they are set. */
export const EMBED_SECRET_KEYS = ['EMBED_HTTP_BEARER', 'EMBED_OPENAI_API_KEY']

/** Stored value for "pick the device automatically". */
export const ONNX_PROVIDER_AUTO = 'auto'

/** The connection fields of every backend, as saved. Both embedder cards edit these keys. */
const backendFieldsSaved = (data: SettingsData): Record<string, string> => ({
  EMBED_HTTP_URL: data.EmbedHTTPURL ?? '',
  EMBED_HTTP_BEARER: data.EmbedHTTPBearerSet ? SECRET_SET : '',
  OLLAMA_HOST: data.EmbedOllamaHost ?? '',
  OLLAMA_EMBED_MODEL: data.EmbedOllamaModel ?? '',
  EMBED_OPENAI_BASE_URL: data.EmbedOpenAIBaseURL ?? '',
  EMBED_OPENAI_API_KEY: data.EmbedOpenAIAPIKeySet ? SECRET_SET : '',
  EMBED_OPENAI_MODEL: data.EmbedOpenAIModel ?? '',
  EMBED_OPENAI_DIMENSIONS: data.EmbedOpenAIDimensions ?? '',
  EMBED_DOCKER_URL: data.EmbedDockerURL ?? '',
  EMBED_DOCKER_MODEL: data.EmbedDockerModel ?? '',
  EMBED_DOCKER_DIMENSIONS: data.EmbedDockerDimensions ?? '',
})

/** Embedder 1 (the primary): its backend, that backend's fields and its worker pool. */
export const embeddingSaved = (data: SettingsData): Record<string, string> => ({
  EMBED_BACKEND: data.EmbedBackend || 'onnx',
  EMBED_ONNX_PROVIDER: data.EmbedOnnxProvider || ONNX_PROVIDER_AUTO,
  MODEL_DIR: data.EmbedModelDir ?? '',
  ...backendFieldsSaved(data),
  ...(data.EmbedWorkers != null ? { EMBED_WORKERS: String(data.EmbedWorkers) } : {}),
  embed_worker_max: String(data.EmbedWorkerMax ?? 15),
})

/** Section id of the second embedder's card. */
export const SECOND_EMBEDDER_SECTION_ID = 'embedder-2'

/** Stored device value for "same device as embedder 1". */
export const ONNX_PROVIDER_INHERIT = 'inherit'

/** Embedder 2 (the server's aux pool): its backend, that backend's fields and its worker pool. */
export const secondEmbedderSaved = (data: SettingsData): Record<string, string> => ({
  EMBED_AUX_BACKEND: data.EmbedAuxBackend || 'onnx',
  EMBED_AUX_ONNX_PROVIDER: data.EmbedAuxOnnxProvider || ONNX_PROVIDER_INHERIT,
  ...backendFieldsSaved(data),
  EMBED_AUX_WORKERS: String(data.EmbedAuxWorkers ?? 0),
  embed_aux_worker_max: String(data.EmbedAuxWorkerMax ?? 10),
})

/** The embedding settings keys each backend reads; a card shows only its backend's. */
export const EMBED_BACKEND_KEYS: Record<string, string[]> = {
  onnx: ['EMBED_ONNX_PROVIDER', 'MODEL_DIR'],
  http: ['EMBED_HTTP_URL', 'EMBED_HTTP_BEARER'],
  ollama: ['OLLAMA_HOST', 'OLLAMA_EMBED_MODEL'],
  openai: ['EMBED_OPENAI_BASE_URL', 'EMBED_OPENAI_API_KEY', 'EMBED_OPENAI_MODEL', 'EMBED_OPENAI_DIMENSIONS'],
  docker: ['EMBED_DOCKER_URL', 'EMBED_DOCKER_MODEL', 'EMBED_DOCKER_DIMENSIONS'],
}

/** The backends an embedder can use, with the names shown in the selects. */
export const EMBED_BACKEND_OPTIONS: [string, string][] = [
  ['onnx', 'onnx (local model)'],
  ['http', 'http'],
  ['ollama', 'ollama'],
  ['openai', 'openai / litellm'],
  ['docker', 'docker (Model Runner)'],
]

/** Embedding keys that take effect only after ast-mcp restarts. */
export const EMBED_RESTART_KEYS = ['MODEL_DIR']

export const watcherSaved = (data: SettingsData): Record<string, string> => ({
  watcher_ignore_globs: data.WatcherIgnoreGlobs ?? '',
  index_log_files: String(!!data.IndexLogFiles),
})

export const retentionSaved = (data: SettingsData): Record<string, string> => ({
  query_retention_max_age_days: String(data.QueryRetentionMaxAgeDays),
})

export const storageSaved = (data: SettingsData): Record<string, string> => ({
  transcript_usage_ingest: String(!!data.TranscriptUsageIngest),
})

/** Settings key for the host's smartctl_exporter /metrics URL. */
export const HOST_DISK_KEY = 'host_disk_health_url'

/** The full setup guide, linked from the Host disks card. */
export const HOST_DISK_DOC_URL = 'https://github.com/coma-toast/dragonfly/blob/main/docs/host-disk-health.md'

export const hostDiskSaved = (data: SettingsData): Record<string, string> => ({
  [HOST_DISK_KEY]: data.HostDiskHealthURL ?? '',
})

/** The server's URL check, run before Save: empty, or http(s) with a host and no user:password. */
export const httpURLError = (value: string, example = 'http://192.168.1.10:9633/metrics'): string | undefined => {
  const v = value.trim()
  if (v === '') return undefined
  if (!/^https?:\/\//i.test(v)) return 'Must start with http:// or https://'
  let u: URL
  try {
    u = new URL(v)
  } catch {
    return 'Not a valid URL'
  }
  if (!u.hostname) return `Needs a host, e.g. ${example}`
  if (u.username || u.password) return 'Must not contain a user name or password'
  return undefined
}

/** The server's URL check for host disk health, run before Save. */
export const hostDiskURLError = (value: string): string | undefined => httpURLError(value, 'http://192.168.1.10:9633/metrics')

export const DRAGONFLY_ENGINE_URL_KEY = 'dragonfly_engine_url'
export const DRAGONFLY_ENGINE_API_KEY = 'dragonfly_engine_api_key'
export const DRAGONFLY_ENGINE_SECRET_KEYS = [DRAGONFLY_ENGINE_API_KEY]

export const dragonflyEngineSaved = (data: SettingsData): Record<string, string> => ({
  [DRAGONFLY_ENGINE_URL_KEY]: data.DragonflyEngineURL ?? '',
  [DRAGONFLY_ENGINE_API_KEY]: data.DragonflyEngineAPIKeySet ? SECRET_SET : '',
})

/** Client-side URL validation for Dragonfly Engine URL before Save. */
export const dragonflyEngineURLError = (value: string): string | undefined => httpURLError(value, 'http://127.0.0.1:8000')
