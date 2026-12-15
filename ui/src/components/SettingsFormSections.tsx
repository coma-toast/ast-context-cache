import { useState, type ReactNode } from 'react'
import ExpandMoreIcon from '@mui/icons-material/ExpandMore'
import {
  Accordion,
  AccordionDetails,
  AccordionSummary,
  Box,
  Button,
  Card,
  CardContent,
  Chip,
  FormControl,
  FormControlLabel,
  FormHelperText,
  InputLabel,
  Link,
  MenuItem,
  Select,
  Stack,
  Switch,
  TextField,
  Typography,
} from '@mui/material'

import { api } from '../api/client'
import { OnnxRuntimeSection } from './OnnxRuntimeSection'
import type { HostDiskTestResult, SettingsData } from '../api/types'
import { useToast } from '../context/ToastContext'
import { useSettingsDraft, type SettingsDraft } from '../hooks/useSettingsDraft'
import { SECRET_SET } from '../lib/settingsDraft'
import {
  draftField,
  EMBED_BACKEND_KEYS,
  EMBED_BACKEND_OPTIONS,
  EMBED_RESTART_KEYS,
  EMBED_SECRET_KEYS,
  embeddingSaved,
  ONNX_PROVIDER_INHERIT,
  SECOND_EMBEDDER_SECTION_ID,
  secondEmbedderSaved,
  HOST_DISK_DOC_URL,
  HOST_DISK_KEY,
  hostDiskSaved,
  hostDiskURLError,
  performanceSaved,
  retentionSaved,
  settingsCardSx,
  virtualContextSaved,
  watcherSaved,
} from '../lib/settingsSections'
import { SettingsSaveBar } from './SettingsSaveBar'

/** A settings card around a draft: amber border while dirty, Save / Discard at the bottom. */
const DraftCard = ({ id, title, draft, children }: { id: string; title: string; draft: SettingsDraft; children: ReactNode }) => (
  <Card variant="outlined" id={`settings-${id}`} sx={settingsCardSx(draft.dirty)}>
    <CardContent>
      <Typography variant="subtitle1" gutterBottom>
        {title}
      </Typography>
      {children}
      <SettingsSaveBar draft={draft} label={title} />
    </CardContent>
  </Card>
)

/** A select bound to one draft key, with the key's error under it. */
const DraftSelect = ({ draft, k, label, options, minWidth = 160 }: { draft: SettingsDraft; k: string; label: string; options: [string, string][]; minWidth?: number }) => (
  <FormControl size="small" sx={{ minWidth }} error={!!draft.errors[k]}>
    <InputLabel id={`${k}-label`}>{label}</InputLabel>
    <Select labelId={`${k}-label`} label={label} value={draft.value(k)} onChange={(e) => draft.set(k, String(e.target.value))}>
      {options.map(([value, text]) => (
        <MenuItem key={value} value={value}>
          {text}
        </MenuItem>
      ))}
    </Select>
    {draft.errors[k] && <FormHelperText>{draft.errors[k]}</FormHelperText>}
  </FormControl>
)

/** An on/off setting stored as "true" / "false". */
const DraftSwitch = ({ draft, k, label }: { draft: SettingsDraft; k: string; label: string }) => (
  <>
    <FormControlLabel
      control={<Switch size="small" checked={draft.value(k) === 'true'} onChange={(e) => draft.set(k, String(e.target.checked))} />}
      label={label}
    />
    {draft.errors[k] && <FormHelperText error>{draft.errors[k]}</FormHelperText>}
  </>
)

/**
 * A write-only secret: the field starts blank and blank means unchanged. When one is stored,
 * Clear marks it for removal on Save.
 */
export const SecretField = ({ draft, k, label, saved }: { draft: SettingsDraft; k: string; label: string; saved: Record<string, string> }) => {
  const cleared = saved[k] === SECRET_SET && !draft.secretSet(k) && draft.value(k) === ''
  const helper = cleared ? 'Removed when you save' : draft.secretSet(k) ? 'Saved. Leave blank to keep it, or type a new one.' : 'Not set'
  return (
    <Stack direction="row" spacing={1} sx={{ alignItems: 'flex-start' }}>
      <TextField
        label={label}
        size="small"
        fullWidth
        type="password"
        autoComplete="new-password"
        placeholder={draft.secretSet(k) ? '••••••••' : ''}
        {...draftField(draft, k, helper)}
      />
      {draft.secretSet(k) && (
        <Button size="small" color="warning" onClick={() => draft.clearSecret(k)} sx={{ mt: 0.5 }}>
          Clear
        </Button>
      )}
    </Stack>
  )
}

export const PerformanceSection = ({ data }: { data: SettingsData }) => {
  const draft = useSettingsDraft('performance', 'Performance', performanceSaved(data))
  return (
    <DraftCard id="performance" title="Performance" draft={draft}>
      <Stack direction="row" spacing={2} sx={{ flexWrap: 'wrap' }} useFlexGap>
        <TextField label="Idle unload (minutes)" type="number" size="small" {...draftField(draft, 'idle_unload_minutes', 'A local model unloads after this long unused. 0 never unloads.')} />
        <TextField
          label="Request timeout"
          size="small"
          placeholder="300s"
          {...draftField(draft, 'EMBED_REMOTE_TIMEOUT', 'One request to a remote embedder: 90s, 5m… Empty uses 300s.')}
        />
        {data.EmbedProbeIntervalSec != null && (
          <TextField
            label="Probe interval (sec)"
            type="number"
            size="small"
            slotProps={{ htmlInput: { min: 5, max: 600 } }}
            {...draftField(draft, 'embed_probe_interval_seconds', 'How often a remote embedder is checked.')}
          />
        )}
      </Stack>
    </DraftCard>
  )
}

export const VirtualContextSection = ({ data }: { data: SettingsData }) => {
  const { showToast } = useToast()
  const draft = useSettingsDraft('virtual', 'Virtual context', virtualContextSaved(data))
  return (
    <DraftCard id="virtual" title="Virtual context" draft={draft}>
      <Stack direction="row" spacing={2} sx={{ flexWrap: 'wrap' }} useFlexGap>
        <TextField label="Max notes / session" type="number" size="small" {...draftField(draft, 'context_max_notes_session')} />
        <TextField label="Max tokens / session" type="number" size="small" {...draftField(draft, 'context_max_tokens_session')} />
        <TextField label="Max notes global" type="number" size="small" {...draftField(draft, 'context_max_notes_global')} />
        <TextField label="Max tokens global" type="number" size="small" {...draftField(draft, 'context_max_tokens_global')} />
      </Stack>
      <Box sx={{ mt: 2, p: 2, border: '1px solid', borderColor: 'error.dark', borderRadius: 1 }}>
        <Typography variant="subtitle2" color="error">
          Danger zone
        </Typography>
        <Button
          color="error"
          variant="outlined"
          size="small"
          sx={{ mt: 1 }}
          onClick={async () => {
            if (!confirm('Flush ALL virtual context across every session and project? This is irreversible.')) return
            try {
              await api.flushContextAll()
              showToast('Flushed all virtual context', 'success')
            } catch (e) {
              showToast(String(e), 'error')
            }
          }}
        >
          Flush all virtual context
        </Button>
      </Box>
    </DraftCard>
  )
}

/** Marks a field whose saved value takes effect only after ast-mcp restarts. */
const RestartChip = () => <Chip label="Needs restart" size="small" color="warning" variant="outlined" sx={{ mt: 0.75, flexShrink: 0 }} />

const DIMS_HELP = 'Sent with each request. Empty sends 768, the size the index stores; 0 leaves it to the model.'

/**
 * The connection fields of one backend, bound to an embedder card's draft. Only the given
 * backend's fields render; the other backends keep their saved values.
 */
const BackendFields = ({ draft, backend, data, saved, skip = [] }: { draft: SettingsDraft; backend: string; data: SettingsData; saved: Record<string, string>; skip?: string[] }) => {
  const keys = new Set((EMBED_BACKEND_KEYS[backend] ?? []).filter((k) => !skip.includes(k)))
  const envSet = new Set(data.EmbedEnvOverrides ?? [])
  const text = (k: string, label: string, helper: string, placeholder = '', type?: string) => {
    if (!keys.has(k)) return null
    const fromEnv = envSet.has(k) ? ` The ${k} environment variable is set and wins over this value.` : ''
    return (
      <Stack key={k} direction="row" spacing={1} sx={{ alignItems: 'flex-start' }}>
        <TextField label={label} size="small" fullWidth type={type} placeholder={placeholder} {...draftField(draft, k, helper + fromEnv)} />
        {EMBED_RESTART_KEYS.includes(k) && <RestartChip />}
      </Stack>
    )
  }
  return (
    <>
      {text('MODEL_DIR', 'Model directory', 'Folder holding the local model. Empty uses the model folder beside the ast-mcp binary.', '/path/to/model')}
      {text('EMBED_HTTP_URL', 'HTTP URL', 'The embedding endpoint. Empty uses http://127.0.0.1:8080/embed.', 'http://127.0.0.1:8080/embed')}
      {keys.has('EMBED_HTTP_BEARER') && <SecretField draft={draft} k="EMBED_HTTP_BEARER" label="HTTP bearer" saved={saved} />}
      {text('OLLAMA_HOST', 'Ollama host', 'Empty uses http://127.0.0.1:11434.', 'http://127.0.0.1:11434')}
      {text('OLLAMA_EMBED_MODEL', 'Ollama model', 'Empty uses nomic-embed-text.', 'nomic-embed-text')}
      {text('EMBED_OPENAI_BASE_URL', 'Base URL', 'An OpenAI-compatible API root including /v1 (OpenAI, LiteLLM…). Empty uses https://api.openai.com/v1.', 'https://api.openai.com/v1')}
      {keys.has('EMBED_OPENAI_API_KEY') && <SecretField draft={draft} k="EMBED_OPENAI_API_KEY" label="OpenAI API key" saved={saved} />}
      {text('EMBED_OPENAI_MODEL', 'Model', 'Required. Without it the server falls back to the local model.', 'text-embedding-3-small')}
      {text('EMBED_OPENAI_DIMENSIONS', 'Dimensions', DIMS_HELP, '768', 'number')}
      {text('EMBED_DOCKER_URL', 'Docker Model Runner URL', 'Empty uses http://127.0.0.1:12434.', 'http://127.0.0.1:12434')}
      {text('EMBED_DOCKER_MODEL', 'Model', 'Empty uses ai/qwen3-embedding.', 'ai/qwen3-embedding')}
      {text('EMBED_DOCKER_DIMENSIONS', 'Dimensions', DIMS_HELP, '768', 'number')}
    </>
  )
}

/** An embedder's worker pool: how many workers run now, and the cap the Overview +/− buttons stop at. */
const WorkerFields = ({ draft, countKey, maxKey, hardMax, min }: { draft: SettingsDraft; countKey: string; maxKey: string; hardMax: number; min: number }) => (
  <Stack direction="row" spacing={2} sx={{ flexWrap: 'wrap' }} useFlexGap>
    {draft.value(countKey) !== '' && (
      <TextField
        label="Workers"
        type="number"
        size="small"
        slotProps={{ htmlInput: { min, max: Number(draft.value(maxKey)) || hardMax } }}
        {...draftField(draft, countKey, 'Jobs this embedder runs at once. Also adjustable on Overview.')}
      />
    )}
    <TextField label="Max workers" type="number" size="small" slotProps={{ htmlInput: { min: 1, max: hardMax } }} {...draftField(draft, maxKey, `Upper limit for Workers, 1–${hardMax}.`)} />
  </Stack>
)

/**
 * Embedder 1, the primary: its backend, that backend's fields and its workers save together, so
 * the embedder reloads once with a complete configuration instead of after each field.
 */
export const EmbeddingSection = ({ data, onRefresh }: { data: SettingsData; onRefresh?: () => void }) => {
  const { showToast } = useToast()
  const saved = embeddingSaved(data)
  const draft = useSettingsDraft('embedding', 'Embedder 1', saved, { secrets: EMBED_SECRET_KEYS })
  const backend = draft.value('EMBED_BACKEND')
  const envSet = new Set(data.EmbedEnvOverrides ?? [])
  const providers = data.OnnxProviderOptions ?? []
  return (
    <DraftCard id="embedding" title="Embedder 1" draft={draft}>
      <Typography variant="body2" color="text.secondary" sx={{ mb: 1.5 }}>
        Every instance has this one. It embeds new and changed code and answers searches.
      </Typography>
      <Chip label={`Active: ${data.EmbedActiveBackend} / ${data.EmbedActiveModel}`} size="small" sx={{ mb: 2 }} />
      <OnnxRuntimeSection data={data} onRefresh={onRefresh ?? (() => {})} />
      <Stack spacing={2}>
        <DraftSelect draft={draft} k="EMBED_BACKEND" label="Backend" minWidth={240} options={EMBED_BACKEND_OPTIONS} />
        {envSet.has('EMBED_BACKEND') && (
          <Typography variant="caption" color="warning.main">
            The EMBED_BACKEND environment variable is set and wins over this value.
          </Typography>
        )}
        {backend === 'onnx' && providers.length > 0 && (
          <Box>
            <DraftSelect
              draft={draft}
              k="EMBED_ONNX_PROVIDER"
              label="Local device"
              minWidth={240}
              options={providers.map((o): [string, string] => [o.value, o.label])}
            />
            <Typography variant="caption" color="text.secondary" sx={{ display: 'block', mt: 0.5 }}>
              Where the local model runs. Applies on save: the model loads on that device at its next use. A second
              embedder set to "Same as embedder 1" follows after a restart.
              {envSet.has('EMBED_ONNX_PROVIDER') && ' The EMBED_ONNX_PROVIDER environment variable is set and wins over this value.'}
            </Typography>
          </Box>
        )}
        <BackendFields draft={draft} backend={backend} data={data} saved={saved} skip={['EMBED_ONNX_PROVIDER']} />
        {backend === 'onnx' && data.ONNXRuntime && (
          <Stack direction="row" spacing={1} sx={{ alignItems: 'flex-start' }}>
            <TextField
              label="ONNX Runtime library"
              size="small"
              fullWidth
              value={data.ONNXRuntime.path}
              slotProps={{ htmlInput: { readOnly: true } }}
              helperText="Read-only here. Set the ONNXRUNTIME_LIB environment variable, or use the managed install above."
            />
            <RestartChip />
          </Stack>
        )}
        <WorkerFields draft={draft} countKey="EMBED_WORKERS" maxKey="embed_worker_max" hardMax={64} min={0} />
        <Box>
          <Button
            variant="outlined"
            size="small"
            disabled={draft.dirty}
            onClick={async () => {
              try {
                await api.embedderTest()
                showToast('Embedder test OK', 'success')
              } catch (e) {
                showToast(String(e), 'error')
              }
            }}
          >
            Test embedder
          </Button>
          {draft.dirty && (
            <Typography variant="caption" color="text.secondary" sx={{ ml: 1 }}>
              Save first: the test uses the saved settings.
            </Typography>
          )}
        </Box>
      </Stack>
    </DraftCard>
  )
}

/**
 * Embedder 2, for a machine with room for more: a second backend with its own workers that
 * shares the queue with embedder 1 and keeps embedding when embedder 1 is unreachable. A small
 * host leaves it off and sees only the Add button. (The server calls this pool "aux".)
 */
export const SecondEmbedderSection = ({ data }: { data: SettingsData }) => {
  const saved = secondEmbedderSaved(data)
  const draft = useSettingsDraft(SECOND_EMBEDDER_SECTION_ID, 'Embedder 2', saved, { secrets: EMBED_SECRET_KEYS })
  const [adding, setAdding] = useState(false)
  const primary = data.EmbedBackend || 'onnx'
  const backend = draft.value('EMBED_AUX_BACKEND')
  const on = (data.EmbedAuxWorkers ?? 0) > 0
  const removing = on && draft.value('EMBED_AUX_WORKERS') === '0'
  const providers = data.OnnxProviderOptions ?? []
  const options = EMBED_BACKEND_OPTIONS.filter(([value]) => value !== primary || value === backend)
  if (!on && !adding) {
    return (
      <Card variant="outlined" id={`settings-${SECOND_EMBEDDER_SECTION_ID}`} sx={{ ...settingsCardSx(false), borderStyle: 'dashed' }}>
        <CardContent>
          <Typography variant="subtitle1" gutterBottom>
            One embedder
          </Typography>
          <Typography variant="body2" color="text.secondary" sx={{ mb: 1.5 }}>
            This instance embeds with embedder 1 only, which is all a small host needs. On a larger machine a second
            embedder with its own workers can share the queue, and keeps embedding when embedder 1 cannot be reached.
          </Typography>
          <Button
            variant="outlined"
            size="small"
            onClick={() => {
              setAdding(true)
              draft.set('EMBED_AUX_WORKERS', '1')
              if (backend === primary) draft.set('EMBED_AUX_BACKEND', options[0]?.[0] ?? backend)
            }}
          >
            Add an embedder
          </Button>
        </CardContent>
      </Card>
    )
  }
  const stop = () => {
    if (on) draft.set('EMBED_AUX_WORKERS', '0')
    else {
      draft.discard()
      setAdding(false)
    }
  }
  return (
    <DraftCard id={SECOND_EMBEDDER_SECTION_ID} title="Embedder 2" draft={draft}>
      <Typography variant="body2" color="text.secondary" sx={{ mb: 2 }}>
        Shares the embed queue with embedder 1. A local (onnx) model loads only when one of these workers picks up a job
        and unloads after the idle timeout.
      </Typography>
      <Stack spacing={2}>
        <DraftSelect draft={draft} k="EMBED_AUX_BACKEND" label="Backend" minWidth={240} options={options} />
        {backend === primary && (
          <Typography variant="caption" color="warning.main">
            This is embedder 1's backend, so embedder 2 has no pool of its own. Pick a different backend.
          </Typography>
        )}
        {backend === 'onnx' && providers.length > 0 && (
          <DraftSelect
            draft={draft}
            k="EMBED_AUX_ONNX_PROVIDER"
            label="Local device"
            minWidth={240}
            options={[[ONNX_PROVIDER_INHERIT, 'Same as embedder 1'], ...providers.map((o): [string, string] => [o.value, o.label])]}
          />
        )}
        {backend === 'onnx' && data.AuxAvailable === false && (
          <Typography variant="caption" color="warning.main">
            {data.AuxUnavailableReason || 'ONNX Runtime is not available'}: the local model cannot load until it is installed (see embedder 1).
          </Typography>
        )}
        {backend !== primary && <BackendFields draft={draft} backend={backend} data={data} saved={saved} skip={['EMBED_ONNX_PROVIDER', 'MODEL_DIR']} />}
        <WorkerFields draft={draft} countKey="EMBED_AUX_WORKERS" maxKey="embed_aux_worker_max" hardMax={32} min={0} />
        <Box>
          <Button size="small" color="warning" disabled={removing} onClick={stop}>
            Remove embedder 2
          </Button>
          <Typography variant="caption" color="text.secondary" sx={{ ml: 1 }}>
            {removing ? 'Its workers stop when you save. Its settings are kept.' : 'Stops its workers; its settings are kept.'}
          </Typography>
        </Box>
      </Stack>
    </DraftCard>
  )
}

export const WatcherSection = ({ data }: { data: SettingsData }) => {
  const draft = useSettingsDraft('watcher', 'File watcher & indexing', watcherSaved(data))
  return (
    <DraftCard id="watcher" title="File watcher & indexing" draft={draft}>
      <TextField label="Watcher ignore globs (JSON)" multiline minRows={2} fullWidth size="small" sx={{ mb: 1 }} {...draftField(draft, 'watcher_ignore_globs')} />
      <Typography variant="caption" color="text.secondary" component="p" sx={{ mb: 1 }}>
        Applies to every project. Each repo's .gitignore (nested), .stignore and .astignore are also honored, and
        per-project excludes live under Projects → Excludes. Excluded directories are pruned, not walked.
      </Typography>
      <DraftSwitch draft={draft} k="index_log_files" label="Index .log files" />
    </DraftCard>
  )
}

export const RetentionSection = ({ data }: { data: SettingsData }) => {
  const draft = useSettingsDraft('retention', 'Retention', retentionSaved(data))
  return (
    <DraftCard id="retention" title="Retention" draft={draft}>
      <TextField label="Query retention max age (days)" type="number" size="small" {...draftField(draft, 'query_retention_max_age_days')} />
    </DraftCard>
  )
}

/** A command to copy from the setup steps. */
const Cmd = ({ children }: { children: ReactNode }) => (
  <Box component="code" sx={{ display: 'block', my: 0.5, px: 1, py: 0.5, fontSize: 12, bgcolor: 'action.hover', borderRadius: 0.5, overflowWrap: 'anywhere' }}>
    {children}
  </Box>
)

/**
 * Host disks: the hypervisor host's smartctl_exporter URL, for instances in an LXC container or
 * VM that cannot read SMART themselves. The setup steps sit next to the field.
 */
/** One line under the URL field with the result of the last Test, plus a fix-it hint on failure. */
const HostDiskTestLine = ({ result }: { result: HostDiskTestResult }) => {
  if (result.ok) {
    const devices = result.devices ?? []
    const list = devices.slice(0, 6).join(', ') + (devices.length > 6 ? ', …' : '')
    return (
      <Typography variant="body2" color="success.main" sx={{ mt: 1 }}>
        Reached the exporter in {result.latency_ms} ms: {result.disks} {result.disks === 1 ? 'disk' : 'disks'}
        {list ? ` (${list})` : ''}.
      </Typography>
    )
  }
  return (
    <Box sx={{ mt: 1 }}>
      <Typography variant="body2" color="error">
        {result.error}
      </Typography>
      {result.hint && (
        <Typography variant="body2" color="text.secondary">
          {result.hint}
        </Typography>
      )}
    </Box>
  )
}

export const HostDiskSection = ({ data }: { data: SettingsData }) => {
  const [open, setOpen] = useState(false)
  const draft = useSettingsDraft('host-disks', 'Host disks', hostDiskSaved(data), {
    validate: (changes) => {
      const err = HOST_DISK_KEY in changes ? hostDiskURLError(changes[HOST_DISK_KEY]) : undefined
      return err ? { [HOST_DISK_KEY]: err } : {}
    },
  })
  const url = draft.value(HOST_DISK_KEY)
  const [test, setTest] = useState<HostDiskTestResult>()
  const [testing, setTesting] = useState(false)
  return (
    <DraftCard id="host-disks" title="Host disks" draft={draft}>
      <Typography variant="body2" color="text.secondary" sx={{ mb: 1.5 }}>
        In an LXC container or VM the disks belong to the host, so SMART health isn't visible from here. Point this at{' '}
        <Link href="https://github.com/prometheus-community/smartctl_exporter" target="_blank" rel="noreferrer">
          smartctl_exporter
        </Link>{' '}
        on the host and the disk card shows the host's disks.
      </Typography>
      <Stack direction="row" spacing={1} sx={{ alignItems: 'flex-start' }}>
        <TextField
          label="Host disk health URL"
          size="small"
          fullWidth
          placeholder="http://192.168.1.10:9633/metrics"
          {...draftField(draft, HOST_DISK_KEY, "The host's smartctl_exporter /metrics URL, polled every 60 s. Leave empty to turn off. No user:password.")}
        />
        <Button
          variant="outlined"
          size="small"
          sx={{ mt: 0.5, flexShrink: 0 }}
          disabled={!url.trim() || testing}
          onClick={async () => {
            setTesting(true)
            try {
              setTest(await api.hostDiskTest(url.trim()))
            } catch (e) {
              setTest({ ok: false, disks: 0, latency_ms: 0, error: String(e) })
            } finally {
              setTesting(false)
            }
          }}
        >
          {testing ? 'Testing…' : 'Test'}
        </Button>
      </Stack>
      {test && <HostDiskTestLine result={test} />}
      <Accordion
        disableGutters
        variant="outlined"
        expanded={open}
        onChange={(_e, v) => setOpen(v)}
        sx={{ mt: 1.5, '&::before': { display: 'none' } }}
      >
        <AccordionSummary expandIcon={<ExpandMoreIcon />}>
          <Typography variant="body2" sx={{ fontWeight: 500 }}>
            How to set this up
          </Typography>
        </AccordionSummary>
        <AccordionDetails>
          <Box component="ol" sx={{ m: 0, pl: 2.5, '& li': { mb: 1 } }}>
            <Typography component="li" variant="body2">
              On the host (Proxmox, KVM, Unraid, TrueNAS…), install smartmontools 7.0 or newer and smartctl_exporter, an
              existing prometheus-community project: the release binary with a systemd unit, the Docker image (privileged), or
              Debian's prometheus-smartctl-exporter package.
            </Typography>
            <Typography component="li" variant="body2">
              Run it as root, which SMART reads need, listening on an address this instance can reach:
              <Cmd>smartctl_exporter --web.listen-address=192.168.1.10:9633</Cmd>
            </Typography>
            <Typography component="li" variant="body2">
              It has no login by default: bind it to the LAN, bridge or tailnet address and keep port 9633 closed to the internet.
            </Typography>
            <Typography component="li" variant="body2">
              Check from this machine, then paste the URL above and Save:
              <Cmd>curl http://192.168.1.10:9633/metrics | grep smartctl_device</Cmd>
            </Typography>
          </Box>
          <Link href={HOST_DISK_DOC_URL} target="_blank" rel="noreferrer" variant="body2">
            Full guide: install options, permissions and network exposure
          </Link>
        </AccordionDetails>
      </Accordion>
    </DraftCard>
  )
}

export { DraftSwitch }

