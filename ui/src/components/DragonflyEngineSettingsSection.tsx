import { useCallback, useContext, useEffect, useRef, useState } from 'react'
import {
  Alert,
  Box,
  Button,
  Card,
  CardContent,
  Chip,
  FormControlLabel,
  Stack,
  Switch,
  TextField,
  Tooltip,
  Typography,
} from '@mui/material'

import { api } from '../api/client'
import type { EngineStatsResponse, FlagState, SettingsData } from '../api/types'
import { useToast } from '../context/ToastContext'
import { SettingsSaveContext, useSettingsDraft } from '../hooks/useSettingsDraft'
import {
  DRAGONFLY_ENGINE_API_KEY,
  DRAGONFLY_ENGINE_SECRET_KEYS,
  DRAGONFLY_ENGINE_URL_KEY,
  dragonflyEngineSaved,
  dragonflyEngineURLError,
  draftField,
  settingsCardSx,
} from '../lib/settingsSections'
import { SecretField } from './SettingsFormSections'
import { SettingsSaveBar } from './SettingsSaveBar'

const ENGINE_FLAG_KEY = 'feature_dragonfly_engine'

function statusChipProps(stats: EngineStatsResponse | null): {
  label: string
  color: 'success' | 'warning' | 'default'
} {
  if (!stats) return { label: 'Checking…', color: 'default' }
  if (stats.connected) return { label: `Connected · ${stats.mode ?? 'dynamic'}`, color: 'success' }
  if (stats.enabled) return { label: 'Disconnected', color: 'warning' }
  return { label: 'Standalone', color: 'default' }
}

function autofillTargetLabel(filledUrl: boolean, filledApiKey: boolean): string {
  if (filledUrl && filledApiKey) return 'URL & API key'
  if (filledUrl) return 'URL'
  if (filledApiKey) return 'API key'
  return ''
}

/**
 * Dragonfly Engine settings card (General tab): feature flag toggle, engine URL,
 * optional admin API key, and live connection status check.
 */
export function DragonflyEngineSettingsSection({ data }: { data: SettingsData }) {
  const { showToast } = useToast()
  const saveCtx = useContext(SettingsSaveContext)
  const saved = dragonflyEngineSaved(data)
  const draft = useSettingsDraft('engine', 'Dragonfly Engine', saved, {
    secrets: DRAGONFLY_ENGINE_SECRET_KEYS,
    validate: (changes) => {
      const err =
        DRAGONFLY_ENGINE_URL_KEY in changes
          ? dragonflyEngineURLError(changes[DRAGONFLY_ENGINE_URL_KEY])
          : undefined
      return err ? { [DRAGONFLY_ENGINE_URL_KEY]: err } : {}
    },
  })

  const [flags, setFlags] = useState<FlagState[] | null>(null)
  const [flagsError, setFlagsError] = useState('')
  const [flagPending, setFlagPending] = useState(false)
  const flagPendingRef = useRef(false)

  const [stats, setStats] = useState<EngineStatsResponse | null>(null)
  const [statsError, setStatsError] = useState('')
  const [testing, setTesting] = useState(false)
  const [autofilling, setAutofilling] = useState(false)
  const statsReqRef = useRef(0)

  const loadFlags = useCallback(async () => {
    try {
      const res = await api.flags()
      if (flagPendingRef.current) return
      setFlags(res.flags ?? [])
      setFlagsError('')
    } catch (e) {
      if (!flagPendingRef.current) {
        setFlagsError(e instanceof Error ? e.message : String(e))
      }
    }
  }, [])

  const refreshStats = useCallback(async (userTriggered = false) => {
    const reqId = ++statsReqRef.current
    if (userTriggered) setTesting(true)
    try {
      const next = await api.engineStats()
      if (statsReqRef.current !== reqId) return
      setStats(next)
      setStatsError('')
    } catch (e) {
      if (statsReqRef.current !== reqId) return
      setStatsError(e instanceof Error ? e.message : String(e))
    } finally {
      if (userTriggered && statsReqRef.current === reqId) setTesting(false)
    }
  }, [])

  useEffect(() => {
    void loadFlags()
    void refreshStats()
  }, [loadFlags, refreshStats, data])

  const engineFlag = flags?.find((f) => f.key === ENGINE_FLAG_KEY)
  const envLocked = !!engineFlag && (engineFlag.locked || engineFlag.source === 'env')
  const envLockReason = envLocked
    ? `Set by ${engineFlag.env || 'DRAGONFLY_FEATURE_ENGINE'} in the environment`
    : ''
  const enabled = engineFlag ? engineFlag.enabled : (stats?.enabled ?? false)

  const handleToggle = async (nextEnabled: boolean) => {
    if (!flags || flagPending || envLocked) return
    const previous = flags
    flagPendingRef.current = true
    setFlagPending(true)
    setFlags(
      previous.map((f) =>
        f.key === ENGINE_FLAG_KEY ? { ...f, enabled: nextEnabled, source: 'setting' } : f,
      ),
    )
    try {
      const res = await api.setFlag(ENGINE_FLAG_KEY, nextEnabled)
      setFlags(res.flags ?? previous)
      let filledLabel = ''
      if (nextEnabled && (!saved[DRAGONFLY_ENGINE_URL_KEY] || !saved[DRAGONFLY_ENGINE_API_KEY])) {
        try {
          const af = await api.engineAutofill({ force: false })
          if (af.filled_url || af.filled_api_key) {
            await saveCtx.refresh()
            filledLabel = autofillTargetLabel(af.filled_url, af.filled_api_key)
          }
        } catch {
          // Non-fatal: enabling the flag still succeeds if local detection fails.
        }
      }
      showToast(
        nextEnabled
          ? filledLabel
            ? `Dragonfly Engine enabled — auto-filled local ${filledLabel}`
            : 'Dragonfly Engine enabled'
          : 'Dragonfly Engine disabled',
        'success',
      )
      await refreshStats()
    } catch (e) {
      setFlags(previous)
      showToast(e instanceof Error ? e.message : String(e), 'error')
    } finally {
      flagPendingRef.current = false
      setFlagPending(false)
    }
  }

  const handleAutofill = async () => {
    if (autofilling) return
    setAutofilling(true)
    try {
      const res = await api.engineAutofill({ force: true })
      await saveCtx.refresh()
      await refreshStats()
      const filledLabel = autofillTargetLabel(res.filled_url, res.filled_api_key)
      if (filledLabel) {
        showToast(`Auto-filled local ${filledLabel}`, 'success')
      } else if (res.running) {
        showToast('Local Dragonfly Engine detected; settings already set', 'info')
      } else {
        showToast(res.error || 'Local Dragonfly Engine is not running', 'info')
      }
    } catch (e) {
      showToast(e instanceof Error ? e.message : String(e), 'error')
    } finally {
      setAutofilling(false)
    }
  }

  const chip = statusChipProps(stats)
  const unreachableError =
    statsError ||
    (stats?.enabled && !stats.connected
      ? stats.error || 'Dragonfly Engine is enabled but not currently reachable.'
      : '')

  return (
    <Card variant="outlined" id="settings-engine" sx={settingsCardSx(draft.dirty)}>
      <CardContent>
        <Stack
          direction="row"
          spacing={1}
          useFlexGap
          sx={{ alignItems: 'center', justifyContent: 'space-between', flexWrap: 'wrap', mb: 1 }}
        >
          <Stack direction="row" spacing={1} sx={{ alignItems: 'center' }}>
            <Typography variant="subtitle1">Dragonfly Engine</Typography>
            <Chip size="small" color={chip.color} variant={stats ? 'filled' : 'outlined'} label={chip.label} />
            {engineFlag && envLocked && (
              <Chip size="small" color="warning" variant="outlined" label="env" />
            )}
          </Stack>
          <Stack direction="row" spacing={1}>
            <Button
              size="small"
              variant="outlined"
              disabled={testing || autofilling || flagPending}
              onClick={() => void handleAutofill()}
            >
              {autofilling ? 'Auto-filling…' : 'Auto-fill local'}
            </Button>
            <Button
              size="small"
              variant="outlined"
              disabled={testing || autofilling || flagPending}
              onClick={() => void refreshStats(true)}
            >
              {testing ? 'Testing…' : 'Test connection'}
            </Button>
          </Stack>
        </Stack>

        <Typography variant="body2" color="text.secondary" sx={{ mb: 1.5 }}>
          Connect a patched oMLX instance for speculative code N-gram decoding and live analytics. Leave disabled for standalone AST &amp; memory mode.
        </Typography>

        <Box sx={{ mb: 1.5 }}>
          <Tooltip title={envLockReason} disableHoverListener={!envLocked} disableFocusListener={!envLocked}>
            <span>
              <FormControlLabel
                control={
                  <Switch
                    size="small"
                    checked={enabled}
                    disabled={!engineFlag || envLocked || flagPending}
                    onChange={(_e, checked) => void handleToggle(checked)}
                    slotProps={{ input: { 'aria-label': 'Enable Dragonfly Engine' } }}
                  />
                }
                label="Enable Dragonfly Engine"
              />
            </span>
          </Tooltip>
          {envLocked && (
            <Typography variant="caption" color="text.secondary" sx={{ display: 'block' }}>
              {envLockReason}; read-only here.
            </Typography>
          )}
          {flagsError && (
            <Typography variant="caption" color="error" sx={{ display: 'block' }}>
              Feature flag unavailable: {flagsError}
            </Typography>
          )}
        </Box>

        {unreachableError && (
          <Alert severity="error" sx={{ mb: 1.5 }}>
            {unreachableError}
          </Alert>
        )}

        <Stack spacing={1.5}>
          <TextField
            label="Engine URL"
            size="small"
            fullWidth
            placeholder="http://127.0.0.1:8000"
            {...draftField(
              draft,
              DRAGONFLY_ENGINE_URL_KEY,
              'Base URL of your oMLX server (http:// or https://). Leave empty to use DRAGONFLY_ENGINE_URL or default.',
            )}
          />
          <SecretField
            draft={draft}
            k={DRAGONFLY_ENGINE_API_KEY}
            label="Admin API key (optional)"
            saved={saved}
          />
        </Stack>

        <SettingsSaveBar draft={draft} label="Dragonfly Engine" />
      </CardContent>
    </Card>
  )
}
