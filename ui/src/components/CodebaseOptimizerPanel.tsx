import { useCallback, useEffect, useMemo, useState } from 'react'
import {
  Alert,
  Box,
  Button,
  Card,
  CardContent,
  Checkbox,
  Chip,
  Dialog,
  DialogActions,
  DialogContent,
  DialogTitle,
  FormControlLabel,
  Stack,
  Switch,
  Tab,
  Table,
  TableBody,
  TableCell,
  TableHead,
  TableRow,
  Tabs,
  TextField,
  Typography,
} from '@mui/material'
import { api } from '../api/client'
import type {
  OptAnalyzeResponse,
  OptCandidateCluster,
  OptClusterKind,
  OptConvertResponse,
  OptStatusResponse,
} from '../api/types'

function kindChip(kind: OptClusterKind): { label: string; color: 'primary' | 'secondary' | 'info' | 'default' } {
  switch (kind) {
    case 'synonym_local':
      return { label: 'Synonym Local', color: 'primary' }
    case 'naming_drift':
      return { label: 'Naming Drift', color: 'info' }
    case 'signature_drift':
      return { label: 'Signature Verb', color: 'secondary' }
    case 'boilerplate_idiom':
      return { label: 'Boilerplate', color: 'default' }
  }
}

export function CodebaseOptimizerPanel({ projectPath }: { projectPath?: string }) {
  const [scope, setScope] = useState('')
  const [testCmd, setTestCmd] = useState('')
  const [includeExported, setIncludeExported] = useState(false)
  const [writeConventions, setWriteConventions] = useState(true)
  const [writeAgents, setWriteAgents] = useState(false)
  const [prewarmAfter, setPrewarmAfter] = useState(false)
  const [allowDirty, setAllowDirty] = useState(false)

  const [busy, setBusy] = useState<'analyze' | 'conventions' | 'preview' | 'convert' | 'enable' | null>(null)
  const [optStatus, setOptStatus] = useState<OptStatusResponse | null>(null)
  const [analysis, setAnalysis] = useState<OptAnalyzeResponse | null>(null)

  const refreshStatus = useCallback(async () => {
    try {
      const st = await api.optimizeStatus()
      setOptStatus(st)
    } catch {
      // Leave status null so tests/offline UI still operate cleanly.
    }
  }, [])

  useEffect(() => {
    void refreshStatus()
  }, [refreshStatus])

  const handleEnableOptimizer = useCallback(async () => {
    setBusy('enable')
    setStatusMsg(null)
    try {
      await api.setFlag('feature_ngram_optimizer', true)
      await refreshStatus()
    } catch (e) {
      setStatusMsg({
        severity: 'error',
        text: e instanceof Error ? e.message : 'Failed to enable N-gram optimizer',
      })
    } finally {
      setBusy(null)
    }
  }, [refreshStatus])
  const [convertResult, setConvertResult] = useState<OptConvertResponse | null>(null)
  const [selectedIDs, setSelectedIDs] = useState<Record<string, boolean>>({})
  const [confirmOpen, setConfirmOpen] = useState(false)
  const [previewTab, setPreviewTab] = useState<'diff' | 'conventions' | 'results'>('diff')
  const [statusMsg, setStatusMsg] = useState<{ severity: 'success' | 'error' | 'info' | 'warning'; text: string } | null>(null)

  const clusters: OptCandidateCluster[] = useMemo(() => {
    return analysis?.opt_report?.clusters ?? []
  }, [analysis])

  const selectedList = useMemo(() => {
    return clusters.filter((c) => selectedIDs[c.id] !== false)
  }, [clusters, selectedIDs])

  const selectedClusterIDs = useMemo(() => selectedList.map((c) => c.id), [selectedList])
  const selectedEditCount = useMemo(
    () => selectedList.reduce((acc, c) => acc + (c.edits?.length ?? 0), 0),
    [selectedList],
  )
  const selectedSavedSteps = useMemo(
    () => selectedList.reduce((acc, c) => acc + (c.sim_delta?.saved_decode_steps ?? 0), 0),
    [selectedList],
  )

  const handleAnalyze = useCallback(async () => {
    if (!projectPath) return
    setBusy('analyze')
    setStatusMsg(null)
    setConvertResult(null)
    try {
      const resp = await api.optimizeAnalyze(projectPath, { scope, includeExported })
      setAnalysis(resp)
      const nextSel: Record<string, boolean> = {}
      for (const c of resp.opt_report?.clusters ?? []) {
        nextSel[c.id] = true
      }
      setSelectedIDs(nextSel)
      setPreviewTab('diff')
      setStatusMsg({
        severity: 'info',
        text: `Analyzed ${resp.opt_report.clusters?.length ?? 0} positive-gain clusters (+${resp.opt_report.total_saved_steps} simulated decode steps, tokenizer=${resp.opt_report.tokenizer_mode}).`,
      })
    } catch (e) {
      setStatusMsg({
        severity: 'error',
        text: e instanceof Error ? e.message : 'Analysis failed',
      })
    } finally {
      setBusy(null)
    }
  }, [projectPath, scope, includeExported])

  const handleSaveConventions = useCallback(async () => {
    if (!projectPath) return
    setBusy('conventions')
    setStatusMsg(null)
    try {
      const resp = await api.optimizeConventions({
        project_path: projectPath,
        scope,
        include_exported: includeExported,
        write_toml: writeConventions,
        write_agents: writeAgents,
        store_memory: true,
      })
      setPreviewTab('conventions')
      setAnalysis((prev) =>
        prev
          ? { ...prev, conventions: resp.conventions }
          : null,
      )
      setStatusMsg({
        severity: 'success',
        text: `Saved N-gram coding conventions (${resp.cluster_count} clusters)${resp.memory_ref ? ` to memory ${resp.memory_ref}` : ''}${resp.conventions.wrote_conventions ? ' + .ngram-opt.toml' : ''}${resp.conventions.wrote_agents ? ' + AGENTS.md' : ''}.`,
      })
    } catch (e) {
      setStatusMsg({
        severity: 'error',
        text: e instanceof Error ? e.message : 'Failed to save conventions',
      })
    } finally {
      setBusy(null)
    }
  }, [projectPath, scope, includeExported, writeConventions, writeAgents])

  const runConvert = useCallback(
    async (writeMode: boolean) => {
      if (!projectPath) return
      setBusy(writeMode ? 'convert' : 'preview')
      setStatusMsg(null)
      try {
        const resp = await api.optimizeConvert({
          project_path: projectPath,
          scope,
          cluster_ids: selectedClusterIDs,
          test_cmd: testCmd,
          allow_dirty: allowDirty,
          write: writeMode,
          include_exported: includeExported,
          write_conventions: writeMode && writeConventions,
          write_agents: writeMode && writeAgents,
          prewarm: writeMode && prewarmAfter,
        })
        setConvertResult(resp)
        setAnalysis((prev) =>
          prev
            ? {
                ...prev,
                opt_report: resp.opt_report,
                diff: resp.diff,
                conventions: resp.conventions,
              }
            : {
                opt_report: resp.opt_report,
                diff: resp.diff,
                conventions: resp.conventions,
                auto_conventions_enabled: true,
              },
        )
        if (writeMode) {
          setPreviewTab('results')
          const kept = resp.apply_report?.results?.filter((r) => r.status === 'kept').length ?? 0
          const reverted = resp.apply_report?.results?.filter((r) => r.status === 'reverted').length ?? 0
          setStatusMsg({
            severity: reverted > 0 && kept === 0 ? 'warning' : 'success',
            text: `Converted codebase: ${kept} clusters kept, ${reverted} reverted, net +${resp.apply_report?.net_saved_steps ?? 0} simulated decode steps.${resp.memory_ref ? ` Conventions stored (${resp.memory_ref}).` : ''}`,
          })
        } else {
          setPreviewTab('diff')
          setStatusMsg({
            severity: 'info',
            text: `Preview ready: ${resp.diff.edit_count} edits across ${resp.diff.files?.length ?? 0} files (+${resp.diff.added}/-${resp.diff.removed} lines).`,
          })
        }
      } catch (e) {
        setStatusMsg({
          severity: 'error',
          text: e instanceof Error ? e.message : 'Conversion failed',
        })
      } finally {
        setBusy(null)
        setConfirmOpen(false)
      }
    },
    [
      projectPath,
      scope,
      selectedClusterIDs,
      testCmd,
      allowDirty,
      includeExported,
      writeConventions,
      writeAgents,
      prewarmAfter,
    ],
  )

  const toggleAll = (checked: boolean) => {
    const next: Record<string, boolean> = {}
    for (const c of clusters) {
      next[c.id] = checked
    }
    setSelectedIDs(next)
  }

  return (
    <Box sx={{ mb: 3 }}>
      <Typography variant="overline" color="text.secondary">
        N-Gram Codebase Optimizer & Converter
      </Typography>
      <Card variant="outlined" sx={{ mt: 1 }}>
        <CardContent>
          <Stack
            direction={{ xs: 'column', sm: 'row' }}
            spacing={1}
            sx={{ justifyContent: 'space-between', alignItems: { xs: 'flex-start', sm: 'center' }, mb: 2 }}
          >
            <Box>
              <Typography variant="subtitle1" sx={{ fontWeight: 600 }}>
                Context-Aware N-Gram Vocabulary & Code Conversion
              </Typography>
              <Typography variant="body2" color="text.secondary">
                Indexing learns read-only coding conventions automatically into Dragonfly memory. Use Convert below to explicitly standardize an existing codebase with test-gated rollback.
              </Typography>
            </Box>
            <Stack direction="row" spacing={1} sx={{ alignItems: 'center', flexWrap: 'wrap' }}>
              {optStatus && !optStatus.engine_enabled && (
                <Chip size="small" color="info" label="Standalone (offline tokenizer)" />
              )}
              {(analysis || optStatus) && (
                <Chip
                  size="small"
                  color={(analysis?.auto_conventions_enabled ?? optStatus?.auto_conventions_enabled) ? 'success' : 'default'}
                  label={(analysis?.auto_conventions_enabled ?? optStatus?.auto_conventions_enabled) ? 'Auto Conventions: On' : 'Auto Conventions: Off'}
                />
              )}
            </Stack>
          </Stack>

          {optStatus && !optStatus.enabled ? (
            <Alert
              severity="info"
              action={
                <Button
                  size="small"
                  variant="outlined"
                  onClick={() => void handleEnableOptimizer()}
                  disabled={busy !== null}
                >
                  Enable N-Gram Optimizer
                </Button>
              }
            >
              The N-gram codebase optimizer is turned off by <code>feature_ngram_optimizer</code>. Works standalone without Dragonfly Engine once enabled.
            </Alert>
          ) : !projectPath ? (
            <Alert severity="info">
              Select a specific project in the header filter to analyze, generate conventions, or convert a codebase.
            </Alert>
          ) : (
            <Stack spacing={2}>
              <Stack direction={{ xs: 'column', md: 'row' }} spacing={1.5}>
                <TextField
                  size="small"
                  label="Scope prefix (optional)"
                  placeholder="internal/service"
                  value={scope}
                  onChange={(e) => setScope(e.target.value)}
                  sx={{ minWidth: 200 }}
                />
                <TextField
                  size="small"
                  label="Test gate command (optional, overrides .ngram-opt.toml)"
                  placeholder="go test ./..."
                  value={testCmd}
                  onChange={(e) => setTestCmd(e.target.value)}
                  sx={{ flexGrow: 1 }}
                />
              </Stack>

              <Stack direction="row" spacing={2} sx={{ flexWrap: 'wrap', alignItems: 'center' }}>
                <FormControlLabel
                  control={
                    <Switch
                      size="small"
                      checked={includeExported}
                      onChange={(_, v) => setIncludeExported(v)}
                    />
                  }
                  label="Include exported/public signatures"
                />
                <FormControlLabel
                  control={
                    <Switch
                      size="small"
                      checked={writeConventions}
                      onChange={(_, v) => setWriteConventions(v)}
                    />
                  }
                  label="Write .ngram-opt.toml"
                />
                <FormControlLabel
                  control={
                    <Switch
                      size="small"
                      checked={writeAgents}
                      onChange={(_, v) => setWriteAgents(v)}
                    />
                  }
                  label="Update AGENTS.md"
                />
                <FormControlLabel
                  control={
                    <Switch
                      size="small"
                      checked={prewarmAfter}
                      onChange={(_, v) => setPrewarmAfter(v)}
                    />
                  }
                  label="Prewarm Engine"
                />
                <FormControlLabel
                  control={
                    <Switch
                      size="small"
                      checked={allowDirty}
                      onChange={(_, v) => setAllowDirty(v)}
                    />
                  }
                  label="Allow dirty git tree"
                />
              </Stack>

              {includeExported && (
                <Alert severity="warning">
                  Exported/public symbol unification may rename public functions and callers. Always keep a test gate command configured before converting.
                </Alert>
              )}

              <Stack direction="row" spacing={1} sx={{ flexWrap: 'wrap', alignItems: 'center' }}>
                <Button
                  variant="outlined"
                  onClick={() => void handleAnalyze()}
                  disabled={busy !== null}
                >
                  {busy === 'analyze' ? 'Analyzing…' : 'Analyze Codebase'}
                </Button>
                <Button
                  variant="outlined"
                  onClick={() => void handleSaveConventions()}
                  disabled={busy !== null}
                >
                  {busy === 'conventions' ? 'Saving…' : 'Save Conventions'}
                </Button>
                {clusters.length > 0 && (
                  <>
                    <Button
                      variant="outlined"
                      onClick={() => void runConvert(false)}
                      disabled={busy !== null || selectedClusterIDs.length === 0}
                    >
                      {busy === 'preview' ? 'Previewing…' : 'Preview Selected Diff'}
                    </Button>
                    <Button
                      variant="contained"
                      color="primary"
                      onClick={() => setConfirmOpen(true)}
                      disabled={busy !== null || selectedClusterIDs.length === 0}
                    >
                      {busy === 'convert' ? 'Converting…' : `Convert Codebase (${selectedEditCount} edits)`}
                    </Button>
                  </>
                )}
              </Stack>

              {statusMsg && <Alert severity={statusMsg.severity}>{statusMsg.text}</Alert>}

              {clusters.length > 0 && (
                <Box>
                  <Stack
                    direction="row"
                    spacing={1}
                    sx={{ justifyContent: 'space-between', alignItems: 'center', mb: 1 }}
                  >
                    <Typography variant="subtitle2">
                      Ranked Candidates ({selectedList.length}/{clusters.length} selected · +{selectedSavedSteps} simulated steps)
                    </Typography>
                    <Stack direction="row" spacing={1}>
                      <Button size="small" onClick={() => toggleAll(true)}>
                        Select All
                      </Button>
                      <Button size="small" onClick={() => toggleAll(false)}>
                        Select None
                      </Button>
                    </Stack>
                  </Stack>

                  <Box sx={{ overflowX: 'auto', maxHeight: 280 }}>
                    <Table size="small" stickyHeader>
                      <TableHead>
                        <TableRow>
                          <TableCell padding="checkbox" />
                          <TableCell>Cluster</TableCell>
                          <TableCell>Kind</TableCell>
                          <TableCell>Canonical</TableCell>
                          <TableCell align="right">Edits</TableCell>
                          <TableCell align="right">Saved Steps</TableCell>
                        </TableRow>
                      </TableHead>
                      <TableBody>
                        {clusters.map((c) => {
                          const chip = kindChip(c.kind)
                          const checked = selectedIDs[c.id] !== false
                          return (
                            <TableRow key={c.id} hover>
                              <TableCell padding="checkbox">
                                <Checkbox
                                  size="small"
                                  checked={checked}
                                  onChange={(_, val) =>
                                    setSelectedIDs((prev) => ({ ...prev, [c.id]: val }))
                                  }
                                />
                              </TableCell>
                              <TableCell>
                                <Typography variant="body2" sx={{ fontFamily: 'monospace' }}>
                                  {c.id}
                                </Typography>
                              </TableCell>
                              <TableCell>
                                <Stack direction="row" spacing={0.5} sx={{ alignItems: 'center' }}>
                                  <Chip size="small" label={chip.label} color={chip.color} />
                                  {c.includes_exported && (
                                    <Chip size="small" color="warning" label="Public" />
                                  )}
                                </Stack>
                              </TableCell>
                              <TableCell>
                                <Typography variant="body2" sx={{ fontFamily: 'monospace' }}>
                                  {c.canonical_name}
                                </Typography>
                              </TableCell>
                              <TableCell align="right">{c.edits?.length ?? 0}</TableCell>
                              <TableCell align="right">+{c.sim_delta?.saved_decode_steps ?? 0}</TableCell>
                            </TableRow>
                          )
                        })}
                      </TableBody>
                    </Table>
                  </Box>
                </Box>
              )}

              {(analysis?.diff?.unified_diff || analysis?.conventions?.toml_snippet || convertResult?.apply_report) && (
                <Box>
                  <Tabs
                    value={previewTab}
                    onChange={(_, v: 'diff' | 'conventions' | 'results') => setPreviewTab(v)}
                    sx={{ borderBottom: 1, borderColor: 'divider', mb: 1.5 }}
                  >
                    <Tab value="diff" label={`Unified Diff (+${analysis?.diff?.added ?? 0}/-${analysis?.diff?.removed ?? 0})`} />
                    <Tab value="conventions" label="Generated Conventions" />
                    {convertResult?.apply_report && (
                      <Tab value="results" label="Conversion Results" />
                    )}
                  </Tabs>

                  {previewTab === 'diff' && (
                    <Box
                      component="pre"
                      sx={{
                        p: 1.5,
                        borderRadius: 1,
                        bgcolor: 'action.hover',
                        overflow: 'auto',
                        maxHeight: 280,
                        fontSize: 12,
                        fontFamily: 'monospace',
                        m: 0,
                      }}
                    >
                      {analysis?.diff?.unified_diff || 'No file edits in current selection.'}
                    </Box>
                  )}

                  {previewTab === 'conventions' && (
                    <Stack spacing={1.5}>
                      <Box
                        component="pre"
                        sx={{
                          p: 1.5,
                          borderRadius: 1,
                          bgcolor: 'action.hover',
                          overflow: 'auto',
                          maxHeight: 200,
                          fontSize: 12,
                          fontFamily: 'monospace',
                          m: 0,
                        }}
                      >
                        {analysis?.conventions?.toml_snippet || ''}
                      </Box>
                      <Box
                        component="pre"
                        sx={{
                          p: 1.5,
                          borderRadius: 1,
                          bgcolor: 'action.hover',
                          overflow: 'auto',
                          maxHeight: 200,
                          fontSize: 12,
                          fontFamily: 'monospace',
                          m: 0,
                        }}
                      >
                        {analysis?.conventions?.agents_snippet || ''}
                      </Box>
                    </Stack>
                  )}

                  {previewTab === 'results' && convertResult?.apply_report && (
                    <Table size="small">
                      <TableHead>
                        <TableRow>
                          <TableCell>Cluster</TableCell>
                          <TableCell>Canonical</TableCell>
                          <TableCell>Status</TableCell>
                          <TableCell align="right">Saved Steps</TableCell>
                          <TableCell>Details</TableCell>
                        </TableRow>
                      </TableHead>
                      <TableBody>
                        {(convertResult.apply_report.results ?? []).map((r) => (
                          <TableRow key={r.cluster_id}>
                            <TableCell sx={{ fontFamily: 'monospace' }}>{r.cluster_id}</TableCell>
                            <TableCell sx={{ fontFamily: 'monospace' }}>{r.canonical_name}</TableCell>
                            <TableCell>
                              <Chip
                                size="small"
                                label={r.status}
                                color={r.status === 'kept' ? 'success' : r.status === 'reverted' ? 'error' : 'default'}
                              />
                            </TableCell>
                            <TableCell align="right">{r.saved_decode_steps}</TableCell>
                            <TableCell>{r.error || '—'}</TableCell>
                          </TableRow>
                        ))}
                      </TableBody>
                    </Table>
                  )}
                </Box>
              )}
            </Stack>
          )}
        </CardContent>
      </Card>

      <Dialog open={confirmOpen} onClose={() => setConfirmOpen(false)} maxWidth="sm" fullWidth>
        <DialogTitle>Confirm Test-Gated Codebase Conversion</DialogTitle>
        <DialogContent>
          <Stack spacing={1} sx={{ mt: 0.5 }}>
            <Typography variant="body2">
              Apply {selectedEditCount} AST-verified edits across {selectedClusterIDs.length} clusters in{' '}
              <code>{projectPath}</code>?
            </Typography>
            <Typography variant="body2" color="text.secondary">
              Test gate: <code>{testCmd.trim() || '(from .ngram-opt.toml or none)'}</code>. Each cluster is verified independently and reverted atomically if tests fail.
            </Typography>
            {includeExported && (
              <Alert severity="warning">
                Public/exported symbol renames are enabled for this run.
              </Alert>
            )}
          </Stack>
        </DialogContent>
        <DialogActions>
          <Button onClick={() => setConfirmOpen(false)} disabled={busy !== null}>
            Cancel
          </Button>
          <Button
            variant="contained"
            color="primary"
            onClick={() => void runConvert(true)}
            disabled={busy !== null}
          >
            Run Conversion
          </Button>
        </DialogActions>
      </Dialog>
    </Box>
  )
}
