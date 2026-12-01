import {
  Box,
  Card,
  CardContent,
  Chip,
  LinearProgress,
  Stack,
  Table,
  TableBody,
  TableCell,
  TableHead,
  TableRow,
  Typography,
} from '@mui/material'

import type { Removal } from '../api/types'

import { useActiveRemoval, useRemovals } from '../hooks/useRemovals'
import {
  batchLabel,
  bytes,
  bytesFreedLabel,
  compactionLabel,
  formatDuration,
  reasonLabel,
  removalPercent,
  removalProgressText,
  scopeNote,
} from '../lib/removals'
import { settingsCardSx } from '../lib/settingsSections'

/** Section id: the nav chip links to #settings-removals. */
export const REMOVALS_SECTION_ID = 'removals'

/** Recent went-dormant results shown inside the Dormant projects card. */
const MAX_DORMANT_RECENT = 5

const pathSx = { fontFamily: 'monospace', fontSize: 12, wordBreak: 'break-all' } as const

const formatDateTime = (iso?: string) => (iso ? new Date(iso).toLocaleString() : '—')

/**
 * Where one queued or running removal is: the phase, rows removed of the total and the time
 * so far. The bar is drawn only while rows are being removed, when it is a true share.
 */
export const RemovalProgress = ({ removal }: { removal: Removal }) => {
  const percent = removalPercent(removal)
  return (
    <Box>
      <Typography variant="body2" color="text.secondary">
        {removalProgressText(removal)}
      </Typography>
      {percent != null && (
        <LinearProgress
          variant="determinate"
          value={percent}
          aria-label={`Rows removed for ${removal.project_path}`}
          sx={{ mt: 0.5, height: 6, borderRadius: 3 }}
        />
      )}
    </Box>
  )
}

/**
 * Shown beside a project's Reset and Delete actions while its index is being removed, so the
 * action that was just started visibly continues. Renders nothing otherwise.
 */
export const ProjectRemovalStatus = ({ path, compact }: { path: string; compact?: boolean }) => {
  const removal = useActiveRemoval(path)
  if (!removal) return null
  const verb = removal.scope === 'everything' ? 'Deleting' : 'Dropping index'
  if (compact) {
    return (
      <Typography variant="caption" color="warning.main" sx={{ flexShrink: 0, whiteSpace: 'nowrap' }}>
        {verb}: {removalProgressText(removal)}
      </Typography>
    )
  }
  return (
    <Box sx={{ mt: 1 }} role="status">
      <Typography variant="caption" color="warning.main">
        {verb} ({reasonLabel(removal.reason)})
      </Typography>
      <RemovalProgress removal={removal} />
    </Box>
  )
}

const finishedLine = (r: Removal) =>
  r.state === 'error'
    ? `failed after ${formatDuration(r.duration_ms)}: ${r.error}`
    : `${r.rows_removed.toLocaleString('en-US')} rows removed · ${bytesFreedLabel(r)} · ${formatDuration(r.duration_ms)}`

/**
 * The dormancy sweep as it runs, for the Dormant projects card: the project going dormant now,
 * the ones waiting, and the result for each one that went dormant lately.
 */
export const DormantRemovals = () => {
  const removals = useRemovals()
  const active = (removals?.active ?? []).filter((r) => r.reason === 'went_dormant')
  const recent = (removals?.recent ?? []).filter((r) => r.reason === 'went_dormant').slice(0, MAX_DORMANT_RECENT)
  if (active.length === 0 && recent.length === 0) return null
  return (
    <Box sx={{ mt: 3 }}>
      {active.length > 0 && (
        <>
          <Typography variant="subtitle2" sx={{ mb: 0.5 }}>
            Going dormant now
          </Typography>
          <Stack spacing={1} sx={{ mb: recent.length > 0 ? 2 : 0 }}>
            {active.map((r) => (
              <Box key={r.id}>
                <Typography sx={pathSx}>
                  {r.project_path}
                  {batchLabel(r) ? ` · ${batchLabel(r)}` : ''}
                </Typography>
                <RemovalProgress removal={r} />
              </Box>
            ))}
          </Stack>
        </>
      )}
      {recent.length > 0 && (
        <>
          <Typography variant="subtitle2" sx={{ mb: 0.5 }}>
            Recently went dormant
          </Typography>
          {recent.map((r) => (
            <Typography
              key={r.id}
              variant="caption"
              color={r.state === 'error' ? 'error' : 'text.secondary'}
              sx={{ display: 'block', wordBreak: 'break-all' }}
            >
              {formatDateTime(r.finished_at)} · {r.project_path} · {finishedLine(r)}
            </Typography>
          ))}
        </>
      )}
    </Box>
  )
}

/**
 * Settings card listing every index removal on this instance: the ones running or queued, with
 * live progress, and the recent ones with what they removed.
 */
export const IndexRemovalsSection = () => {
  const removals = useRemovals()
  const active = removals?.active ?? []
  const recent = removals?.recent ?? []
  return (
    <Card variant="outlined" id={`settings-${REMOVALS_SECTION_ID}`} sx={settingsCardSx(false)}>
      <CardContent>
        <Typography variant="subtitle1" gutterBottom>
          Index removals
        </Typography>
        <Typography variant="caption" color="text.secondary" component="p" sx={{ mb: 1.5 }}>
          Every time an index is removed on this instance: a project went dormant, its folder disappeared, it was reset or
          pruned, or a person deleted it. Removals run one at a time. The recent list is kept across restarts.
        </Typography>

        {removals && (removals.reclaimable_bytes != null || removals.last_compaction) && (
          <Box sx={{ mb: 2 }} aria-label="Disk space">
            <Typography variant="subtitle2" sx={{ mb: 0.5 }}>
              Disk space
            </Typography>
            {removals.reclaimable_bytes != null && (
              <Typography variant="body2" color="text.secondary">
                {bytes(removals.reclaimable_bytes)} of the {bytes(removals.index_bytes ?? 0)} index file is free space left by
                removals. A compaction returns it to the disk; until then new indexing reuses it.
              </Typography>
            )}
            {removals.last_compaction && (
              <Typography variant="body2" color={removals.last_compaction.error ? 'error' : 'text.secondary'}>
                Last compaction {formatDateTime(removals.last_compaction.at)}: {compactionLabel(removals.last_compaction)}
              </Typography>
            )}
          </Box>
        )}

        <Typography variant="subtitle2" sx={{ mb: 1 }}>
          In progress
        </Typography>
        {!removals ? (
          <Typography variant="body2" color="text.secondary">
            Loading…
          </Typography>
        ) : active.length === 0 ? (
          <Typography variant="body2" color="text.secondary">
            Nothing is being removed.
          </Typography>
        ) : (
          <Stack spacing={1.5} aria-label="Removals in progress">
            {active.map((r) => (
              <Box key={r.id}>
                <Stack direction="row" spacing={1} sx={{ alignItems: 'center', flexWrap: 'wrap' }} useFlexGap>
                  <Typography sx={pathSx}>{r.project_path}</Typography>
                  <Chip size="small" variant="outlined" label={reasonLabel(r.reason)} />
                  <Chip
                    size="small"
                    variant="outlined"
                    color={r.state === 'running' ? 'warning' : 'default'}
                    label={r.state === 'running' ? 'running' : 'queued'}
                  />
                  {batchLabel(r) && (
                    <Typography variant="caption" color="text.secondary">
                      {batchLabel(r)}
                    </Typography>
                  )}
                </Stack>
                <RemovalProgress removal={r} />
              </Box>
            ))}
          </Stack>
        )}

        <Typography variant="subtitle2" sx={{ mt: 3, mb: 1 }}>
          Recent removals
        </Typography>
        {recent.length === 0 ? (
          <Typography variant="body2" color="text.secondary">
            {removals ? 'No index has been removed yet.' : 'Loading…'}
          </Typography>
        ) : (
          <Box sx={{ overflowX: 'auto' }}>
            <Table size="small" aria-label="Recent removals">
              <TableHead>
                <TableRow>
                  <TableCell>Project</TableCell>
                  <TableCell>Reason</TableCell>
                  <TableCell align="right">Rows removed</TableCell>
                  <TableCell>Space freed</TableCell>
                  <TableCell>Took</TableCell>
                  <TableCell>Finished</TableCell>
                </TableRow>
              </TableHead>
              <TableBody>
                {recent.map((r) => (
                  <TableRow key={r.id}>
                    <TableCell sx={pathSx}>
                      {r.project_path}
                      {r.state === 'error' && (
                        <Typography variant="caption" color="error" sx={{ display: 'block', fontFamily: 'inherit' }}>
                          Failed, the index was left in place: {r.error}
                        </Typography>
                      )}
                    </TableCell>
                    <TableCell>
                      {reasonLabel(r.reason)}
                      <Typography variant="caption" color="text.secondary" sx={{ display: 'block' }}>
                        {scopeNote(r)}
                      </Typography>
                    </TableCell>
                    <TableCell align="right">{r.state === 'error' ? '—' : r.rows_removed.toLocaleString('en-US')}</TableCell>
                    <TableCell>
                      {bytesFreedLabel(r)}
                      {r.compaction && (
                        <Typography variant="caption" color={r.compaction.error ? 'error' : 'text.secondary'} sx={{ display: 'block' }}>
                          {compactionLabel(r.compaction)}
                        </Typography>
                      )}
                    </TableCell>
                    <TableCell>{formatDuration(r.duration_ms)}</TableCell>
                    <TableCell>{formatDateTime(r.finished_at)}</TableCell>
                  </TableRow>
                ))}
              </TableBody>
            </Table>
          </Box>
        )}
      </CardContent>
    </Card>
  )
}
