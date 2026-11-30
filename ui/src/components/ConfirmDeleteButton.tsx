import { Button, IconButton, Tooltip } from '@mui/material'
import DeleteIcon from '@mui/icons-material/Delete'
import { useEffect, useState } from 'react'

const DISARM_AFTER_MS = 5000
const CONFIRM_KEYS_HINT = 'Enter or Space to confirm · Esc to cancel'

/** Label for the project delete actions: they remove everything, not just the index. */
export const FULL_DELETE_LABEL = 'Delete project and its notes, memory and handoffs'

/** Shown while a full project delete waits for its confirmation. */
export const FULL_DELETE_CONFIRM =
  'This cannot be undone. The index alone is dropped automatically when a project goes dormant or its folder disappears.'

/**
 * Two-step delete without a second mouse trip: the first activation swaps in a focused
 * "Confirm" button, so Enter or Space confirms right away. Esc, moving focus elsewhere,
 * or waiting DISARM_AFTER_MS cancels. `confirmHint` is shown above the Confirm button, and `text`
 * replaces the word "Delete" on the text variant.
 */
export function ConfirmDeleteButton({
  label,
  onConfirm,
  disabled,
  tooltip = 'Delete',
  variant = 'icon',
  text = 'Delete',
  confirmHint,
}: {
  label: string
  onConfirm: () => void
  disabled?: boolean
  tooltip?: string
  variant?: 'icon' | 'text'
  text?: string
  confirmHint?: string
}) {
  const [armed, setArmed] = useState(false)

  useEffect(() => {
    if (!armed) return
    const id = window.setTimeout(() => setArmed(false), DISARM_AFTER_MS)
    return () => window.clearTimeout(id)
  }, [armed])

  useEffect(() => {
    if (disabled) setArmed(false)
  }, [disabled])

  if (armed) {
    return (
      <Tooltip title={confirmHint ? `${confirmHint} ${CONFIRM_KEYS_HINT}` : CONFIRM_KEYS_HINT} open placement="top" arrow>
        <Button
          size="small"
          color="error"
          variant="contained"
          disableElevation
          autoFocus
          aria-label={`Confirm delete ${label}`}
          onClick={() => {
            setArmed(false)
            onConfirm()
          }}
          onBlur={() => setArmed(false)}
          onKeyDown={(e) => {
            if (e.key === 'Escape') {
              e.stopPropagation()
              setArmed(false)
            }
          }}
          sx={{ minWidth: 0, px: 1, py: 0.125, fontSize: 12, lineHeight: 1.5, whiteSpace: 'nowrap' }}
        >
          Confirm
        </Button>
      </Tooltip>
    )
  }

  if (variant === 'text') {
    return (
      <Button size="small" color="error" disabled={disabled} aria-label={`Delete ${label}`} onClick={() => setArmed(true)}>
        {text}
      </Button>
    )
  }

  return (
    <Tooltip title={tooltip}>
      <span>
        <IconButton size="small" color="error" aria-label={`Delete ${label}`} disabled={disabled} onClick={() => setArmed(true)}>
          <DeleteIcon fontSize="inherit" />
        </IconButton>
      </span>
    </Tooltip>
  )
}
