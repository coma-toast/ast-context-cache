package embedqueue

import (
	"sync/atomic"
	"time"
)

// MaintenancePaused reports whether embed workers are paused for DB maintenance or swap.
func MaintenancePaused() bool {
	if SwapPaused() {
		return true
	}
	for _, p := range pools[1:] {
		p.mu.Lock()
		paused := p.pauseDepth > 0
		p.mu.Unlock()
		if paused {
			return true
		}
	}
	return false
}

// QueueIdleForWAL is true when no embed work is queued, pending, or in-flight.
func QueueIdleForWAL() bool {
	s := Snapshot()
	return s.InFlight == 0 && s.Queued == 0 && s.Pending == 0 && len(pendingCh()) == 0
}

// PauseAllForMaintenance stops primary and aux embed workers and waits for in-flight work.
// Aux is paused first so it cannot keep feeding jobs while primary drains.
func PauseAllForMaintenance(timeout time.Duration) {
	if timeout <= 0 {
		timeout = defaultSwapDrainTimeout
	}
	pauseAuxForMaintenance()
	for _, p := range pools[1:] {
		cancelInFlightEmbedderRequests(p.embedder())
	}
	PrepareForEmbedderSwap(timeout)
	deadline := time.Now().Add(timeout)
	for time.Now().Before(deadline) {
		if atomic.LoadInt64(&inFlight) == 0 && liveWorkers() == 0 {
			break
		}
		time.Sleep(50 * time.Millisecond)
	}
	if n := atomic.LoadInt64(&inFlight); n > 0 {
		logger.Warn("Maintenance drain timed out with in-flight embeds", "in_flight", n, "primary_live", WorkerLive(), "aux_live", AuxWorkerLive())
	}
}

// pauseAuxForMaintenance pauses every pool but the first, remembering each one's target so
// the restore brings back the configured pool, not a mid-drain live count.
func pauseAuxForMaintenance() {
	for _, p := range pools[1:] {
		p.mu.Lock()
		p.pauseLocked(p.target, "DB maintenance")
		p.mu.Unlock()
	}
}

// RestoreAfterMaintenance resumes workers paused by PauseAllForMaintenance.
func RestoreAfterMaintenance() {
	RestoreWorkersAfterSwap()
	restoreAuxAfterMaintenance()
}

// restoreAuxAfterMaintenance undoes one pauseAuxForMaintenance. A caller that
// paused only aux uses it rather than RestoreAfterMaintenance, which would also
// undo a swap pause that caller never took.
func restoreAuxAfterMaintenance() {
	for _, p := range pools[1:] {
		p.resume("DB maintenance")
	}
}
