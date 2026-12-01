package embedqueue

import (
	"sync"
	"sync/atomic"
	"time"

	"github.com/coma-toast/ast-context-cache/internal/db"
)

// stuckRecoverAfter is how long workers must stay stuck before auto-recover.
// Tests may shorten this.
var stuckRecoverAfter = 5 * time.Minute

var (
	stuckWatchOnce    sync.Once
	stuckMu           sync.Mutex
	stuckSince        time.Time
	lastAutoRecoverAt atomic.Int64
)

func startStuckWorkerWatchdog() {
	stuckWatchOnce.Do(func() {
		go stuckWorkerWatchdogLoop()
	})
}

func stuckWorkerWatchdogLoop() {
	ticker := time.NewTicker(30 * time.Second)
	defer ticker.Stop()
	for range ticker.C {
		maybeRecoverStuckWorkers()
	}
}

func resetStuckClock() {
	stuckMu.Lock()
	stuckSince = time.Time{}
	stuckMu.Unlock()
}

// maybeRecoverStuckWorkers restores primary (and aux) workers when the effective
// pool is stuck at zero while the target remains > 0 for stuckRecoverAfter.
// Intentional pause (target 0) and active maintenance/swap are ignored.
func maybeRecoverStuckWorkers() {
	if MaintenancePaused() {
		resetStuckClock()
		return
	}
	// WAL backpressure parks workers at 0 on purpose; the pressure loop restores them.
	if db.WalBackpressurePaused() {
		resetStuckClock()
		return
	}
	if WorkerTarget() <= 0 || WorkerCount() != 0 || WorkerLive() != 0 {
		resetStuckClock()
		return
	}

	stuckMu.Lock()
	if stuckSince.IsZero() {
		stuckSince = time.Now()
		stuckMu.Unlock()
		return
	}
	elapsed := time.Since(stuckSince)
	stuckMu.Unlock()
	if elapsed < stuckRecoverAfter {
		return
	}

	primaryPool.mu.Lock()
	target := primaryPool.target
	n := db.CappedEmbedWorkers(target)
	err := primaryPool.applyCountLocked(n, false)
	primaryPool.mu.Unlock()
	if err != nil {
		logger.Warn("Failed to auto-recover workers", "error", err)
		return
	}

	auxTarget := 0
	for _, p := range pools[1:] {
		p.mu.Lock()
		auxTarget += p.target
		if p.target > 0 && p.count == 0 {
			if err := p.applyCountLocked(db.CappedEmbedWorkers(p.target), false); err != nil {
				logger.Warn("Failed to auto-recover "+p.label(), "error", err)
			}
		}
		p.mu.Unlock()
	}

	lastAutoRecoverAt.Store(time.Now().Unix())
	resetStuckClock()
	logger.Info("Auto-recovered workers after stuck pause", "target", target, "aux", auxTarget)
}

// LastAutoRecoverAt returns the unix time of the last stuck-worker auto-recover, or 0.
func LastAutoRecoverAt() int64 {
	return lastAutoRecoverAt.Load()
}
