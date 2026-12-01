package embedqueue

import (
	"sync/atomic"
	"time"
)

const defaultSwapDrainTimeout = 2 * time.Minute

// SwapPaused reports whether workers are paused for embedder swap or WAL maintenance.
func SwapPaused() bool {
	primaryPool.mu.Lock()
	defer primaryPool.mu.Unlock()
	return primaryPool.pauseDepth > 0
}

func cancelInFlightEmbedderRequests(e interface{}) {
	if c, ok := e.(interface{ CancelInFlight() }); ok {
		c.CancelInFlight()
	}
}

// PrepareForEmbedderSwap stops workers and waits for in-flight embeds before backend reload.
func PrepareForEmbedderSwap(timeout time.Duration) {
	if !workersStarted() {
		return
	}
	if timeout <= 0 {
		timeout = defaultSwapDrainTimeout
	}
	primaryPool.mu.Lock()
	primaryPool.pauseLocked(primaryPool.count, "embedder swap")
	primaryPool.mu.Unlock()
	cancelInFlightEmbedderRequests(queueEmbedder())
	deadline := time.Now().Add(timeout)
	for atomic.LoadInt64(&inFlight) > 0 && time.Now().Before(deadline) {
		time.Sleep(50 * time.Millisecond)
	}
	if n := atomic.LoadInt64(&inFlight); n > 0 {
		logger.Warn("Swap prep timed out with in-flight embeds still running", "in_flight", n)
	}
	if n := DrainQueueToPending(); n > 0 {
		logger.Info("Drained queued jobs before embedder swap", "jobs", n)
	}
}

// RestoreWorkersAfterSwap resumes workers paused by PrepareForEmbedderSwap (not persisted).
// Before Start, PrepareForEmbedderSwap takes no pause, so the depth check covers that case.
func RestoreWorkersAfterSwap() {
	primaryPool.resume("embedder swap")
}
