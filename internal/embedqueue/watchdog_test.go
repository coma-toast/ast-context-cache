package embedqueue

import (
	"sync/atomic"
	"testing"
	"time"

	"github.com/coma-toast/ast-context-cache/internal/db"
)

func waitLiveZero(t *testing.T, live *atomic.Int64) {
	t.Helper()
	deadline := time.Now().Add(2 * time.Second)
	for live.Load() != 0 && time.Now().Before(deadline) {
		time.Sleep(5 * time.Millisecond)
	}
	if live.Load() != 0 {
		t.Fatalf("live workers still %d", live.Load())
	}
}

func ensureAuxStopForTest() {
	auxPool.mu.Lock()
	if auxPool.stop == nil {
		auxPool.stop = make(chan struct{}, absoluteAuxMaxWorkers)
	}
	auxPool.mu.Unlock()
}

// resetPauseStateForTest clears swap/maintenance pause left by prior tests
// (e.g. maybeQuietOnWorkersPaused after SetWorkerCount(0)). It ends those
// goroutines first: one still starting up could otherwise pause aux workers
// right after the reset.
func resetPauseStateForTest() {
	stopQuietOnPause()
	processingReadyAt.Store(0)
	primaryPool.mu.Lock()
	primaryPool.pauseDepth = 0
	primaryPool.pauseRestore = 0
	primaryPool.mu.Unlock()
	auxPool.mu.Lock()
	auxPool.pauseDepth = 0
	auxPool.pauseRestore = 0
	auxPool.mu.Unlock()
}

// forceStuckWorkers leaves target > 0 with effective/live at 0 (failed restore shape).
func forceStuckWorkers(t *testing.T, primaryTarget, auxTarget int) {
	t.Helper()
	Start(stubEmbedder{})
	ensureAuxStopForTest()
	resetPauseStateForTest()

	primaryPool.mu.Lock()
	primaryPool.target = primaryTarget
	if err := primaryPool.applyCountLocked(0, false); err != nil {
		primaryPool.mu.Unlock()
		t.Fatal(err)
	}
	primaryPool.mu.Unlock()
	waitLiveZero(t, &primaryPool.live)

	auxPool.mu.Lock()
	auxPool.target = auxTarget
	if auxPool.stop != nil {
		if err := auxPool.applyCountLocked(0, false); err != nil {
			auxPool.mu.Unlock()
			t.Fatal(err)
		}
	} else {
		auxPool.count = 0
	}
	auxPool.mu.Unlock()
	waitLiveZero(t, &auxPool.live)
}

func TestStuckWorkerAutoRecover(t *testing.T) {
	prevAfter := stuckRecoverAfter
	stuckRecoverAfter = 25 * time.Millisecond
	defer func() { stuckRecoverAfter = prevAfter }()

	forceStuckWorkers(t, 3, 2)
	resetStuckClock()
	lastAutoRecoverAt.Store(0)
	t.Cleanup(func() {
		// Stop any quiet-on-pause goroutines triggered by prior SetWorkerCount(0)
		// calls *before* we drain the pools: those goroutines restore aux workers
		// after their quiet window, and a restore that fires after the drain is
		// what left live aux workers behind under the race detector.
		stopQuietOnPause()
		resetStuckClock()
		lastAutoRecoverAt.Store(0)
		resetPauseStateForTest()
		_, _ = SetWorkerCount(0)
		auxPool.mu.Lock()
		_ = auxPool.applyCountLocked(0, false)
		auxPool.target = 0
		auxPool.mu.Unlock()
		stopQuietOnPause()
		resetPauseStateForTest()
		waitLiveZero(t, &primaryPool.live)
		waitLiveZero(t, &auxPool.live)
	})

	maybeRecoverStuckWorkers()
	if got := WorkerCount(); got != 0 {
		t.Fatalf("WorkerCount=%d want 0 before sustain window", got)
	}
	if Snapshot().LastAutoRecoverUnix != 0 {
		t.Fatal("expected no auto-recover yet")
	}

	// Wait for auto-recovery to complete with a generous deadline.
	// Using a fixed sleep was unreliable under the race detector because
	// goroutine scheduling delays could make the elapsed time less than
	// stuckRecoverAfter (25ms) even after the sleep. Instead, poll until
	// the recovery conditions are met.
	deadline := time.Now().Add(2 * time.Second)
	for time.Now().Before(deadline) {
		maybeRecoverStuckWorkers()
		if WorkerCount() == 3 && AuxWorkerCount() == 2 && LastAutoRecoverAt() != 0 {
			break
		}
		time.Sleep(10 * time.Millisecond)
	}

	if got := WorkerCount(); got != 3 {
		t.Fatalf("WorkerCount=%d want 3 after auto-recover", got)
	}
	if got := AuxWorkerCount(); got != 2 {
		t.Fatalf("AuxWorkerCount=%d want 2 after auto-recover", got)
	}
	if Snapshot().LastAutoRecoverUnix == 0 {
		t.Fatal("expected LastAutoRecoverUnix set")
	}
	if LastAutoRecoverAt() == 0 {
		t.Fatal("expected LastAutoRecoverAt set")
	}
}

func TestStuckWorkerNoRecoverWhenTargetZero(t *testing.T) {
	prevAfter := stuckRecoverAfter
	stuckRecoverAfter = 10 * time.Millisecond
	defer func() { stuckRecoverAfter = prevAfter }()

	Start(stubEmbedder{})
	resetPauseStateForTest()
	if _, err := SetWorkerCount(0); err != nil {
		t.Fatal(err)
	}
	resetPauseStateForTest() // quiet-on-pause may have bumped maintenance depth
	waitLiveZero(t, &primaryPool.live)
	resetStuckClock()
	lastAutoRecoverAt.Store(0)
	t.Cleanup(func() {
		resetStuckClock()
		lastAutoRecoverAt.Store(0)
		resetPauseStateForTest()
	})

	maybeRecoverStuckWorkers()
	time.Sleep(20 * time.Millisecond)
	maybeRecoverStuckWorkers()

	if got := WorkerCount(); got != 0 {
		t.Fatalf("WorkerCount=%d want 0 (intentional pause)", got)
	}
	if Snapshot().LastAutoRecoverUnix != 0 {
		t.Fatal("must not auto-recover intentional workers=0")
	}
}

func TestStuckWorkerNoRecoverDuringMaintenance(t *testing.T) {
	prevAfter := stuckRecoverAfter
	stuckRecoverAfter = 10 * time.Millisecond
	defer func() { stuckRecoverAfter = prevAfter }()

	forceStuckWorkers(t, 4, 0)
	primaryPool.mu.Lock()
	prevDepth := primaryPool.pauseDepth
	primaryPool.pauseDepth = 1
	primaryPool.mu.Unlock()
	resetStuckClock()
	lastAutoRecoverAt.Store(0)
	t.Cleanup(func() {
		primaryPool.mu.Lock()
		primaryPool.pauseDepth = prevDepth
		primaryPool.mu.Unlock()
		resetStuckClock()
		lastAutoRecoverAt.Store(0)
		resetPauseStateForTest()
		_, _ = SetWorkerCount(0)
		resetPauseStateForTest()
		waitLiveZero(t, &primaryPool.live)
	})

	maybeRecoverStuckWorkers()
	time.Sleep(20 * time.Millisecond)
	maybeRecoverStuckWorkers()

	if got := WorkerCount(); got != 0 {
		t.Fatalf("WorkerCount=%d want 0 during maintenance", got)
	}
	if Snapshot().LastAutoRecoverUnix != 0 {
		t.Fatal("must not auto-recover during maintenance/swap pause")
	}
}

func TestStuckWorkerNoRecoverUnderWalBackpressure(t *testing.T) {
	prevAfter := stuckRecoverAfter
	stuckRecoverAfter = 10 * time.Millisecond
	defer func() { stuckRecoverAfter = prevAfter }()

	forceStuckWorkers(t, 4, 0)
	db.SetWalBackpressureForTest(0, 0)
	resetStuckClock()
	lastAutoRecoverAt.Store(0)
	t.Cleanup(func() {
		db.SetWalBackpressureForTest(-1, 0)
		resetStuckClock()
		lastAutoRecoverAt.Store(0)
		resetPauseStateForTest()
		_, _ = SetWorkerCount(0)
		resetPauseStateForTest()
		waitLiveZero(t, &primaryPool.live)
	})

	maybeRecoverStuckWorkers()
	time.Sleep(20 * time.Millisecond)
	maybeRecoverStuckWorkers()

	if got := WorkerCount(); got != 0 {
		t.Fatalf("WorkerCount=%d want 0 while WAL backpressure holds workers", got)
	}
	if Snapshot().LastAutoRecoverUnix != 0 {
		t.Fatal("must not auto-recover against WAL backpressure")
	}
}

func TestShouldLogFlushRateLimit(t *testing.T) {
	flushLogMu.Lock()
	lastFlushLogAt = time.Time{}
	lastFlushPending = 0
	lastFlushInFlight = 0
	flushLogMu.Unlock()

	if !shouldLogFlush(5, 2) {
		t.Fatal("first flush log should be allowed")
	}
	if shouldLogFlush(5, 2) {
		t.Fatal("identical flush with inFlight>0 within 10s should be skipped")
	}
	if !shouldLogFlush(6, 2) {
		t.Fatal("pending change should allow log")
	}
	if !shouldLogFlush(6, 0) {
		t.Fatal("inFlight=0 should always allow log")
	}
	if !shouldLogFlush(6, 0) {
		t.Fatal("inFlight=0 again should still allow log")
	}
}
