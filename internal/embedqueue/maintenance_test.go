package embedqueue

import (
	"sync/atomic"
	"testing"
)

func TestQueueIdleForWALIncludesPending(t *testing.T) {
	resetLanesForTest(t, 4)
	pendingMu.Lock()
	pending = map[string]job{"a\x00/p": {file: "a", projectPath: "/p"}}
	pendingMu.Unlock()
	atomic.StoreInt64(&inFlight, 0)
	if QueueIdleForWAL() {
		t.Fatal("expected not idle with pending backlog")
	}
	pendingMu.Lock()
	pending = map[string]job{}
	pendingMu.Unlock()
	if !QueueIdleForWAL() {
		t.Fatal("expected idle with empty pending")
	}
}

func TestFlushPendingBlockedDuringMaintenance(t *testing.T) {
	l := resetLanesForTest(t, 4)
	pendingMu.Lock()
	pending = map[string]job{"f\x00/p": {file: "f", projectPath: "/p"}}
	pendingMu.Unlock()
	primaryPool.mu.Lock()
	primaryPool.pauseDepth = 1
	primaryPool.mu.Unlock()
	defer func() {
		primaryPool.mu.Lock()
		primaryPool.pauseDepth = 0
		primaryPool.mu.Unlock()
		pendingMu.Lock()
		pending = map[string]job{}
		pendingMu.Unlock()
	}()
	flushPendingIfReady()
	if len(l.pending) != 0 {
		t.Fatalf("expected no re-queue during maintenance, pending queue=%d", len(l.pending))
	}
}

func TestPauseAuxForMaintenanceUsesTarget(t *testing.T) {
	auxPool.mu.Lock()
	prevCount, prevTarget, prevDepth, prevRestore := auxPool.count, auxPool.target, auxPool.pauseDepth, auxPool.pauseRestore
	auxPool.stop = make(chan struct{}, 8)
	auxPool.count = 2
	auxPool.target = 5
	auxPool.pauseDepth = 0
	auxPool.pauseRestore = 0
	auxPool.mu.Unlock()
	defer func() {
		auxPool.mu.Lock()
		// Drain any stop signals from pause.
		for len(auxPool.stop) > 0 {
			<-auxPool.stop
		}
		auxPool.count, auxPool.target = prevCount, prevTarget
		auxPool.pauseDepth, auxPool.pauseRestore = prevDepth, prevRestore
		auxPool.stop = nil
		auxPool.mu.Unlock()
	}()

	pauseAuxForMaintenance()
	auxPool.mu.Lock()
	gotCount, gotTarget, gotRestore, gotDepth := auxPool.count, auxPool.target, auxPool.pauseRestore, auxPool.pauseDepth
	auxPool.mu.Unlock()
	if gotCount != 0 {
		t.Fatalf("aux live count=%d want 0", gotCount)
	}
	if gotTarget != 5 {
		t.Fatalf("aux target changed to %d; want unchanged 5", gotTarget)
	}
	if gotRestore != 5 {
		t.Fatalf("restore aux=%d want 5 (saved target)", gotRestore)
	}
	if gotDepth != 1 {
		t.Fatalf("auxPool.pauseDepth=%d want 1", gotDepth)
	}
}
