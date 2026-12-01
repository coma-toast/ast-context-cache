package embedqueue

import (
	"sync/atomic"
	"testing"
)

func TestSnapshotInFlightPools(t *testing.T) {
	prevIn, prevPri, prevAux := atomic.LoadInt64(&inFlight), atomic.LoadInt64(&primaryPool.inFlight), atomic.LoadInt64(&auxPool.inFlight)
	atomic.StoreInt64(&inFlight, 3)
	atomic.StoreInt64(&primaryPool.inFlight, 1)
	atomic.StoreInt64(&auxPool.inFlight, 2)
	defer func() {
		atomic.StoreInt64(&inFlight, prevIn)
		atomic.StoreInt64(&primaryPool.inFlight, prevPri)
		atomic.StoreInt64(&auxPool.inFlight, prevAux)
	}()
	s := Snapshot()
	if s.InFlight != 3 || s.InFlightPrimary != 1 || s.InFlightAux != 2 {
		t.Fatalf("snapshot pools: total=%d primary=%d aux=%d", s.InFlight, s.InFlightPrimary, s.InFlightAux)
	}
}

func TestCurrentJobsIncludesPool(t *testing.T) {
	activeMu.Lock()
	prevJobs, prevProj, prevPools := activeJobs, activeProjects, activePools
	activeJobs = map[string]struct{}{}
	activeProjects = map[string]string{}
	activePools = map[string]string{}
	activeMu.Unlock()
	defer func() {
		activeMu.Lock()
		activeJobs, activeProjects, activePools = prevJobs, prevProj, prevPools
		activeMu.Unlock()
	}()

	trackJobStart("/a.go", "/proj", primaryPoolID)
	trackJobStart("/b.go", "/proj", auxPoolID)
	jobs := CurrentJobs()
	if len(jobs) != 2 {
		t.Fatalf("jobs=%d want 2", len(jobs))
	}
	byFile := map[string]string{}
	for _, j := range jobs {
		byFile[j.File] = j.Pool
	}
	if byFile["/a.go"] != "primary" || byFile["/b.go"] != "aux" {
		t.Fatalf("pools=%v", byFile)
	}
	trackJobEnd("/a.go")
	trackJobEnd("/b.go")
	if len(CurrentJobs()) != 0 {
		t.Fatal("expected empty after end")
	}
}
