package embedqueue

import (
	"errors"
	"testing"

	"github.com/coma-toast/ast-context-cache/internal/embedder"
)

// withPools swaps the pool list for one test.
func withPools(t *testing.T, list ...*pool) {
	t.Helper()
	prev := pools
	pools = list
	t.Cleanup(func() { pools = prev })
}

func testPool(id string, emb embedder.Interface, workers int) *pool {
	return &pool{id: id, emb: emb, count: workers, target: workers}
}

// The first pool stands back for any other pool that can embed, not only the second.
func TestErroredPoolYieldsToAnyOtherPoolWithWorkers(t *testing.T) {
	t.Cleanup(func() {
		embedder.SetOnError(nil)
		embedder.MarkReady()
	})
	embedder.SetOnError(nil)
	first := &pool{id: "first", healthGated: true, emb: embedder.NewHashEmbedder(0), count: 2, target: 2}
	idle := testPool("idle", embedder.NewHashEmbedder(0), 0)
	third := testPool("third", embedder.NewHashEmbedder(0), 1)
	withPools(t, first, idle, third)

	embedder.MarkReady()
	if !first.shouldProcess() {
		t.Fatal("a healthy pool must process")
	}
	embedder.MarkError(errors.New("connection refused"))
	if first.shouldProcess() {
		t.Fatal("errored first pool must yield while the third pool has workers")
	}
	if !otherPoolCanProcess(first) {
		t.Fatal("third pool can process")
	}
	if !idle.shouldProcess() || !third.shouldProcess() {
		t.Fatal("pools without health tracking always process")
	}

	third.mu.Lock()
	third.count, third.target = 0, 0
	third.mu.Unlock()
	if !first.shouldProcess() {
		t.Fatal("with no other pool able to embed, the errored pool keeps taking jobs to re-pend them")
	}
}

// A pool with workers but no embedder cannot take over.
func TestPoolWithoutEmbedderCannotProcess(t *testing.T) {
	first := &pool{id: "first", healthGated: true}
	withPools(t, first, testPool("second", nil, 3))
	if otherPoolCanProcess(first) {
		t.Fatal("a pool without an embedder has no workers that can embed")
	}
}

// Each pool reads its own settings rows and limits.
func TestPoolConfigIsPerPool(t *testing.T) {
	if primaryPool.cfg.workersSetting != "EMBED_WORKERS" || primaryPool.cfg.maxSetting != "embed_worker_max" {
		t.Fatalf("primary pool settings = %+v", primaryPool.cfg)
	}
	if auxPool.cfg.workersSetting != "EMBED_AUX_WORKERS" || auxPool.cfg.maxSetting != "embed_aux_worker_max" {
		t.Fatalf("aux pool settings = %+v", auxPool.cfg)
	}
	if primaryPool.label() != "workers" || auxPool.label() != "aux workers" {
		t.Fatalf("labels = %q, %q", primaryPool.label(), auxPool.label())
	}
	if !primaryPool.healthGated || auxPool.healthGated {
		t.Fatal("only the first pool is health-gated")
	}
}
