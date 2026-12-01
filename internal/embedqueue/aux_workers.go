package embedqueue

import (
	"sync"

	"github.com/coma-toast/ast-context-cache/internal/embedder"
	"github.com/coma-toast/ast-context-cache/internal/errs"
)

const (
	defaultAuxWorkers        = 0
	DefaultAuxMaxWorkers     = 10
	absoluteAuxMaxWorkers    = 32
	embedAuxWorkersSetting   = "EMBED_AUX_WORKERS"
	embedAuxWorkerMaxSetting = "embed_aux_worker_max"
)

var errAuxQueueNotStarted = errs.New("aux embed queue not started")

var auxStarted sync.Once

// SetAuxEmbedder sets the embedder for the second pool's workers.
func SetAuxEmbedder(e embedder.Interface) { auxPool.setEmbedder(e) }

func queueAuxEmbedder() embedder.Interface { return auxPool.embedder() }

// AuxMaxWorkers returns the upper limit for aux embed workers.
func AuxMaxWorkers() int { return auxPool.maxWorkers() }

// AuxWorkerCount returns configured aux worker goroutines.
func AuxWorkerCount() int { return auxPool.workerCount() }

// AuxWorkerTarget returns the persisted aux worker target.
func AuxWorkerTarget() int { return auxPool.workerTarget() }

// AuxWorkerLive returns running aux worker goroutines.
func AuxWorkerLive() int { return int(auxPool.live.Load()) }

// SetAuxWorkerCount changes aux worker pool size.
func SetAuxWorkerCount(n int) (int, error) { return auxPool.setCount(n) }

// AdjustAuxWorkers atomically adds delta to the persisted aux worker target.
func AdjustAuxWorkers(delta int) (int, error) { return auxPool.adjust(delta) }

// ClampAuxWorkersToMax lowers aux worker count when the configured max shrinks.
func ClampAuxWorkersToMax() error { return auxPool.clampToMax() }

// StartAux launches the second pool's worker goroutines on the shared job channels.
func StartAux(e embedder.Interface) {
	if e == nil {
		return
	}
	auxStarted.Do(func() {
		n := auxPool.start(e)
		logger.Info("Aux workers started (backend catch-up pool)", "workers", n)
	})
}
