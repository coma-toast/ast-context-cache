package embedqueue

import (
	"sync"
	"sync/atomic"
	"time"

	"github.com/coma-toast/ast-context-cache/internal/embedder"
)

// Pool ids. They are the embedder ids of the two migrated entries and the values of
// ActivityEntry.Pool.
const (
	primaryPoolID = embedder.PrimaryID
	auxPoolID     = embedder.AuxID
)

// poolConfig is what differs between pools: the settings rows that hold the worker count
// and its upper limit, and their defaults.
type poolConfig struct {
	workersSetting string
	maxSetting     string
	defaultWorkers int
	defaultMax     int
	hardMax        int
}

// pool is one embedder's worker goroutines. Every pool reads the same job lanes.
type pool struct {
	id  string
	cfg poolConfig
	// healthGated pools stand back while their embedder is in error and another pool can
	// take the work. Only the first embedder is health-tracked.
	healthGated bool
	// errNotStarted is returned when workers are changed before the pool's start.
	errNotStarted error

	embMu sync.RWMutex
	emb   embedder.Interface

	// mu guards count, target, stop, manualOverrideAt, pauseDepth, pauseRestore,
	// lastThrottle and startupOverride.
	mu               sync.Mutex
	count            int // worker goroutines asked to run
	target           int // persisted/desired count (count is lower while throttled or paused)
	stop             chan struct{}
	manualOverrideAt time.Time
	pauseDepth       int // nested swap (first pool) or maintenance (other pools) pauses
	pauseRestore     int // count to bring back when pauseDepth returns to 0
	lastThrottle     int
	startupOverride  *int // this process only, not persisted

	live     atomic.Int64 // goroutines still running (may exceed count while draining)
	inFlight int64        // jobs being embedded; atomic
}

func (p *pool) setEmbedder(e embedder.Interface) {
	p.embMu.Lock()
	p.emb = e
	p.embMu.Unlock()
}

func (p *pool) embedder() embedder.Interface {
	p.embMu.RLock()
	defer p.embMu.RUnlock()
	return p.emb
}

var (
	primaryPool = &pool{
		id:            primaryPoolID,
		healthGated:   true,
		errNotStarted: errQueueNotStarted,
		count:         defaultWorkers,
		target:        defaultWorkers,
		cfg: poolConfig{
			workersSetting: embedWorkersSetting,
			maxSetting:     embedWorkerMaxSetting,
			defaultWorkers: defaultWorkers,
			defaultMax:     DefaultMaxWorkers,
			hardMax:        AbsoluteMaxWorkers,
		},
	}
	auxPool = &pool{
		id:            auxPoolID,
		errNotStarted: errAuxQueueNotStarted,
		count:         defaultAuxWorkers,
		target:        defaultAuxWorkers,
		cfg: poolConfig{
			workersSetting: embedAuxWorkersSetting,
			maxSetting:     embedAuxWorkerMaxSetting,
			defaultWorkers: defaultAuxWorkers,
			defaultMax:     DefaultAuxMaxWorkers,
			hardMax:        absoluteAuxMaxWorkers,
		},
	}
	// pools is every worker pool in list order; the first belongs to the embedder that
	// answers search.
	pools = []*pool{primaryPool, auxPool}
)
