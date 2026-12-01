package embedqueue

import (
	"fmt"
	"strconv"
	"sync/atomic"
	"time"

	"github.com/coma-toast/ast-context-cache/internal/db"
	"github.com/coma-toast/ast-context-cache/internal/embedder"
	"github.com/coma-toast/ast-context-cache/internal/errs"
	"github.com/coma-toast/ast-context-cache/internal/realtime"
)

const (
	MinWorkers             = 0
	DefaultMaxWorkers      = 15
	AbsoluteMaxWorkers     = 64
	defaultWorkers         = 3
	embedWorkersSetting    = "EMBED_WORKERS"
	embedWorkerMaxSetting  = "embed_worker_max"
	startupProcessingDelay = 10 * time.Second

	// manualOverrideGrace is how long a manual SetWorkerCount/AdjustWorkers (or aux
	// equivalent) call is protected from the WAL-backpressure ceiling. Without this,
	// applyWalBackpressure's 30s ticker would silently reset the pool right back down
	// on its very next tick — embedding activity itself writes to the WAL, so it almost
	// never shrinks by the required 4MB in that window, meaning an operator's manual
	// raise never got a real chance to run before being undone.
	manualOverrideGrace = 2 * time.Minute
)

var errQueueNotStarted = errs.New("embed queue not started")

var (
	processingReadyAt atomic.Int64 // UnixNano workers wait for; 0 = none. Polled by running workers.
	backpressureKick  atomic.Bool
)

func beginProcessingWindow() {
	processingReadyAt.Store(time.Now().Add(startupProcessingDelay).UnixNano())
	if startupProcessingDelay > 0 {
		logger.Info("Embed queue processing delayed", "delay", startupProcessingDelay)
	}
}

func waitForProcessingReady() {
	for {
		at := processingReadyAt.Load()
		if at == 0 {
			return
		}
		d := time.Until(time.Unix(0, at))
		if d <= 0 {
			return
		}
		if d > 50*time.Millisecond {
			d = 50 * time.Millisecond
		}
		time.Sleep(d)
	}
}

// SetStartupWorkers overrides the DB worker count for this process only (not persisted).
func SetStartupWorkers(n int) {
	primaryPool.startupOverride = &n
}

// WorkerLive returns goroutines still running (may exceed WorkerCount while draining).
func WorkerLive() int {
	return int(primaryPool.live.Load())
}

func notifyWorkerPoolLiveChange() {
	realtime.Notify(realtime.IndexHealth | realtime.HealthBar)
}

// maxWorkers returns the pool's configured upper limit for worker goroutines.
func (p *pool) maxWorkers() int {
	raw := db.GetSetting(p.cfg.maxSetting, strconv.Itoa(p.cfg.defaultMax))
	n, err := strconv.Atoi(raw)
	if err != nil || n < 1 {
		return p.cfg.defaultMax
	}
	if n > p.cfg.hardMax {
		return p.cfg.hardMax
	}
	return n
}

// loadCount reads the persisted worker count (or this process's startup override).
func (p *pool) loadCount() int {
	if p.startupOverride != nil {
		return p.clampCount(*p.startupOverride)
	}
	raw := db.GetSetting(p.cfg.workersSetting, strconv.Itoa(p.cfg.defaultWorkers))
	n, err := strconv.Atoi(raw)
	if err != nil || n < MinWorkers {
		return p.cfg.defaultWorkers
	}
	return p.clampCount(n)
}

func (p *pool) clampCount(n int) int {
	if n < MinWorkers {
		n = MinWorkers
	}
	if max := p.maxWorkers(); n > max {
		return max
	}
	return n
}

// label names the pool's workers in logs and range errors: "workers", "aux workers".
func (p *pool) label() string {
	if p == primaryPool {
		return "workers"
	}
	return p.id + " workers"
}

func (p *pool) persistCount(n int) {
	if err := db.SetSetting(p.cfg.workersSetting, strconv.Itoa(n)); err != nil {
		logger.Warn("Failed to persist "+p.label(), "error", err)
	}
}

// workerCount returns the worker goroutines asked to run.
func (p *pool) workerCount() int {
	p.mu.Lock()
	defer p.mu.Unlock()
	return p.count
}

// workerTarget returns the persisted/desired count (may exceed count under WAL throttle).
func (p *pool) workerTarget() int {
	p.mu.Lock()
	defer p.mu.Unlock()
	return p.target
}

// hasWorkers reports whether the pool has an embedder and is meant to run workers.
func (p *pool) hasWorkers() bool {
	if p.embedder() == nil {
		return false
	}
	p.mu.Lock()
	defer p.mu.Unlock()
	return max(p.target, p.count) > 0
}

// applyCountLocked starts or stops goroutines until n are asked to run. persist makes n
// the pool's saved target. Called with p.mu held.
func (p *pool) applyCountLocked(n int, persist bool) error {
	if p.stop == nil {
		return p.errNotStarted
	}
	for p.count < n {
		p.startWorker()
		p.count++
	}
	for p.count > n {
		p.stop <- struct{}{}
		p.count--
	}
	if persist {
		p.target = p.count
		p.persistCount(p.count)
		logger.Info("Workers set", "pool", p.id, "workers", p.count)
		if p == primaryPool {
			maybeQuietOnWorkersPaused(p.count)
		}
		p.manualOverrideAt = time.Now()
	}
	realtime.Notify(realtime.EmbedFinished | realtime.IndexHealth)
	return nil
}

// clampToMax lowers the live worker count when the configured max shrinks.
func (p *pool) clampToMax() error {
	p.mu.Lock()
	defer p.mu.Unlock()
	max := p.maxWorkers()
	if p.count <= max {
		return nil
	}
	return p.applyCountLocked(max, true)
}

// setCount changes the pool size (MinWorkers..maxWorkers()) and persists it.
func (p *pool) setCount(n int) (int, error) {
	max := p.maxWorkers()
	if n < MinWorkers || n > max {
		return p.workerTarget(), workerRangeErr(p.label(), n, max)
	}
	p.mu.Lock()
	defer p.mu.Unlock()
	if err := p.applyCountLocked(n, true); err != nil {
		return p.target, err
	}
	return p.target, nil
}

// adjust atomically adds delta to the persisted worker target.
func (p *pool) adjust(delta int) (int, error) {
	p.mu.Lock()
	defer p.mu.Unlock()
	n := p.target + delta
	max := p.maxWorkers()
	if n < MinWorkers || n > max {
		return p.target, workerRangeErr(p.label(), n, max)
	}
	if err := p.applyCountLocked(n, true); err != nil {
		return p.target, err
	}
	return p.target, nil
}

// start loads the persisted worker count and launches that many workers on e. It returns
// the count started. Called once per pool.
func (p *pool) start(e embedder.Interface) int {
	p.setEmbedder(e)
	p.mu.Lock()
	p.stop = make(chan struct{}, p.cfg.hardMax)
	p.count = p.loadCount()
	p.target = p.count
	n := p.count
	p.mu.Unlock()
	for i := 0; i < n; i++ {
		p.startWorker()
	}
	return n
}

// liveWorkers is the number of worker goroutines still running across every pool.
func liveWorkers() int {
	var n int64
	for _, p := range pools {
		n += p.live.Load()
	}
	return int(n)
}

// startWorker counts the worker live before launching it, so live never reads 0 while a
// just-started worker has yet to run.
func (p *pool) startWorker() {
	p.live.Add(1)
	go p.work()
}

// work is one worker goroutine: it takes jobs from the shared lanes until told to stop.
func (p *pool) work() {
	defer func() {
		p.live.Add(-1)
		notifyWorkerPoolLiveChange()
	}()
	waitForProcessingReady()
	for {
		select {
		case <-p.stop:
			return
		default:
		}
		// An errored embedder leaves channel jobs for a pool that can still embed.
		if !p.shouldProcess() {
			select {
			case <-p.stop:
				return
			case <-time.After(200 * time.Millisecond):
				continue
			}
		}
		l := queueLanes()
		select {
		case <-p.stop:
			return
		case j := <-l.pending:
			p.run(j)
		default:
			select {
			case <-p.stop:
				return
			case j := <-l.pending:
				p.run(j)
			case j := <-l.high:
				p.run(j)
			case j := <-l.low:
				p.run(j)
			}
		}
	}
}

// shouldProcess is false when this pool's embedder is unhealthy and another pool's workers
// can drain the queue instead (avoids re-pending jobs this pool cannot run). Pools whose
// embedder has no health tracking always process.
func (p *pool) shouldProcess() bool {
	if !p.healthGated {
		return true
	}
	if state, _ := embedder.HealthState(); state != "error" {
		return true
	}
	return !otherPoolCanProcess(p)
}

// otherPoolCanProcess reports whether a pool other than self can embed right now: it has
// an embedder and workers, and is not waiting on the health state self is gated by.
func otherPoolCanProcess(self *pool) bool {
	for _, p := range pools {
		if p != self && !p.healthGated && p.hasWorkers() {
			return true
		}
	}
	return false
}

// catchUpAvailable reports whether another pool can process embed jobs while the first
// embedder is unhealthy. Jobs are queued when it is true and parked as pending when not.
func catchUpAvailable() bool {
	return otherPoolCanProcess(primaryPool)
}

// pause stops the pool's workers for a swap or maintenance. Pauses nest; the first one
// remembers restore, the worker count the matching resume brings back.
func (p *pool) pauseLocked(restore int, reason string) {
	p.pauseDepth++
	if p.pauseDepth != 1 {
		return
	}
	p.pauseRestore = restore
	if p.stop == nil || (p.count == 0 && restore == 0) {
		return
	}
	prev := p.count
	if err := p.applyCountLocked(0, false); err != nil {
		logger.Warn("Failed to pause "+p.label()+" for "+reason, "error", err)
		return
	}
	logger.Info("Paused "+p.label()+" for "+reason, "workers", prev, "target", restore)
}

// resume undoes one pause; the last one restores the remembered worker count (not persisted).
func (p *pool) resume(reason string) {
	p.mu.Lock()
	defer p.mu.Unlock()
	if p.pauseDepth <= 0 {
		return
	}
	p.pauseDepth--
	if p.pauseDepth > 0 {
		return
	}
	n := p.pauseRestore
	p.pauseRestore = 0
	if n <= 0 || p.stop == nil {
		return
	}
	if max := p.maxWorkers(); n > max {
		n = max
	}
	if err := p.applyCountLocked(n, false); err != nil {
		logger.Warn("Failed to restore "+p.label()+" after "+reason, "error", err)
		return
	}
	logger.Info("Restored "+p.label()+" after "+reason, "workers", n)
}

// MaxWorkers returns the configured upper limit for embed worker goroutines.
func MaxWorkers() int { return primaryPool.maxWorkers() }

// WorkerCount returns configured embed worker goroutines.
func WorkerCount() int { return primaryPool.workerCount() }

// WorkerTarget returns the persisted/desired worker count (may exceed live count under WAL throttle).
func WorkerTarget() int { return primaryPool.workerTarget() }

// ClampWorkersToMax lowers the live worker count when the configured max shrinks.
func ClampWorkersToMax() error { return primaryPool.clampToMax() }

// SetWorkerCount changes the worker pool size (clamped to MinWorkers..MaxWorkers()).
func SetWorkerCount(n int) (int, error) { return primaryPool.setCount(n) }

// AdjustWorkers atomically adds delta to the persisted worker target.
func AdjustWorkers(delta int) (int, error) { return primaryPool.adjust(delta) }

func workersStarted() bool {
	primaryPool.mu.Lock()
	defer primaryPool.mu.Unlock()
	return primaryPool.stop != nil
}

func startPressureBackoff() {
	go func() {
		ticker := time.NewTicker(30 * time.Second)
		defer ticker.Stop()
		for range ticker.C {
			applyWalBackpressure()
		}
	}()
}

// applyWalBackpressure resizes both embed pools to the current WAL ceiling. The ceiling
// ratchets down to 0 while the WAL refuses to drain, so writers stop and TRUNCATE can win.
// A pool that was manually set within manualOverrideGrace is exempt from being reduced
// below what was requested — see applyPrimaryCeiling/applyAuxCeiling.
func applyWalBackpressure() {
	primaryPool.mu.Lock()
	paused := primaryPool.pauseDepth > 0
	target := primaryPool.target
	primaryPool.mu.Unlock()
	if paused {
		return
	}
	ceiling := backpressureCeiling(target)
	applyPrimaryCeiling(target, ceiling)
	for _, p := range pools[1:] {
		p.applyCeiling(ceiling)
	}
	if ceiling == 0 {
		kickBackpressureCheckpoint()
	}
}

// backpressureCeiling is the embed-worker ceiling from WAL size, tightened by low free
// space on the data volume (critical -> 0, which also kicks a WAL TRUNCATE to give space
// back). -1 means no ceiling.
func backpressureCeiling(target int) int {
	for _, p := range pools[1:] {
		target = max(target, p.workerTarget())
	}
	return db.DiskSpaceCeiling(db.UpdateWalBackpressure(target))
}

func applyPrimaryCeiling(target, ceiling int) {
	n := db.ThrottledEmbedWorkers(target)
	primaryPool.mu.Lock()
	if primaryPool.pauseDepth > 0 {
		primaryPool.mu.Unlock()
		return
	}
	if ceiling >= 0 && ceiling < n && time.Since(primaryPool.manualOverrideAt) >= manualOverrideGrace {
		n = ceiling
	}
	cur := primaryPool.count
	if n == cur {
		primaryPool.lastThrottle = n
		primaryPool.mu.Unlock()
		return
	}
	err := primaryPool.applyCountLocked(n, false)
	got := primaryPool.count
	primaryPool.mu.Unlock()
	if err != nil {
		return
	}
	prev := primaryPool.lastThrottle
	primaryPool.lastThrottle = got
	if n < target {
		logger.Info("Throttled workers", "from", cur, "to", n, "target", target, "wal", db.FormatFileSize(db.WalFileBytes()))
	} else if got > prev || (got == target && cur < target) {
		logger.Info("Restored workers", "workers", got, "wal", db.FormatFileSize(db.WalFileBytes()))
	}
}

// applyCeiling throttles a pool other than the first too: it writes to the same index.db,
// so leaving it running would keep the WAL growing after the first pool is drained.
func (p *pool) applyCeiling(ceiling int) {
	if MaintenancePaused() {
		return
	}
	p.mu.Lock()
	defer p.mu.Unlock()
	if p.stop == nil || p.pauseDepth > 0 {
		return
	}
	want := p.target
	if ceiling >= 0 && ceiling < want && time.Since(p.manualOverrideAt) >= manualOverrideGrace {
		want = ceiling
	}
	prev := p.count
	if want == prev {
		return
	}
	if err := p.applyCountLocked(want, false); err != nil {
		logger.Warn("Failed to apply WAL throttle to "+p.label(), "error", err)
		return
	}
	logger.Info("Workers adjusted for WAL ceiling", "pool", p.id, "from", prev, "to", want, "target", p.target)
}

// kickBackpressureCheckpoint asks for a forced TRUNCATE once the drained pools go quiet.
// A pending backlog keeps QueueIdleForWAL false, so the quiet-period loop never fires here.
func kickBackpressureCheckpoint() {
	if !backpressureKick.CompareAndSwap(false, true) {
		return
	}
	go func() {
		defer backpressureKick.Store(false)
		deadline := time.Now().Add(2 * time.Minute)
		for time.Now().Before(deadline) {
			if InFlight() == 0 && liveWorkers() == 0 {
				db.TryQuietWALTruncate("wal_backpressure")
				return
			}
			time.Sleep(500 * time.Millisecond)
		}
	}()
}

func workerRangeErr(pool string, n, max int) error {
	return errs.NewCode(errs.CodeInvalidInput, fmt.Sprintf("%s must be %d–%d", pool, MinWorkers, max), "workers", n, "max", max)
}
