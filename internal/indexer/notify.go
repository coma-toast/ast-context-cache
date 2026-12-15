package indexer

import (
	"sync"

	"github.com/coma-toast/ast-context-cache/internal/cache"
	"github.com/coma-toast/ast-context-cache/internal/realtime"
)

var (
	commitHooksMu sync.RWMutex
	commitHooks   []func(projectPath string)
)

// RegisterCommitHook registers an optional callback invoked asynchronously after an index commit.
func RegisterCommitHook(fn func(projectPath string)) {
	if fn == nil {
		return
	}
	commitHooksMu.Lock()
	commitHooks = append(commitHooks, fn)
	commitHooksMu.Unlock()
}

// notifyIndexCommitted runs after every committed change to projectPath's index:
// cached search candidates for any scope containing it are dropped before anyone can
// be served rankings that predate the commit, then the dashboard is told.
func notifyIndexCommitted(projectPath string) {
	cache.Candidates.ClearProject(projectPath)
	realtime.Notify(realtime.IndexCommitted)

	commitHooksMu.RLock()
	hooks := append([]func(string){}, commitHooks...)
	commitHooksMu.RUnlock()
	for _, fn := range hooks {
		go fn(projectPath)
	}
}

// NotifyIndexCommittedForTest triggers notifyIndexCommitted from external package tests.
func NotifyIndexCommittedForTest(projectPath string) {
	notifyIndexCommitted(projectPath)
}
