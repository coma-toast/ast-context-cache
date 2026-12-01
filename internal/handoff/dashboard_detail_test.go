package handoff

import (
	"testing"
	"time"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/coma-toast/ast-context-cache/internal/db/dbtest"
	"github.com/coma-toast/ast-context-cache/internal/errs"
)

func TestReadTreeDetail(t *testing.T) {
	dbtest.Init(t)
	now := time.Date(2026, 12, 1, 12, 0, 0, 0, time.UTC)
	setClock(t, now)
	tt := seedTree(t, "root", 2, now.Add(-time.Hour))
	other := seedTree(t, "other-root", 1, now.Add(-time.Hour))
	c1, c2 := tt.children[0], tt.children[1]
	exec(t, `UPDATE handoff_children SET label = 'trace toasts' WHERE child_session_id = ?`, c2)
	exec(t, `INSERT INTO handoff_claims (tree_id, key, holder_session_id, reason) VALUES (?, 'b.go', ?, 'editing load()')`, tt.tree, c2)
	exec(t, `INSERT INTO handoff_claim_queue (tree_id, key, session_id, reason) VALUES (?, 'b.go', ?, 'needs the type')`, tt.tree, c1)
	exec(t, `INSERT INTO scratchpad_entries (tree_id, author_session_id, type, text, retracted_at) VALUES (?, ?, 'dead_end', 'no timer here', ?)`, tt.tree, c1, sqlTime(now))
	lastAccess := count(t, `SELECT COUNT(*) FROM handoff_trees WHERE tree_id = ? AND last_access_at = ?`, tt.tree, sqlTime(now.Add(-time.Hour)))

	d, err := ReadTreeDetail(tt.tree)
	require.NoError(t, err)
	assert.Equal(t, tt.tree, d.TreeID)
	require.Len(t, d.Briefs, 1)
	assert.Equal(t, HandoffBrief{Ref: tt.ref, Brief: "do it"}, d.Briefs[0])

	require.Len(t, d.Entries, 3, "only this tree's entries")
	assert.Equal(t, 3, d.EntriesTotal)
	assert.Equal(t, "no timer here", d.Entries[0].Text, "newest first")
	assert.True(t, d.Entries[0].Retracted, "retracted entries are kept and flagged")
	assert.Equal(t, EntryTypeFinding, d.Entries[1].Type)

	require.Len(t, d.Claims, 2)
	byKey := map[string]ClaimView{}
	for _, c := range d.Claims {
		byKey[c.Key] = c
	}
	b := byKey["b.go"]
	assert.Equal(t, c2, b.Holder)
	assert.Equal(t, "trace toasts", b.HolderLabel)
	assert.Equal(t, "editing load()", b.Reason)
	require.Len(t, b.Queue, 1)
	assert.Equal(t, QueuedClaim{SessionID: c1, Reason: "needs the type", EnqueuedAt: b.Queue[0].EnqueuedAt, Position: 1}, b.Queue[0])
	assert.Equal(t, SessionID("root"), byKey["a.go"].Holder)

	assert.Equal(t, lastAccess, count(t, `SELECT COUNT(*) FROM handoff_trees WHERE tree_id = ? AND last_access_at = ?`, tt.tree, sqlTime(now.Add(-time.Hour))),
		"reading the detail doesn't extend the tree's TTL")
	assert.NotEqual(t, other.tree, d.TreeID)
}

func TestReadTreeDetailUnknownTree(t *testing.T) {
	dbtest.Init(t)
	tree, err := NewTreeID()
	require.NoError(t, err)
	_, err = ReadTreeDetail(tree)
	require.Error(t, err)
	assert.True(t, errs.HasCode(err, CodeHandoffNotFound))
}
