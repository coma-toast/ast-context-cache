package handoff

import (
	"github.com/coma-toast/ast-context-cache/internal/db"
	"github.com/coma-toast/ast-context-cache/internal/errs"
)

const (
	// treeDetailEntryLimit bounds the scratchpad entries a TreeDetail call returns (newest kept).
	treeDetailEntryLimit = 200

	selectHandoffBriefQuery = `SELECT ref, COALESCE(label, ''), COALESCE(brief, '') FROM handoffs WHERE tree_id = ? ORDER BY created_at, ref`
	selectDetailEntryQuery  = `SELECT ` + entryColumns + ` FROM scratchpad_entries WHERE tree_id = ? ORDER BY id DESC LIMIT ?`
	countDetailEntryQuery   = `SELECT COUNT(*) FROM scratchpad_entries WHERE tree_id = ?`
)

// HandoffBrief is one handoff's brief, as its parent wrote it.
type HandoffBrief struct {
	Ref   HandoffRef `json:"handoff"`
	Label string     `json:"label,omitempty"`
	Brief string     `json:"brief"`
}

// TreeDetail is what the dashboard's tree drawer adds to a TreeView: every handoff's brief, the
// scratchpad (newest first, retracted entries included and flagged), and the active claims with
// who holds each and why.
type TreeDetail struct {
	TreeID       TreeID            `json:"tree_id"`
	Briefs       []HandoffBrief    `json:"briefs"`
	Entries      []ScratchpadEntry `json:"entries"`
	EntriesTotal int               `json:"entries_total"`
	Claims       []ClaimView       `json:"claims"`
}

// ReadTreeDetail reads one tree's detail straight from context.db. Like TreeViews it doesn't
// touch the tree: looking at it on the dashboard doesn't extend its TTL.
func ReadTreeDetail(tree TreeID) (*TreeDetail, error) {
	conn := db.ContextDB
	if conn == nil {
		return nil, errNoContextDB
	}
	var one int
	if err := conn.QueryRow(selectTreeExistsQuery, string(tree)).Scan(&one); err != nil {
		return nil, errs.NewCode(CodeHandoffNotFound, "handoff tree not found", "tree", string(tree))
	}
	out := &TreeDetail{TreeID: tree, Briefs: []HandoffBrief{}, Entries: []ScratchpadEntry{}, Claims: []ClaimView{}}
	rows, err := conn.Query(selectHandoffBriefQuery, string(tree))
	if err != nil {
		return nil, errs.WrapMessage("failed to list handoff briefs", err, "tree", string(tree))
	}
	for rows.Next() {
		var b HandoffBrief
		if err := rows.Scan(&b.Ref, &b.Label, &b.Brief); err != nil {
			rows.Close()
			return nil, errs.WrapMessage("failed to read handoff brief", err, "tree", string(tree))
		}
		out.Briefs = append(out.Briefs, b)
	}
	rows.Close()
	if err := rows.Err(); err != nil {
		return nil, errs.WrapMessage("failed to list handoff briefs", err, "tree", string(tree))
	}
	rows, err = conn.Query(selectDetailEntryQuery, string(tree), treeDetailEntryLimit)
	if err != nil {
		return nil, errs.WrapMessage("failed to list scratchpad entries", err, "tree", string(tree))
	}
	entries, err := scanEntries(rows)
	if err != nil {
		return nil, errs.WrapMessage("failed to read scratchpad entries", err, "tree", string(tree))
	}
	if entries != nil {
		out.Entries = entries
	}
	if err := conn.QueryRow(countDetailEntryQuery, string(tree)).Scan(&out.EntriesTotal); err != nil {
		return nil, errs.WrapMessage("failed to count scratchpad entries", err, "tree", string(tree))
	}
	claims, err := claimViews(conn, tree)
	if err != nil {
		return nil, err
	}
	if claims != nil {
		out.Claims = claims
	}
	return out, nil
}
