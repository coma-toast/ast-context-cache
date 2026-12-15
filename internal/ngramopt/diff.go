package ngramopt

import (
	"fmt"
	"os"
	"path/filepath"
	"sort"
	"strings"
)

// FileDiff summarizes unified-diff output for one file.
type FileDiff struct {
	File    string `json:"file"`
	Edits   int    `json:"edits"`
	Diff    string `json:"diff"`
	Added   int    `json:"added"`
	Removed int    `json:"removed"`
}

// DiffPreview holds dry-run patch previews across all selected clusters.
type DiffPreview struct {
	RepoRoot        string     `json:"repo_root"`
	ClusterCount    int        `json:"cluster_count"`
	EditCount       int        `json:"edit_count"`
	Added           int        `json:"added"`
	Removed         int        `json:"removed"`
	TotalSavedSteps int        `json:"total_saved_steps"`
	Files           []FileDiff `json:"files"`
	UnifiedDiff     string     `json:"unified_diff"`
}

// PreviewDiff computes an in-memory unified diff across all edits in clusters
// without modifying any files on disk.
func PreviewDiff(repoRoot string, clusters []CandidateCluster) (DiffPreview, error) {
	preview := DiffPreview{RepoRoot: repoRoot}
	byFile := map[string][]ByteEdit{}
	for _, c := range clusters {
		if len(c.Edits) == 0 {
			continue
		}
		preview.ClusterCount++
		preview.TotalSavedSteps += c.SimDelta.SavedDecodeSteps
		for _, ed := range c.Edits {
			byFile[ed.File] = append(byFile[ed.File], ed)
		}
	}

	files := make([]string, 0, len(byFile))
	for f := range byFile {
		files = append(files, f)
	}
	sort.Strings(files)

	var allDiffs strings.Builder
	for _, rel := range files {
		abs := filepath.Join(repoRoot, rel)
		origBytes, err := os.ReadFile(abs)
		if err != nil {
			return preview, err
		}
		eds := dedupeNonOverlappingEdits(byFile[rel])
		if len(eds) == 0 {
			continue
		}
		patchedBytes, err := ApplyEditsToBytes(origBytes, eds)
		if err != nil {
			return preview, err
		}
		origStr := string(origBytes)
		patchedStr := string(patchedBytes)
		if origStr == patchedStr {
			continue
		}
		diffText, added, removed := buildUnifiedDiff(rel, origStr, patchedStr, 3)
		if diffText == "" {
			continue
		}
		preview.EditCount += len(eds)
		preview.Added += added
		preview.Removed += removed
		preview.Files = append(preview.Files, FileDiff{
			File:    rel,
			Edits:   len(eds),
			Diff:    diffText,
			Added:   added,
			Removed: removed,
		})
		allDiffs.WriteString(diffText)
	}
	preview.UnifiedDiff = allDiffs.String()
	return preview, nil
}

type diffOp struct {
	kind byte // ' ', '-', '+'
	text string
	oldN int
	newN int
}

func buildUnifiedDiff(relPath, before, after string, context int) (string, int, int) {
	a := splitLinesPreserve(before)
	b := splitLinesPreserve(after)
	ops := diffLineOps(a, b)

	type span struct{ start, end int }
	var hunks []span
	for i, op := range ops {
		if op.kind == ' ' {
			continue
		}
		s := max(0, i-context)
		e := min(len(ops), i+context+1)
		if len(hunks) > 0 && s <= hunks[len(hunks)-1].end {
			hunks[len(hunks)-1].end = e
		} else {
			hunks = append(hunks, span{start: s, end: e})
		}
	}
	if len(hunks) == 0 {
		return "", 0, 0
	}

	var out strings.Builder
	fmt.Fprintf(&out, "--- a/%s\n+++ b/%s\n", relPath, relPath)
	addedTotal, removedTotal := 0, 0
	for _, h := range hunks {
		slice := ops[h.start:h.end]
		oldStart, newStart := 1, 1
		if len(slice) > 0 {
			oldStart = slice[0].oldN
			newStart = slice[0].newN
		}
		oldCount, newCount := 0, 0
		for _, op := range slice {
			switch op.kind {
			case ' ':
				oldCount++
				newCount++
			case '-':
				oldCount++
				removedTotal++
			case '+':
				newCount++
				addedTotal++
			}
		}
		fmt.Fprintf(&out, "@@ -%d,%d +%d,%d @@\n", oldStart, oldCount, newStart, newCount)
		for _, op := range slice {
			fmt.Fprintf(&out, "%c%s\n", op.kind, op.text)
		}
	}
	return out.String(), addedTotal, removedTotal
}

func splitLinesPreserve(s string) []string {
	if s == "" {
		return nil
	}
	lines := strings.Split(s, "\n")
	if len(lines) > 0 && lines[len(lines)-1] == "" {
		lines = lines[:len(lines)-1]
	}
	return lines
}

func diffLineOps(a, b []string) []diffOp {
	// Fast common prefix/suffix trim before LCS DP so large files stay O(changed^2).
	prefix := 0
	for prefix < len(a) && prefix < len(b) && a[prefix] == b[prefix] {
		prefix++
	}
	suffix := 0
	for suffix < len(a)-prefix && suffix < len(b)-prefix && a[len(a)-1-suffix] == b[len(b)-1-suffix] {
		suffix++
	}

	var ops []diffOp
	for i := 0; i < prefix; i++ {
		ops = append(ops, diffOp{kind: ' ', text: a[i], oldN: i + 1, newN: i + 1})
	}

	am := a[prefix : len(a)-suffix]
	bm := b[prefix : len(b)-suffix]
	m, n := len(am), len(bm)
	dp := make([][]int, m+1)
	for i := range dp {
		dp[i] = make([]int, n+1)
	}
	for i := m - 1; i >= 0; i-- {
		for j := n - 1; j >= 0; j-- {
			if am[i] == bm[j] {
				dp[i][j] = dp[i+1][j+1] + 1
			} else if dp[i+1][j] >= dp[i][j+1] {
				dp[i][j] = dp[i+1][j]
			} else {
				dp[i][j] = dp[i][j+1]
			}
		}
	}

	i, j := 0, 0
	oldLine, newLine := prefix+1, prefix+1
	for i < m && j < n {
		if am[i] == bm[j] {
			ops = append(ops, diffOp{kind: ' ', text: am[i], oldN: oldLine, newN: newLine})
			i++
			j++
			oldLine++
			newLine++
		} else if dp[i+1][j] >= dp[i][j+1] {
			ops = append(ops, diffOp{kind: '-', text: am[i], oldN: oldLine, newN: newLine})
			i++
			oldLine++
		} else {
			ops = append(ops, diffOp{kind: '+', text: bm[j], oldN: oldLine, newN: newLine})
			j++
			newLine++
		}
	}
	for i < m {
		ops = append(ops, diffOp{kind: '-', text: am[i], oldN: oldLine, newN: newLine})
		i++
		oldLine++
	}
	for j < n {
		ops = append(ops, diffOp{kind: '+', text: bm[j], oldN: oldLine, newN: newLine})
		j++
		newLine++
	}

	for k := 0; k < suffix; k++ {
		ai := len(a) - suffix + k
		bi := len(b) - suffix + k
		ops = append(ops, diffOp{kind: ' ', text: a[ai], oldN: ai + 1, newN: bi + 1})
	}
	return ops
}
