package ngramopt

import (
	"context"
	"fmt"
	"os"
	"os/exec"
	"os/signal"
	"path/filepath"
	"strings"
	"syscall"
	"time"
)

// ApplyOptions configures test-gated cluster application and rollback.
type ApplyOptions struct {
	TestCmd        string
	TestTimeoutSec int
	AllowDirty     bool
	DryRun         bool
}

// ClusterApplyResult records the outcome of applying one CandidateCluster.
type ClusterApplyResult struct {
	ClusterID        string `json:"cluster_id"`
	CanonicalName    string `json:"canonical_name"`
	Status           string `json:"status"` // "kept", "reverted", "dry_run", "skipped"
	SavedDecodeSteps int    `json:"saved_decode_steps"`
	Error            string `json:"error,omitempty"`
}

// ApplyReport summarizes a test-gated apply run across all ranked clusters.
type ApplyReport struct {
	RepoRoot      string               `json:"repo_root"`
	Results       []ClusterApplyResult `json:"results"`
	NetSavedSteps int                  `json:"net_saved_steps"`
	DryRun        bool                 `json:"dry_run"`
}

func isGitDirty(repoRoot string) (bool, error) {
	cmd := exec.Command("git", "status", "--porcelain")
	cmd.Dir = repoRoot
	out, err := cmd.Output()
	if err != nil {
		return false, nil // not a git repo; allow apply
	}
	return strings.TrimSpace(string(out)) != "", nil
}

type appliedEditShift struct {
	start int
	end   int
	delta int
}

func adjustEditsForPriorBatches(edits []ByteEdit, prior [][]appliedEditShift) ([]ByteEdit, error) {
	if len(prior) == 0 {
		return edits, nil
	}
	out := make([]ByteEdit, len(edits))
	for i, ed := range edits {
		s, e := ed.StartByte, ed.EndByte
		for _, batch := range prior {
			var shiftS, shiftE int
			for _, pe := range batch {
				if pe.end <= s {
					shiftS += pe.delta
				} else if pe.start < e {
					return nil, fmt.Errorf("edit overlap in %s at [%d:%d]", ed.File, s, e)
				}
				if pe.end <= e {
					shiftE += pe.delta
				}
			}
			s += shiftS
			e += shiftE
		}
		ed.StartByte = s
		ed.EndByte = e
		out[i] = ed
	}
	return out, nil
}

// ApplyClusters applies each CandidateCluster sequentially, runs opts.TestCmd,
// and reverts to the in-memory pre-cluster snapshot on test failure or SIGINT/SIGTERM.
func ApplyClusters(repoRoot string, clusters []CandidateCluster, opts ApplyOptions) (ApplyReport, error) {
	rep := ApplyReport{RepoRoot: repoRoot, DryRun: opts.DryRun}
	if !opts.DryRun && !opts.AllowDirty {
		dirty, err := isGitDirty(repoRoot)
		if err == nil && dirty {
			return rep, fmt.Errorf("git working tree is dirty; commit/stash changes, use an isolated wtg workspace, or pass --allow-dirty")
		}
	}
	timeout := time.Duration(opts.TestTimeoutSec) * time.Second
	if timeout <= 0 {
		timeout = 60 * time.Second
	}

	appliedBatchesByFile := map[string][][]appliedEditShift{}

	for _, c := range clusters {
		if len(c.Edits) == 0 {
			rep.Results = append(rep.Results, ClusterApplyResult{
				ClusterID:     c.ID,
				CanonicalName: c.CanonicalName,
				Status:        "skipped",
			})
			continue
		}
		if opts.DryRun {
			rep.Results = append(rep.Results, ClusterApplyResult{
				ClusterID:        c.ID,
				CanonicalName:    c.CanonicalName,
				Status:           "dry_run",
				SavedDecodeSteps: c.SimDelta.SavedDecodeSteps,
			})
			rep.NetSavedSteps += c.SimDelta.SavedDecodeSteps
			continue
		}

		byFile := map[string][]ByteEdit{}
		for _, ed := range c.Edits {
			byFile[ed.File] = append(byFile[ed.File], ed)
		}

		snapshots := make(map[string][]byte, len(byFile))
		modes := make(map[string]os.FileMode, len(byFile))
		restore := func() {
			for abs, orig := range snapshots {
				mode := modes[abs]
				if mode == 0 {
					mode = 0o644
				}
				_ = os.WriteFile(abs, orig, mode)
			}
		}

		sigCh := make(chan os.Signal, 1)
		signal.Notify(sigCh, os.Interrupt, syscall.SIGTERM)
		interrupted := false
		doneWatch := make(chan struct{})
		go func() {
			select {
			case <-sigCh:
				interrupted = true
				restore()
			case <-doneWatch:
			}
		}()

		batchShiftsByFile := map[string][]appliedEditShift{}
		applyErr := func() error {
			for rel, eds := range byFile {
				shifted, serr := adjustEditsForPriorBatches(eds, appliedBatchesByFile[rel])
				if serr != nil {
					return serr
				}
				abs := filepath.Join(repoRoot, rel)
				info, err := os.Stat(abs)
				if err != nil {
					return err
				}
				orig, err := os.ReadFile(abs)
				if err != nil {
					return err
				}
				snapshots[abs] = orig
				modes[abs] = info.Mode().Perm()

				next, err := ApplyEditsToBytes(orig, shifted)
				if err != nil {
					return err
				}
				if err := os.WriteFile(abs, next, modes[abs]); err != nil {
					return err
				}
				shifts := make([]appliedEditShift, len(shifted))
				for i, ed := range shifted {
					shifts[i] = appliedEditShift{
						start: ed.StartByte,
						end:   ed.EndByte,
						delta: len(ed.NewText) - (ed.EndByte - ed.StartByte),
					}
				}
				batchShiftsByFile[rel] = shifts
			}
			return nil
		}()

		if applyErr != nil || interrupted {
			restore()
			close(doneWatch)
			signal.Stop(sigCh)
			errMsg := ""
			if applyErr != nil {
				errMsg = applyErr.Error()
			} else {
				errMsg = "interrupted by signal"
			}
			rep.Results = append(rep.Results, ClusterApplyResult{
				ClusterID:     c.ID,
				CanonicalName: c.CanonicalName,
				Status:        "reverted",
				Error:         errMsg,
			})
			continue
		}

		testErr := runTestCommand(repoRoot, opts.TestCmd, timeout)
		close(doneWatch)
		signal.Stop(sigCh)

		if testErr != nil || interrupted {
			restore()
			errMsg := "interrupted by signal"
			if testErr != nil {
				errMsg = testErr.Error()
			}
			rep.Results = append(rep.Results, ClusterApplyResult{
				ClusterID:     c.ID,
				CanonicalName: c.CanonicalName,
				Status:        "reverted",
				Error:         errMsg,
			})
			continue
		}

		for rel, shifts := range batchShiftsByFile {
			appliedBatchesByFile[rel] = append(appliedBatchesByFile[rel], shifts)
		}
		rep.NetSavedSteps += c.SimDelta.SavedDecodeSteps
		rep.Results = append(rep.Results, ClusterApplyResult{
			ClusterID:        c.ID,
			CanonicalName:    c.CanonicalName,
			Status:           "kept",
			SavedDecodeSteps: c.SimDelta.SavedDecodeSteps,
		})
	}
	return rep, nil
}

func runTestCommand(repoRoot, testCmd string, timeout time.Duration) error {
	if strings.TrimSpace(testCmd) == "" {
		return nil
	}
	ctx, cancel := context.WithTimeout(context.Background(), timeout)
	defer cancel()
	cmd := exec.CommandContext(ctx, "sh", "-c", testCmd)
	cmd.Dir = repoRoot
	out, err := cmd.CombinedOutput()
	if err != nil {
		return fmt.Errorf("test_cmd failed (%v): %s", err, strings.TrimSpace(string(out)))
	}
	return nil
}
