package ngramopt

import (
	"context"
	"fmt"
	"os"
	"path/filepath"
	"strings"

	"github.com/coma-toast/ast-context-cache/internal/engineclient"
)

const (
	tomlBlockBegin   = "# dragonfly:ngram-conventions:begin"
	tomlBlockEnd     = "# dragonfly:ngram-conventions:end"
	agentsBlockBegin = "<!-- dragonfly:ngram-conventions:begin -->"
	agentsBlockEnd   = "<!-- dragonfly:ngram-conventions:end -->"
)

// ConvertOptions configures end-to-end codebase optimization / conversion.
type ConvertOptions struct {
	Scope            string
	ClusterIDs       []string
	TestCmd          string
	TestTimeoutSec   int
	AllowDirty       bool
	Write            bool
	IncludeExported  bool
	WriteConventions bool
	WriteAgents      bool
	Prewarm          bool
	EngineClient     *engineclient.Client
	RepoID           string
	Model            string
	VocabKey         string
	SnapshotDir      string
	HotFiles         map[string]float64
	Analytics        *AnalyticsContext
}

// ConvertReport captures the full dry-run or test-gated conversion outcome.
type ConvertReport struct {
	OptReport   OptReport         `json:"opt_report"`
	Diff        DiffPreview       `json:"diff"`
	ApplyReport *ApplyReport      `json:"apply_report,omitempty"`
	Conventions ConventionsOutput `json:"conventions"`
	Prewarm     *PrewarmResult    `json:"prewarm,omitempty"`
	Applied     bool              `json:"applied"`
	Error       string            `json:"error,omitempty"`
}

// ConvertRepo analyzes, simulates, previews diffs, optionally applies test-gated
// conversions across clusters, optionally writes `.ngram-opt.toml` / `AGENTS.md`,
// and optionally prewarms Dragonfly Engine.
func ConvertRepo(ctx context.Context, repoRoot string, opts ConvertOptions) (ConvertReport, error) {
	var out ConvertReport
	res, err := ExtractRepo(repoRoot, ScanOptions{
		Scope:           opts.Scope,
		HotFiles:        opts.HotFiles,
		IncludeExported: opts.IncludeExported,
	})
	if err != nil {
		return out, err
	}
	if opts.IncludeExported {
		res.Config.AllowPublicRenames = true
	}

	tok, _ := NewTokenizer(TokenizerConfig{
		EngineClient: opts.EngineClient,
		Model:        opts.Model,
	})
	analytics := opts.Analytics
	if analytics == nil {
		analytics = &AnalyticsContext{HotFiles: opts.HotFiles}
	}
	if opts.EngineClient != nil && opts.EngineClient.Enabled() && analytics.EngineStats == nil {
		if st, serr := opts.EngineClient.GetStats(ctx, opts.RepoID); serr == nil && st.Connected {
			analytics.EngineStats = &st
		}
	}

	clusters := DetectClusters(*res, res.Config, tok, analytics)
	report := ScoreAndRank(clusters, *res, tok, analytics)
	selected := filterSelectedClusters(report.Clusters, opts.ClusterIDs)

	diffPrev, derr := PreviewDiff(repoRoot, selected)
	if derr != nil {
		return out, derr
	}
	out.OptReport = report
	out.Diff = diffPrev

	cmd := strings.TrimSpace(opts.TestCmd)
	if cmd == "" {
		cmd = strings.TrimSpace(res.Config.TestCmd)
	}
	timeoutSec := opts.TestTimeoutSec
	if timeoutSec <= 0 {
		timeoutSec = res.Config.TestTimeoutSec
	}

	applyRep, aerr := ApplyClusters(repoRoot, selected, ApplyOptions{
		TestCmd:        cmd,
		TestTimeoutSec: timeoutSec,
		AllowDirty:     opts.AllowDirty,
		DryRun:         !opts.Write,
	})
	out.ApplyReport = &applyRep
	if aerr != nil {
		out.Error = aerr.Error()
		out.Conventions = GenerateConventions(report)
		return out, aerr
	}
	out.Applied = opts.Write

	conv, werr := WriteConventions(repoRoot, report, opts.WriteConventions, opts.WriteAgents)
	out.Conventions = conv
	if werr != nil {
		return out, werr
	}

	if opts.Prewarm {
		var texts []string
		for i, f := range res.Files {
			if i >= 60 {
				break
			}
			if raw, rerr := os.ReadFile(f.AbsPath); rerr == nil {
				texts = append(texts, string(raw))
			}
		}
		pw, perr := PrewarmRepo(ctx, opts.EngineClient, repoRoot, opts.RepoID, opts.Model, opts.VocabKey, texts, opts.SnapshotDir)
		if perr != nil {
			return out, perr
		}
		out.Prewarm = &pw
	}

	return out, nil
}

func filterSelectedClusters(all []CandidateCluster, ids []string) []CandidateCluster {
	if len(ids) == 0 {
		return all
	}
	allow := make(map[string]bool, len(ids))
	for _, id := range ids {
		if trimmed := strings.TrimSpace(id); trimmed != "" {
			allow[trimmed] = true
		}
	}
	var out []CandidateCluster
	for _, c := range all {
		if allow[c.ID] {
			out = append(out, c)
		}
	}
	return out
}

// WriteConventions generates N-gram coding conventions and optionally persists them
// idempotently to `<repoRoot>/.ngram-opt.toml` and `<repoRoot>/AGENTS.md`.
func WriteConventions(repoRoot string, report OptReport, writeToml, writeAgents bool) (ConventionsOutput, error) {
	conv := GenerateConventions(report)
	tomlPath := filepath.Join(repoRoot, ".ngram-opt.toml")
	agentsPath := filepath.Join(repoRoot, "AGENTS.md")
	conv.ConventionsPath = tomlPath
	conv.AgentsPath = agentsPath

	if writeToml {
		block := fmt.Sprintf("%s\n%s\n%s", tomlBlockBegin, strings.TrimSpace(conv.TomlSnippet), tomlBlockEnd)
		updated, err := upsertTomlBlock(tomlPath, block)
		if err != nil {
			return conv, err
		}
		if err := os.WriteFile(tomlPath, []byte(updated), 0o644); err != nil {
			return conv, err
		}
		conv.WroteConventions = true
	}

	if writeAgents {
		block := fmt.Sprintf("%s\n%s\n%s", agentsBlockBegin, strings.TrimSpace(conv.AgentsSnippet), agentsBlockEnd)
		updated, err := upsertMarkdownBlock(agentsPath, block)
		if err != nil {
			return conv, err
		}
		if err := os.WriteFile(agentsPath, []byte(updated), 0o644); err != nil {
			return conv, err
		}
		conv.WroteAgents = true
	}

	return conv, nil
}

func upsertMarkedBlock(existing, beginMarker, endMarker, block string) (string, bool) {
	sIdx := strings.Index(existing, beginMarker)
	eIdx := strings.Index(existing, endMarker)
	if sIdx >= 0 && eIdx > sIdx {
		endAfter := eIdx + len(endMarker)
		next := existing[:sIdx] + block + existing[endAfter:]
		return strings.TrimRight(next, "\n") + "\n", true
	}
	return "", false
}

func upsertTomlBlock(path, block string) (string, error) {
	raw, err := os.ReadFile(path)
	if err != nil {
		if os.IsNotExist(err) {
			return block + "\n", nil
		}
		return "", err
	}
	existing := string(raw)
	if next, ok := upsertMarkedBlock(existing, tomlBlockBegin, tomlBlockEnd, block); ok {
		return next, nil
	}
	// Preserve existing top-level keys (test_cmd, allow_public_renames, ignore) before [canonical]/[synonyms] tables.
	var topLevel []string
	var rest []string
	lines := strings.Split(strings.TrimRight(existing, "\n"), "\n")
	inGeneratedTables := false
	for _, line := range lines {
		trimmed := strings.TrimSpace(line)
		if trimmed == "[canonical]" || trimmed == "[synonyms]" {
			inGeneratedTables = true
			continue
		}
		if strings.HasPrefix(trimmed, "[") && strings.HasSuffix(trimmed, "]") {
			inGeneratedTables = false
			rest = append(rest, line)
			continue
		}
		if inGeneratedTables {
			continue
		}
		if len(rest) == 0 && !strings.HasPrefix(trimmed, "[") {
			topLevel = append(topLevel, line)
		} else {
			rest = append(rest, line)
		}
	}
	var out []string
	if len(topLevel) > 0 {
		out = append(out, strings.TrimRight(strings.Join(topLevel, "\n"), "\n"))
	}
	if len(rest) > 0 {
		out = append(out, strings.TrimRight(strings.Join(rest, "\n"), "\n"))
	}
	out = append(out, block)
	return strings.TrimSpace(strings.Join(out, "\n\n")) + "\n", nil
}

func upsertMarkdownBlock(path, block string) (string, error) {
	raw, err := os.ReadFile(path)
	if err != nil {
		if os.IsNotExist(err) {
			return "# Agent Instructions\n\n" + block + "\n", nil
		}
		return "", err
	}
	existing := string(raw)
	if next, ok := upsertMarkedBlock(existing, agentsBlockBegin, agentsBlockEnd, block); ok {
		return next, nil
	}
	trimmed := strings.TrimRight(existing, "\n")
	if trimmed == "" {
		return block + "\n", nil
	}
	return trimmed + "\n\n" + block + "\n", nil
}
