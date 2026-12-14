package main

import (
	"context"
	"encoding/json"
	"flag"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"strings"
	"time"

	"github.com/coma-toast/ast-context-cache/internal/engineclient"
	"github.com/coma-toast/ast-context-cache/internal/ngramopt"
)

func runOptimize(args []string, stdout, stderr io.Writer) int {
	if len(args) == 0 || args[0] == "--help" || args[0] == "-h" || args[0] == "help" {
		fmt.Fprintln(stdout, "Usage: dragonfly optimize <analyze|apply|prewarm|conventions> [repo] [flags]")
		return exitOK
	}
	sub := args[0]
	fs := flag.NewFlagSet("optimize "+sub, flag.ContinueOnError)
	fs.SetOutput(stderr)
	asJSON := fs.Bool("json", false, "output JSON")
	scope := fs.String("scope", "", "relative path prefix")
	testCmd := fs.String("test-cmd", "", "test command to gate apply")
	allowDirty := fs.Bool("allow-dirty", false, "allow apply on dirty git tree")
	dryRun := fs.Bool("dry-run", false, "preview apply without editing files")
	repoID := fs.String("repo-id", "", "Dragonfly Engine repo_id")
	model := fs.String("model", "", "Dragonfly Engine model name")
	engineURL := fs.String("engine-url", os.Getenv("DRAGONFLY_ENGINE_URL"), "Dragonfly Engine URL")
	engineKey := fs.String("engine-key", os.Getenv("DRAGONFLY_ENGINE_API_KEY"), "Dragonfly Engine API key")
	repo := "."
	var flagArgs []string
	for i := 1; i < len(args); i++ {
		if !strings.HasPrefix(args[i], "-") && repo == "." && (i == 1 || !strings.HasPrefix(args[i-1], "-")) {
			repo = args[i]
			continue
		}
		flagArgs = append(flagArgs, args[i])
	}
	if err := fs.Parse(flagArgs); err != nil {
		return exitError
	}
	if fs.NArg() > 0 && repo == "." {
		repo = fs.Arg(0)
	}
	absRepo, err := filepath.Abs(repo)
	if err != nil {
		fmt.Fprintln(stderr, "invalid repo path:", err)
		return exitError
	}

	var client *engineclient.Client
	if strings.TrimSpace(*engineURL) != "" {
		client = engineclient.New(engineclient.Config{
			Enabled: true,
			BaseURL: *engineURL,
			APIKey:  *engineKey,
		})
	}

	res, err := ngramopt.ExtractRepo(absRepo, ngramopt.ScanOptions{Scope: *scope})
	if err != nil {
		fmt.Fprintln(stderr, "extract failed:", err)
		return exitError
	}
	if sub == "prewarm" {
		var texts []string
		for i, f := range res.Files {
			if i >= 30 {
				break
			}
			if raw, rerr := os.ReadFile(f.AbsPath); rerr == nil {
				texts = append(texts, string(raw))
			}
		}
		ctx, cancel := context.WithTimeout(context.Background(), 15*time.Second)
		defer cancel()
		pw, perr := ngramopt.PrewarmRepo(ctx, client, absRepo, *repoID, *model, "", texts, "")
		if perr != nil {
			fmt.Fprintln(stderr, perr)
			return exitError
		}
		if *asJSON {
			_ = json.NewEncoder(stdout).Encode(pw)
			return exitOK
		}
		fmt.Fprintf(stdout, "Prewarmed (%s): +%d added, %d updated, %d total entries (preserved hits: %d)\n",
			pw.Mode, pw.Added, pw.Updated, pw.TotalEntries, pw.PreservedHits)
		return exitOK
	}

	tok, _ := ngramopt.NewTokenizer(ngramopt.TokenizerConfig{EngineClient: client, Model: *model})
	analytics := &ngramopt.AnalyticsContext{}
	if client != nil && client.Enabled() {
		ctx, cancel := context.WithTimeout(context.Background(), 2*time.Second)
		if st, serr := client.GetStats(ctx, *repoID); serr == nil && st.Connected {
			analytics.EngineStats = &st
		}
		cancel()
	}
	clusters := ngramopt.DetectClusters(*res, res.Config, tok, analytics)
	report := ngramopt.ScoreAndRank(clusters, *res, tok, analytics)

	switch sub {
	case "analyze":
		if *asJSON {
			_ = json.NewEncoder(stdout).Encode(report)
			return exitOK
		}
		fmt.Fprintf(stdout, "Repo: %s\nTokenizer: %s\nClusters: %d (suppressed: %d)\nTotal simulated saved decode steps: %d\n",
			report.RepoRoot, report.TokenizerMode, len(report.Clusters), report.SuppressedCount, report.TotalSavedSteps)
		for _, c := range report.Clusters {
			fmt.Fprintf(stdout, "  - %s (%s) -> %q: +%d steps (score %.2f, %d edits)\n",
				c.ID, c.Kind, c.CanonicalName, c.SimDelta.SavedDecodeSteps, c.Score, len(c.Edits))
		}
		return exitOK

	case "apply":
		cmd := *testCmd
		if cmd == "" {
			cmd = res.Config.TestCmd
		}
		applyRep, aerr := ngramopt.ApplyClusters(absRepo, report.Clusters, ngramopt.ApplyOptions{
			TestCmd:        cmd,
			TestTimeoutSec: res.Config.TestTimeoutSec,
			AllowDirty:     *allowDirty,
			DryRun:         *dryRun,
		})
		if aerr != nil {
			fmt.Fprintln(stderr, aerr)
			return exitError
		}
		if *asJSON {
			_ = json.NewEncoder(stdout).Encode(applyRep)
			return exitOK
		}
		fmt.Fprintf(stdout, "Applied %d clusters; net simulated saved steps: %d\n", len(applyRep.Results), applyRep.NetSavedSteps)
		return exitOK

	case "conventions":
		conv := ngramopt.GenerateConventions(report)
		if *asJSON {
			_ = json.NewEncoder(stdout).Encode(conv)
			return exitOK
		}
		fmt.Fprintln(stdout, conv.TomlSnippet)
		fmt.Fprintln(stdout, conv.AgentsSnippet)
		return exitOK

	default:
		fmt.Fprintf(stderr, "unknown optimize subcommand: %s\n", sub)
		return exitError
	}
}
