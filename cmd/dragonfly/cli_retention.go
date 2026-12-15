package main

import (
	"encoding/json"
	"flag"
	"fmt"
	"io"
	"net/http"
	"net/url"
	"os/user"
	"path/filepath"
	"strings"
	"time"

	"github.com/coma-toast/dragonfly/internal/errs"
)

const (
	retentionPath       = "/api/retention"
	retentionSweepPath  = "/api/retention/sweep"
	cliRetentionTimeout = 2 * time.Minute
	cliSweepTimeout     = 10 * time.Minute
)

const retentionUsage = `usage:
  dragonfly retention get [--json] [<dir>]          show retention for one project, or for all of them
  dragonfly retention set [--actor NAME] <dir> <days|never|default>
                                                  set one project's (or space folder's) retention
  dragonfly retention sweep [--json]                dry run of the dormancy sweep: list what would go dormant

A dormant project loses only its index; its notes, memory and handoffs stay, and
its next tool call wakes it. Turning dormancy on is a per-instance setting in the
dashboard (Settings -> Dormant projects).`

// cliRetentionStatus mirrors retention.Status as the dashboard API returns it.
type cliRetentionStatus struct {
	ProjectPath       string     `json:"project_path"`
	Retention         string     `json:"retention"`
	Source            string     `json:"source"`
	SourcePath        string     `json:"source_path"`
	SetBy             string     `json:"set_by"`
	SetVia            string     `json:"set_via"`
	SetAt             *time.Time `json:"set_at"`
	LastActivity      *time.Time `json:"last_activity"`
	ActivityEstimated bool       `json:"last_activity_estimated"`
	DaysUntilDormant  *int       `json:"days_until_dormant"`
	Dormant           bool       `json:"dormant"`
	DormantSince      *time.Time `json:"dormant_since"`
	// Sweep candidates only.
	IdleDays int    `json:"idle_days"`
	Outcome  string `json:"outcome"`
	Reason   string `json:"reason"`
}

func (s cliRetentionStatus) line() string {
	var b strings.Builder
	fmt.Fprintf(&b, "%s  retention=%s source=%s", s.ProjectPath, retentionLabel(s.Retention), s.Source)
	if s.SourcePath != "" {
		fmt.Fprintf(&b, "(%s)", s.SourcePath)
	}
	if s.SetBy != "" {
		fmt.Fprintf(&b, " set_by=%s", s.SetBy)
		if s.SetVia != "" {
			fmt.Fprintf(&b, "/%s", s.SetVia)
		}
		if s.SetAt != nil {
			fmt.Fprintf(&b, "@%s", s.SetAt.Format("2006-01-02"))
		}
	}
	if s.LastActivity != nil {
		fmt.Fprintf(&b, " last_activity=%s", s.LastActivity.Format("2006-01-02"))
		if s.ActivityEstimated {
			b.WriteString("(estimated)")
		}
	} else {
		b.WriteString(" last_activity=unknown")
	}
	switch {
	case s.Dormant && s.DormantSince != nil:
		fmt.Fprintf(&b, "  dormant since %s", s.DormantSince.Format("2006-01-02"))
	case s.Dormant:
		b.WriteString("  dormant")
	case s.DaysUntilDormant != nil:
		fmt.Fprintf(&b, "  dormant in %dd", *s.DaysUntilDormant)
	}
	return b.String()
}

func retentionLabel(v string) string {
	if v == "never" || v == "" {
		return v
	}
	return v + "d"
}

// runRetention handles "dragonfly retention get|set|sweep" through the running
// server's dashboard API, like index and prune-projects.
func runRetention(args []string, stdout, stderr io.Writer) int {
	if len(args) == 0 {
		fmt.Fprintln(stderr, retentionUsage)
		return exitError
	}
	switch args[0] {
	case "get":
		return runRetentionGet(args[1:], stdout, stderr)
	case "set":
		return runRetentionSet(args[1:], stdout, stderr)
	case "sweep":
		return runRetentionSweep(args[1:], stdout, stderr)
	case "help", "-h", "--help":
		fmt.Fprintln(stdout, retentionUsage)
		return exitOK
	}
	fmt.Fprintln(stderr, retentionUsage)
	return exitError
}

func retentionFlags(name string, stderr io.Writer) (*flag.FlagSet, *bool) {
	fs := flag.NewFlagSet("retention "+name, flag.ContinueOnError)
	fs.SetOutput(stderr)
	fs.Usage = func() { fmt.Fprintln(stderr, retentionUsage) }
	return fs, fs.Bool("json", false, "print the server's JSON response")
}

func runRetentionGet(args []string, stdout, stderr io.Writer) int {
	fs, asJSON := retentionFlags("get", stderr)
	if err := fs.Parse(args); err != nil {
		return exitError
	}
	if fs.NArg() > 1 {
		fs.Usage()
		return exitError
	}
	if fs.NArg() == 1 {
		dir, err := filepath.Abs(fs.Arg(0))
		if err != nil {
			fmt.Fprintln(stderr, err)
			return exitError
		}
		var out struct {
			Project cliRetentionStatus `json:"project"`
		}
		raw, err := getDashboard(retentionPath+"?project_path="+url.QueryEscape(dir), cliRetentionTimeout, &out)
		if err != nil {
			fmt.Fprintln(stderr, err)
			return exitError
		}
		if *asJSON {
			fmt.Fprintln(stdout, strings.TrimSpace(string(raw)))
			return exitOK
		}
		fmt.Fprintln(stdout, out.Project.line())
		return exitOK
	}
	var out struct {
		Settings struct {
			Enabled   bool   `json:"enabled"`
			Default   string `json:"retention_default"`
			Pinned    string `json:"retention_pinned"`
			BaseClone string `json:"retention_base_clone"`
		} `json:"settings"`
		Projects []cliRetentionStatus `json:"projects"`
		Dormant  []cliRetentionStatus `json:"dormant"`
	}
	raw, err := getDashboard(retentionPath, cliRetentionTimeout, &out)
	if err != nil {
		fmt.Fprintln(stderr, err)
		return exitError
	}
	if *asJSON {
		fmt.Fprintln(stdout, strings.TrimSpace(string(raw)))
		return exitOK
	}
	state := "off (report only)"
	if out.Settings.Enabled {
		state = "on"
	}
	fmt.Fprintf(stdout, "dormancy: %s  defaults: unpinned=%s pinned=%s base clone=%s\n", state,
		retentionLabel(out.Settings.Default), retentionLabel(out.Settings.Pinned), retentionLabel(out.Settings.BaseClone))
	for _, p := range out.Projects {
		fmt.Fprintln(stdout, p.line())
	}
	for _, p := range out.Dormant {
		fmt.Fprintln(stdout, p.line())
	}
	fmt.Fprintf(stdout, "%d indexed, %d dormant\n", len(out.Projects), len(out.Dormant))
	return exitOK
}

func runRetentionSet(args []string, stdout, stderr io.Writer) int {
	fs, asJSON := retentionFlags("set", stderr)
	actor := fs.String("actor", "", "who is making the change (default: your user name)")
	if err := fs.Parse(args); err != nil {
		return exitError
	}
	if fs.NArg() != 2 {
		fs.Usage()
		return exitError
	}
	dir, err := filepath.Abs(fs.Arg(0))
	if err != nil {
		fmt.Fprintln(stderr, err)
		return exitError
	}
	who := strings.TrimSpace(*actor)
	if who == "" {
		if u, err := user.Current(); err == nil {
			who = u.Username
		}
	}
	var out struct {
		Project cliRetentionStatus `json:"project"`
	}
	raw, err := postDashboard(retentionPath, map[string]interface{}{
		"project_path": dir, "retention": fs.Arg(1), "actor": who, "via": "cli",
	}, cliRetentionTimeout, &out)
	if err != nil {
		fmt.Fprintln(stderr, err)
		return exitError
	}
	if *asJSON {
		fmt.Fprintln(stdout, strings.TrimSpace(string(raw)))
		return exitOK
	}
	fmt.Fprintln(stdout, out.Project.line())
	return exitOK
}

// runRetentionSweep is always a dry run: it lists what the sweep would make
// dormant and changes nothing, whatever the instance switch says.
func runRetentionSweep(args []string, stdout, stderr io.Writer) int {
	fs, asJSON := retentionFlags("sweep", stderr)
	if err := fs.Parse(args); err != nil {
		return exitError
	}
	if fs.NArg() != 0 {
		fs.Usage()
		return exitError
	}
	var out struct {
		Enabled    bool                 `json:"enabled"`
		Checked    int                  `json:"checked"`
		WouldGo    int                  `json:"would_go_dormant"`
		Skipped    int                  `json:"skipped"`
		Candidates []cliRetentionStatus `json:"candidates"`
	}
	raw, err := postDashboard(retentionSweepPath, map[string]interface{}{"dry_run": true}, cliSweepTimeout, &out)
	if err != nil {
		fmt.Fprintln(stderr, err)
		return exitError
	}
	if *asJSON {
		fmt.Fprintln(stdout, strings.TrimSpace(string(raw)))
		return exitOK
	}
	for _, c := range out.Candidates {
		line := fmt.Sprintf("%s  idle=%dd retention=%s source=%s  %s", c.ProjectPath, c.IdleDays, retentionLabel(c.Retention), c.Source, c.Outcome)
		if c.Reason != "" {
			line += " (" + c.Reason + ")"
		}
		fmt.Fprintln(stdout, line)
	}
	state := "off: the scheduled sweep only reports"
	if out.Enabled {
		state = "on: the scheduled sweep will make these dormant"
	}
	fmt.Fprintf(stdout, "dry run: checked %d project(s), %d would go dormant, %d kept (dormancy is %s)\n", out.Checked, out.WouldGo, out.Skipped, state)
	return exitOK
}

// getDashboard GETs a dashboard API path, decodes the response into out, and
// returns the raw response.
func getDashboard(path string, timeout time.Duration, out interface{}) ([]byte, error) {
	target := dashboardURL() + path
	client := &http.Client{Timeout: timeout}
	resp, err := client.Get(target)
	if err != nil {
		return nil, errs.WrapMessage("dragonfly server not reachable; start it first", err, "url", target)
	}
	defer resp.Body.Close()
	raw, err := io.ReadAll(resp.Body)
	if err != nil {
		return nil, errs.WrapMessage("failed to read response", err, "url", target)
	}
	if resp.StatusCode != http.StatusOK {
		var e struct {
			Error string `json:"error"`
		}
		json.Unmarshal(raw, &e)
		return raw, errs.New("server returned an error", "url", target, "status", resp.StatusCode, "error", e.Error)
	}
	if err := json.Unmarshal(raw, out); err != nil {
		return raw, errs.WrapMessage("failed to decode response", err, "url", target)
	}
	return raw, nil
}
