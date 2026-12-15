package ngramopt

import (
	"context"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestExpandedDetectorsNamingSignatureIdiomAndCallSites(t *testing.T) {
	repo := t.TempDir()
	cacheDir := t.TempDir()

	// Multiple local naming drift variants (userID vs userId), signature verb drift
	// (fetchOrder, loadSession, getProfile), and boilerplate formatting drift.
	src := `package svc

import "errors"

func ExportedHandler(userID string) string {
	return getProfile(userID)
}

func getProfile(userID string) string {
	if userID == "" {
		return ""
	}
	return userID
}

func fetchOrder(userID string) (string, error) {
	if userID == "" {
		return "", errors.New("empty")
	}
	return userID, nil
}

func loadSession(userId string) (string, error) {
	if userId == "" {
		return "", errors.New("empty")
	}
	return userId, nil
}

func runAll() (string, error) {
	a, err := fetchOrder("u1")
	if err != nil {
		return "", err
	}
	b, err := loadSession("u2")
	if err!=nil{
		return "", err
	}
	return a + b, nil
}
`
	require.NoError(t, os.WriteFile(filepath.Join(repo, "svc.go"), []byte(src), 0o644))

	res, err := ExtractRepo(repo, ScanOptions{CacheDir: cacheDir})
	require.NoError(t, err)

	tok, err := NewTokenizer(TokenizerConfig{Mode: "offline"})
	require.NoError(t, err)
	clusters := DetectClusters(*res, res.Config, tok, nil)

	byKind := map[ClusterKind]CandidateCluster{}
	for _, c := range clusters {
		if _, ok := byKind[c.Kind]; !ok {
			byKind[c.Kind] = c
		}
	}
	naming, ok := byKind[ClusterNamingDrift]
	require.True(t, ok, "expected naming_drift cluster")
	assert.Equal(t, "userID", naming.CanonicalName)
	assert.NotEmpty(t, naming.Edits)

	sig, ok := byKind[ClusterSignatureDrift]
	require.True(t, ok, "expected signature_drift cluster")
	assert.NotEmpty(t, sig.Edits)
	assert.False(t, sig.IncludesExported)

	// Exported handler name must remain untouched unless IncludeExported=true.
	for _, c := range clusters {
		for _, ed := range c.Edits {
			assert.NotEqual(t, "ExportedHandler", ed.OldText)
		}
	}

	idiom, ok := byKind[ClusterBoilerplateIdiom]
	require.True(t, ok, "expected boilerplate_idiom cluster")
	assert.NotEmpty(t, idiom.Edits)

	// ScoreAndRank should keep positive clusters and PreviewDiff should generate valid hunks.
	report := ScoreAndRank(clusters, *res, tok, nil)
	assert.NotEmpty(t, report.Clusters)

	diffPrev, err := PreviewDiff(repo, report.Clusters)
	require.NoError(t, err)
	assert.Contains(t, diffPrev.UnifiedDiff, "--- a/svc.go")
	assert.Contains(t, diffPrev.UnifiedDiff, "+++ b/svc.go")
	assert.Greater(t, diffPrev.Added, 0)
	assert.Greater(t, diffPrev.Removed, 0)
}

func TestConvertRepoMultiClusterShiftAndRollback(t *testing.T) {
	goMod := "module example.com/demo\n\ngo 1.22\n"
	mainGo := `package demo

import "errors"

func GetAccount(accountID string) string {
	return getProfile(accountID)
}

func getProfile(userID string) string {
	return userID
}

func fetchOrder(userID string) (string, error) {
	cfg := userID + "_ord"
	if cfg == "" {
		return "", errors.New("empty")
	}
	return cfg, nil
}

func loadInvoice(userId string) (string, error) {
	config := userId + "_inv"
	if config == "" {
		return "", errors.New("empty")
	}
	return config, nil
}

func combineAll() (string, error) {
	a, err := fetchOrder("a")
	if err != nil {
		return "", err
	}
	b, err := loadInvoice("b")
	if err!=nil{
		return "", err
	}
	return a + b, nil
}
`
	testGo := `package demo

import "testing"

func TestDemo(t *testing.T) {
	if got := GetAccount("x"); got != "x" {
		t.Fatalf("got %q", got)
	}
	got, err := combineAll()
	if err != nil || got != "a_ordb_inv" {
		t.Fatalf("combineAll = %q, %v", got, err)
	}
}
`
	repo := initFixtureGitRepo(t, map[string]string{
		"go.mod":       goMod,
		"demo.go":      mainGo,
		"demo_test.go": testGo,
		".ngram-opt.toml": `test_cmd = "go test ./..."
`,
	})

	// 1. Dry-run preview keeps working tree clean and returns preview diff.
	dryRep, err := ConvertRepo(context.Background(), repo, ConvertOptions{
		Write:            false,
		WriteConventions: false,
	})
	require.NoError(t, err)
	assert.False(t, dryRep.Applied)
	assert.NotEmpty(t, dryRep.OptReport.Clusters)
	assert.NotEmpty(t, dryRep.Diff.UnifiedDiff)

	// 2. Write + go test ./... applies multi-cluster edits in the SAME file (demo.go) with offset shift handling.
	writeRep, err := ConvertRepo(context.Background(), repo, ConvertOptions{
		Write:            true,
		WriteConventions: true,
		WriteAgents:      true,
		Prewarm:          true,
		SnapshotDir:      t.TempDir(),
	})
	require.NoError(t, err)
	assert.True(t, writeRep.Applied)
	require.NotNil(t, writeRep.ApplyReport)
	require.NotNil(t, writeRep.Prewarm)

	kept := 0
	for _, r := range writeRep.ApplyReport.Results {
		if r.Status == "kept" {
			kept++
		}
	}
	assert.GreaterOrEqual(t, kept, 2, "expected multiple non-overlapping clusters in demo.go to apply and pass tests cleanly")

	afterBytes, err := os.ReadFile(filepath.Join(repo, "demo.go"))
	require.NoError(t, err)
	afterStr := string(afterBytes)
	assert.Contains(t, afterStr, "GetAccount") // exported preserved when IncludeExported=false
	assert.NotContains(t, afterStr, "err!=nil{")

	// 3. Re-running WriteConventions must remain idempotent and preserve manual .ngram-opt.toml keys.
	_, err = WriteConventions(repo, writeRep.OptReport, true, true)
	require.NoError(t, err)
	tomlBytes, err := os.ReadFile(filepath.Join(repo, ".ngram-opt.toml"))
	require.NoError(t, err)
	assert.Contains(t, string(tomlBytes), `test_cmd = "go test ./..."`)
	assert.Equal(t, 1, strings.Count(string(tomlBytes), tomlBlockBegin))

	agentsBytes, err := os.ReadFile(filepath.Join(repo, "AGENTS.md"))
	require.NoError(t, err)
	assert.Equal(t, 1, strings.Count(string(agentsBytes), agentsBlockBegin))
}

func TestIncludeExportedFlagEnablesPublicSignatureClusters(t *testing.T) {
	repo := t.TempDir()
	src := `package svc

func FetchUser(id string) string { return id }
func GetAccount(id string) string { return id }
func Run() string { return FetchUser("a") + GetAccount("b") }
`
	require.NoError(t, os.WriteFile(filepath.Join(repo, "api.go"), []byte(src), 0o644))

	tok, err := NewTokenizer(TokenizerConfig{Mode: "offline"})
	require.NoError(t, err)

	// Default: no exported function renames.
	resDefault, err := ExtractRepo(repo, ScanOptions{CacheDir: t.TempDir(), IncludeExported: false})
	require.NoError(t, err)
	clustersDefault := DetectClusters(*resDefault, resDefault.Config, tok, nil)
	for _, c := range clustersDefault {
		assert.False(t, c.IncludesExported)
	}

	// Explicit IncludeExported: detects exported verb drift + call site.
	resOptIn, err := ExtractRepo(repo, ScanOptions{CacheDir: t.TempDir(), IncludeExported: true})
	require.NoError(t, err)
	clustersOptIn := DetectClusters(*resOptIn, resOptIn.Config, tok, nil)
	foundExportedSig := false
	for _, c := range clustersOptIn {
		if c.Kind == ClusterSignatureDrift && c.IncludesExported {
			foundExportedSig = true
			assert.Len(t, c.Edits, 2) // FetchUser decl + FetchUser call in Run
		}
	}
	assert.True(t, foundExportedSig, "expected exported signature_drift cluster with declaration + call-site edits")
}

func TestBoilerplateSkipsRawStringsAndLargeRepoScopedSeedScoring(t *testing.T) {
	// 1. Raw string literal containing `if err!=nil{` must never produce a boilerplate_idiom edit.
	repo := t.TempDir()
	src := "package strguard\n\nconst sample = `if err!=nil{\n\treturn nil\n}`\n\nfunc f1(err error) error {\n\tif err != nil {\n\t\treturn err\n\t}\n\treturn nil\n}\n\nfunc f2(err error) error {\n\tif err!=nil{\n\t\treturn err\n\t}\n\treturn nil\n}\n"
	require.NoError(t, os.WriteFile(filepath.Join(repo, "str.go"), []byte(src), 0o644))

	tok, err := NewTokenizer(TokenizerConfig{Mode: "offline"})
	require.NoError(t, err)
	res, err := ExtractRepo(repo, ScanOptions{CacheDir: t.TempDir()})
	require.NoError(t, err)
	clusters := DetectClusters(*res, res.Config, tok, nil)
	for _, c := range clusters {
		if c.Kind != ClusterBoilerplateIdiom {
			continue
		}
		for _, ed := range c.Edits {
			assert.Greater(t, ed.Line, 5, "raw string line 3 must never be edited")
		}
	}

	// 2. Large repo (>30 files) uses parallel scoped-seed scoring and keeps positive-gain clusters.
	bigRepo := t.TempDir()
	for i := 0; i < 36; i++ {
		name := filepath.Join(bigRepo, strings.ReplaceAll("peer_X.go", "X", itoa(i)))
		content := "package big\nfunc peer" + itoa(i) + "(config int) int { return config + config + 1 }\n"
		require.NoError(t, os.WriteFile(name, []byte(content), 0o644))
	}
	target := "package big\nfunc targetA(cfg int) int { return cfg + cfg + 1 }\nfunc targetB(cfg int) int { return cfg + cfg + 1 }\n"
	require.NoError(t, os.WriteFile(filepath.Join(bigRepo, "target.go"), []byte(target), 0o644))

	bigRes, err := ExtractRepo(bigRepo, ScanOptions{CacheDir: t.TempDir()})
	require.NoError(t, err)
	bigClusters := DetectClusters(*bigRes, bigRes.Config, tok, nil)
	rep := ScoreAndRank(bigClusters, *bigRes, tok, nil)
	assert.NotEmpty(t, rep.Clusters)
	assert.Greater(t, rep.TotalSavedSteps, 0)
}

func TestSkipsTSShorthandPropertiesAndGoAlignedVarDecls(t *testing.T) {
	repo := t.TempDir()

	// TS arrow function returning shorthand property { tree_id } must NOT rename `tree_id` param,
	// while non-shorthand param `treeId` outside shorthand can still be handled cleanly.
	tsSrc := `export const makeTree = (tree_id: string, ok: boolean) => ({
  tree_id,
  ok,
})
export const makeOther = (treeId: string) => ({
  id: treeId,
})
`
	require.NoError(t, os.WriteFile(filepath.Join(repo, "tree.ts"), []byte(tsSrc), 0o644))

	// Go aligned `var (...)` block must not produce boilerplate_idiom alignment diffs.
	goSrc := `package aligned

import "sync"

var (
	mu    sync.Mutex
	phase = 1
)

func setPhase() {
	mu.Lock()
	phase = 2
	mu.Unlock()
}

var (
	diskTTL = 5
	state   = 1
)
`
	require.NoError(t, os.WriteFile(filepath.Join(repo, "state.go"), []byte(goSrc), 0o644))

	res, err := ExtractRepo(repo, ScanOptions{CacheDir: t.TempDir()})
	require.NoError(t, err)
	tok, err := NewTokenizer(TokenizerConfig{Mode: "offline"})
	require.NoError(t, err)
	clusters := DetectClusters(*res, res.Config, tok, nil)

	for _, c := range clusters {
		for _, ed := range c.Edits {
			if ed.File == "tree.ts" {
				assert.NotEqual(t, "tree_id", ed.OldText, "param used in TS shorthand object property must not be renamed")
			}
			if ed.File == "state.go" && c.Kind == ClusterBoilerplateIdiom {
				t.Fatalf("unexpected boilerplate_idiom edit inside Go var_declaration block: %+v", ed)
			}
		}
	}
}
