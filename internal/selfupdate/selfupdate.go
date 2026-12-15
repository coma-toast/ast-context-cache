// Package selfupdate lets the dashboard replace the running dragonfly with the
// latest GitHub release build: download the archive for this platform, verify
// it against the release's checksums.txt, and swap it in next to the current
// executable. Restarting is left to the operator ("Restart now").
package selfupdate

import (
	"archive/tar"
	"bufio"
	"compress/gzip"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"net/url"
	"os"
	"path"
	"path/filepath"
	"runtime"
	"strconv"
	"strings"
	"sync"
	"time"

	"github.com/coma-toast/dragonfly/internal/errs"
	"github.com/coma-toast/dragonfly/internal/realtime"
	"github.com/coma-toast/dragonfly/internal/version"
)

const (
	projectName       = "dragonfly"
	legacyProjectName = "ast-context-cache"
	binaryName        = "dragonfly"
	legacyBinaryName  = "ast-mcp"
	checksumName      = "checksums.txt"
	// maxArchiveBytes bounds a release download; real archives are ~20 MB.
	maxArchiveBytes = 512 << 20
)

const (
	// checkCacheTTL is how long a successful check is reused, so dashboard loads
	// and several instances behind one IP don't re-ask GitHub every time.
	checkCacheTTL = time.Hour
	// checkErrorTTL is how long a failed check is reused, unless GitHub said
	// when its rate limit resets.
	checkErrorTTL = 5 * time.Minute
	// maxReleaseRedirects bounds redirect hops when following GitHub repo renames
	// before reaching /releases/tag/<tag>.
	maxReleaseRedirects = 5
)

// ReleasesURL is the repo's GitHub releases page. Its /latest redirects to the
// newest tag and /download/<tag>/<asset> serves assets; neither counts against
// GitHub's anonymous API limit of 60 requests an hour per IP, which every
// machine behind one home connection shares. A var so tests can use a fake.
var ReleasesURL = "https://github.com/coma-toast/dragonfly/releases"

// LatestReleaseURL is the GitHub API endpoint for the newest published
// release, used only when AST_GITHUB_TOKEN or GITHUB_TOKEN is set (a var so
// tests can point it at a fake server).
var LatestReleaseURL = "https://api.github.com/repos/coma-toast/dragonfly/releases/latest"

var httpClient = &http.Client{Timeout: 5 * time.Minute}

// redirectClient stops at the first redirect so the releases/latest Location
// header can be read instead of followed.
var redirectClient = &http.Client{
	Timeout:       30 * time.Second,
	CheckRedirect: func(*http.Request, []*http.Request) error { return http.ErrUseLastResponse },
}

// Snapshot is a point-in-time view of an update for the dashboard.
type Snapshot struct {
	Active      bool
	Done        bool
	Phase       string
	Error       string
	StartedAt   time.Time
	FinishedAt  time.Time
	FromVersion string
	ToVersion   string
}

// CheckResult compares the running build with the latest release.
type CheckResult struct {
	CurrentVersion  string
	Build           string
	LatestVersion   string
	ReleaseURL      string
	PublishedAt     string
	AssetName       string
	UpdateAvailable bool
	// SourceBuild is true when dragonfly was built locally, so its version
	// number may not match the code it runs; an update still installs the
	// release.
	SourceBuild bool
	Error       string
}

type release struct {
	TagName     string  `json:"tag_name"`
	HTMLURL     string  `json:"html_url"`
	PublishedAt string  `json:"published_at"`
	Assets      []asset `json:"assets"`
}

type asset struct {
	Name string `json:"name"`
	URL  string `json:"browser_download_url"`
}

var (
	mu       sync.Mutex
	snapshot Snapshot
)

// cachedCheck is the last check result for one release source.
type cachedCheck struct {
	source  string
	result  CheckResult
	rel     *release
	expires time.Time
}

var (
	cacheMu sync.Mutex
	cache   cachedCheck
)

// GetSnapshot returns the current update state for the dashboard.
func GetSnapshot() Snapshot {
	mu.Lock()
	defer mu.Unlock()
	return snapshot
}

func set(s Snapshot) {
	mu.Lock()
	snapshot = s
	mu.Unlock()
	realtime.Notify(realtime.Settings)
}

func setPhase(phase string) {
	s := GetSnapshot()
	s.Phase = phase
	set(s)
}

func fail(err error) {
	s := GetSnapshot()
	s.Active = false
	s.Done = false
	s.Phase = "error"
	s.Error = err.Error()
	s.FinishedAt = time.Now()
	set(s)
}

// Check reports whether the latest release should replace the running build.
// It changes nothing, so the dashboard can call it on load; results are reused
// for checkCacheTTL (failures for checkErrorTTL or until GitHub's rate limit
// resets) unless force is set.
func Check(force bool) CheckResult {
	source := releaseSource()
	cacheMu.Lock()
	if !force && cache.source == source && time.Now().Before(cache.expires) {
		c := cache.result
		cacheMu.Unlock()
		return c
	}
	cacheMu.Unlock()
	c, rel, err := check()
	expires := time.Now().Add(checkCacheTTL)
	if err != nil {
		expires = time.Now().Add(checkErrorTTL)
		if retry, ok := errs.FieldsOf(err)["retry_after"].(time.Time); ok && retry.After(time.Now()) {
			expires = retry
			if limit := time.Now().Add(checkCacheTTL); retry.After(limit) {
				expires = limit
			}
		}
	}
	cacheMu.Lock()
	cache = cachedCheck{source: source, result: c, rel: rel, expires: expires}
	cacheMu.Unlock()
	return c
}

func check() (CheckResult, *release, error) {
	c := CheckResult{CurrentVersion: version.Version, Build: version.Build, SourceBuild: version.Build != "release"}
	rel, err := latestRelease()
	if err != nil {
		c.Error = err.Error()
		return c, nil, err
	}
	c.LatestVersion = strings.TrimPrefix(rel.TagName, "v")
	c.ReleaseURL = rel.HTMLURL
	c.PublishedAt = rel.PublishedAt
	primary := assetName(c.LatestVersion)
	legacy := legacyAssetName(c.LatestVersion)
	switch {
	case findAsset(rel, primary) != nil:
		c.AssetName = primary
	case findAsset(rel, legacy) != nil:
		c.AssetName = legacy
	default:
		c.AssetName = primary
		c.Error = fmt.Sprintf("release v%s has no build for %s/%s", c.LatestVersion, runtime.GOOS, runtime.GOARCH)
		return c, rel, nil
	}
	c.UpdateAvailable = c.SourceBuild || compareVersions(c.LatestVersion, c.CurrentVersion) > 0
	return c, rel, nil
}

// githubToken returns the token for the GitHub API, if one is configured.
func githubToken() string {
	if t := os.Getenv("AST_GITHUB_TOKEN"); t != "" {
		return t
	}
	return os.Getenv("GITHUB_TOKEN")
}

// releaseSource names where check reads releases from, so a cached result is
// only reused for the same source.
func releaseSource() string {
	if githubToken() != "" {
		return "api " + LatestReleaseURL
	}
	return "web " + ReleasesURL
}

// latestRelease reads the newest release from the GitHub API when a token is
// set (5,000 requests an hour) and from the unmetered releases pages otherwise.
func latestRelease() (*release, error) {
	if token := githubToken(); token != "" {
		return apiRelease(token)
	}
	return webRelease()
}

// webRelease finds the newest tag from the releases/latest redirect and builds
// the asset URLs from it. The platform archive is listed only if it exists, so
// check can still report a release with no build for this platform.
func webRelease() (*release, error) {
	currentURL := ReleasesURL + "/latest"
	var loc *url.URL
	for i := 0; i < maxReleaseRedirects; i++ {
		resp, err := redirectClient.Get(currentURL)
		if err != nil {
			return nil, errs.WrapMessage("failed to reach GitHub releases", err)
		}
		resp.Body.Close()
		if err := rateLimited(resp); err != nil {
			return nil, err
		}
		nextLoc, err := resp.Location()
		if err != nil {
			return nil, errs.New("GitHub releases did not point to a latest release", "status", resp.Status)
		}
		if strings.Contains(nextLoc.Path, "/releases/tag/") {
			loc = nextLoc
			break
		}
		currentURL = nextLoc.String()
	}
	if loc == nil {
		return nil, errs.New("GitHub releases did not point to a latest release")
	}
	tag := path.Base(loc.Path)
	releasesBase := strings.TrimSuffix(loc.String(), "/tag/"+tag)
	download := releasesBase + "/download/" + tag + "/"
	rel := &release{TagName: tag, HTMLURL: loc.String(), Assets: []asset{{Name: checksumName, URL: download + checksumName}}}
	ver := strings.TrimPrefix(tag, "v")
	for _, name := range []string{assetName(ver), legacyAssetName(ver)} {
		ok, err := assetExists(download + name)
		if err != nil {
			return nil, err
		}
		if ok {
			rel.Assets = append(rel.Assets, asset{Name: name, URL: download + name})
			break
		}
	}
	return rel, nil
}

// assetExists reports whether a release download URL serves a file.
func assetExists(url string) (bool, error) {
	resp, err := httpClient.Head(url)
	if err != nil {
		return false, errs.WrapMessage("failed to reach GitHub releases", err, "url", url)
	}
	resp.Body.Close()
	switch {
	case resp.StatusCode == http.StatusOK:
		return true, nil
	case resp.StatusCode == http.StatusNotFound:
		return false, nil
	}
	if err := rateLimited(resp); err != nil {
		return false, err
	}
	return false, errs.New("GitHub releases returned an unexpected status", "url", url, "status", resp.Status)
}

func apiRelease(token string) (*release, error) {
	req, err := http.NewRequest(http.MethodGet, LatestReleaseURL, nil)
	if err != nil {
		return nil, err
	}
	req.Header.Set("Accept", "application/vnd.github+json")
	req.Header.Set("Authorization", "Bearer "+token)
	resp, err := httpClient.Do(req)
	if err != nil {
		return nil, errs.WrapMessage("failed to reach GitHub releases", err)
	}
	defer resp.Body.Close()
	if err := rateLimited(resp); err != nil {
		return nil, err
	}
	if resp.StatusCode != http.StatusOK {
		return nil, errs.New("GitHub releases returned an unexpected status", "status", resp.Status)
	}
	var rel release
	if err := json.NewDecoder(resp.Body).Decode(&rel); err != nil {
		return nil, errs.WrapMessage("failed to decode the latest release", err)
	}
	if rel.TagName == "" {
		return nil, errs.New("latest release has no tag")
	}
	return &rel, nil
}

// rateLimited turns GitHub's rate-limit answer (429, or 403 with no requests
// remaining) into an error that says when the next check can succeed.
func rateLimited(resp *http.Response) error {
	if resp.StatusCode != http.StatusTooManyRequests && (resp.StatusCode != http.StatusForbidden || resp.Header.Get("X-RateLimit-Remaining") != "0") {
		return nil
	}
	retry := time.Now().Add(checkErrorTTL)
	if s, err := strconv.ParseInt(resp.Header.Get("X-RateLimit-Reset"), 10, 64); err == nil {
		retry = time.Unix(s, 0)
	} else if s, err := strconv.Atoi(resp.Header.Get("Retry-After")); err == nil {
		retry = time.Now().Add(time.Duration(s) * time.Second)
	}
	return errs.New("GitHub rate limit reached; next check after "+retry.Local().Format("15:04"), "retry_after", retry)
}

func platformAssetName(project, v string) string {
	return fmt.Sprintf("%s_%s_%s_%s.tar.gz", project, v, runtime.GOOS, runtime.GOARCH)
}

func assetName(v string) string {
	return platformAssetName(projectName, v)
}

func legacyAssetName(v string) string {
	return platformAssetName(legacyProjectName, v)
}

func findAsset(rel *release, name string) *asset {
	for i := range rel.Assets {
		if rel.Assets[i].Name == name {
			return &rel.Assets[i]
		}
	}
	return nil
}

// compareVersions compares dotted numeric versions ("4.0.10" > "4.0.9"),
// ignoring any pre-release or build suffix. Unparseable parts count as 0.
func compareVersions(a, b string) int {
	pa, pb := versionParts(a), versionParts(b)
	for i := range pa {
		if pa[i] != pb[i] {
			if pa[i] > pb[i] {
				return 1
			}
			return -1
		}
	}
	return 0
}

func versionParts(v string) [3]int {
	var out [3]int
	v = strings.TrimPrefix(v, "v")
	if i := strings.IndexAny(v, "-+"); i >= 0 {
		v = v[:i]
	}
	for i, p := range strings.SplitN(v, ".", 3) {
		out[i], _ = strconv.Atoi(p)
	}
	return out
}

// tryClaim atomically checks and sets Active, so two near-simultaneous Start
// calls can't both launch runUpdate.
func tryClaim() bool {
	mu.Lock()
	defer mu.Unlock()
	if snapshot.Active {
		return false
	}
	snapshot = Snapshot{Active: true}
	return true
}

// Start installs the latest release over exePath in the background.
func Start(exePath string) (started bool, errMsg string) {
	if !tryClaim() {
		return false, "an update is already in progress"
	}
	c, rel, _ := check()
	if c.Error != "" {
		set(Snapshot{})
		return false, c.Error
	}
	if !c.UpdateAvailable {
		set(Snapshot{})
		return false, "already up to date"
	}
	set(Snapshot{Active: true, Phase: "downloading", StartedAt: time.Now(), FromVersion: c.CurrentVersion, ToVersion: c.LatestVersion})
	go runUpdate(exePath, rel, c.AssetName)
	return true, ""
}

func runUpdate(exePath string, rel *release, name string) {
	if err := install(exePath, rel, name); err != nil {
		fail(err)
		return
	}
	s := GetSnapshot()
	s.Active = false
	s.Phase = "installed"
	s.Done = true
	s.FinishedAt = time.Now()
	set(s)
}

// install downloads and verifies the archive, then swaps its binary in for
// exePath (resolving symlinks so updating through an alias replaces the real
// target), keeping the old binary as exePath+".prev".
func install(exePath string, rel *release, name string) error {
	if resolved, err := filepath.EvalSymlinks(exePath); err == nil {
		exePath = resolved
	}
	sums := findAsset(rel, checksumName)
	if sums == nil {
		return errs.New("release has no checksums.txt", "tag", rel.TagName)
	}
	want, err := expectedChecksum(sums.URL, name)
	if err != nil {
		return err
	}
	archive, err := os.CreateTemp(filepath.Dir(exePath), ".dragonfly-download-*")
	if err != nil {
		return errs.WrapMessage("failed to create a download file next to dragonfly", err)
	}
	defer os.Remove(archive.Name())
	defer archive.Close()
	got, err := download(findAsset(rel, name).URL, archive)
	if err != nil {
		return err
	}
	setPhase("verifying")
	if got != want {
		return errs.New("downloaded archive does not match checksums.txt", "asset", name, "want", want, "got", got)
	}
	setPhase("installing")
	if _, err := archive.Seek(0, io.SeekStart); err != nil {
		return err
	}
	next, prev := exePath+".next", exePath+".prev"
	if err := extractBinary(archive, next); err != nil {
		os.Remove(next)
		return err
	}
	os.Remove(prev)
	if err := os.Rename(exePath, prev); err != nil && !os.IsNotExist(err) {
		os.Remove(next)
		return errs.WrapMessage("failed to set the current dragonfly aside", err)
	}
	if err := os.Rename(next, exePath); err != nil {
		os.Rename(prev, exePath)
		os.Remove(next)
		return errs.WrapMessage("failed to move the new dragonfly into place", err)
	}
	return nil
}

func get(url string) (*http.Response, error) {
	resp, err := httpClient.Get(url)
	if err != nil {
		return nil, errs.WrapMessage("download failed", err, "url", url)
	}
	if resp.StatusCode != http.StatusOK {
		resp.Body.Close()
		return nil, errs.New("download returned an unexpected status", "url", url, "status", resp.Status)
	}
	return resp, nil
}

// expectedChecksum reads the sha256 listed for name in a checksums.txt.
func expectedChecksum(url, name string) (string, error) {
	resp, err := get(url)
	if err != nil {
		return "", err
	}
	defer resp.Body.Close()
	sc := bufio.NewScanner(io.LimitReader(resp.Body, 1<<20))
	for sc.Scan() {
		if f := strings.Fields(sc.Text()); len(f) == 2 && f[1] == name {
			return strings.ToLower(f[0]), nil
		}
	}
	return "", errs.New("checksums.txt has no entry for this platform's archive", "asset", name)
}

// download writes url to w and returns the sha256 of what it wrote.
func download(url string, w io.Writer) (string, error) {
	resp, err := get(url)
	if err != nil {
		return "", err
	}
	defer resp.Body.Close()
	h := sha256.New()
	n, err := io.Copy(io.MultiWriter(w, h), io.LimitReader(resp.Body, maxArchiveBytes+1))
	if err != nil {
		return "", errs.WrapMessage("download interrupted", err, "url", url)
	}
	if n > maxArchiveBytes {
		return "", errs.New("release archive is larger than expected", "bytes", n)
	}
	return hex.EncodeToString(h.Sum(nil)), nil
}

// extractBinary writes the archive's top-level dragonfly (or legacy ast-mcp) to
// dst as an executable.
func extractBinary(r io.Reader, dst string) error {
	gz, err := gzip.NewReader(r)
	if err != nil {
		return errs.WrapMessage("release archive is not gzip", err)
	}
	defer gz.Close()
	tr := tar.NewReader(gz)
	for {
		h, err := tr.Next()
		if err == io.EOF {
			return errs.New("release archive has no dragonfly (or ast-mcp) binary")
		}
		if err != nil {
			return errs.WrapMessage("failed to read the release archive", err)
		}
		clean := filepath.Clean(h.Name)
		if h.Typeflag != tar.TypeReg || (clean != binaryName && clean != legacyBinaryName) {
			continue
		}
		f, err := os.OpenFile(dst, os.O_CREATE|os.O_TRUNC|os.O_WRONLY, 0o755)
		if err != nil {
			return errs.WrapMessage("failed to write the new dragonfly", err)
		}
		if _, err := io.Copy(f, io.LimitReader(tr, maxArchiveBytes)); err != nil {
			f.Close()
			return errs.WrapMessage("failed to extract dragonfly", err)
		}
		return f.Close()
	}
}
