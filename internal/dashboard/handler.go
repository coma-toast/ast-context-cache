package dashboard

import (
	"context"
	"errors"
	"io/fs"
	"os"
	"path/filepath"
	"sort"
	"strings"
	"sync"
	"time"

	"github.com/coma-toast/ast-context-cache/internal/dashboard/components"
	"github.com/coma-toast/ast-context-cache/internal/db"
	"github.com/coma-toast/ast-context-cache/internal/projectmeta"
)

const (
	selectSymbolCountsByProjectQuery = "SELECT project_path, COUNT(*), COUNT(DISTINCT file) FROM symbols WHERE project_path IS NOT NULL GROUP BY project_path"
	selectQueryCountsByProjectQuery  = "SELECT DISTINCT project_path, COUNT(*) FROM queries WHERE project_path IS NOT NULL AND project_path != '' AND project_path != '.' GROUP BY project_path"
)

var serverStartTime = time.Now()

var (
	projectsCacheMu sync.Mutex
	projectsCache   []components.Project
	projectsCacheAt time.Time
)

const projectsCacheTTL = 15 * time.Second

func loadProjects(pid string) []components.Project {
	_ = pid
	projectsCacheMu.Lock()
	if len(projectsCache) > 0 && time.Since(projectsCacheAt) < projectsCacheTTL {
		out := make([]components.Project, len(projectsCache))
		copy(out, projectsCache)
		projectsCacheMu.Unlock()
		return out
	}
	projectsCacheMu.Unlock()
	ps := loadProjectsFresh()
	projectsCacheMu.Lock()
	projectsCache = ps
	projectsCacheAt = time.Now()
	projectsCacheMu.Unlock()
	return ps
}

func loadProjectsForPage() ([]components.Project, bool) {
	projectsCacheMu.Lock()
	if len(projectsCache) > 0 {
		out := make([]components.Project, len(projectsCache))
		copy(out, projectsCache)
		stale := time.Since(projectsCacheAt) >= projectsCacheTTL
		projectsCacheMu.Unlock()
		if stale {
			refreshProjectsInBackground()
		}
		return out, false
	}
	projectsCacheMu.Unlock()
	refreshProjectsInBackground()
	return nil, true
}

// projectsRefreshes counts background loadProjects calls still running, so tests
// can wait for them before the db pools they read are reassigned.
var projectsRefreshes sync.WaitGroup

func refreshProjectsInBackground() {
	projectsRefreshes.Add(1)
	go func() {
		defer projectsRefreshes.Done()
		loadProjects("")
	}()
}

// isGoneProject reports whether a path is only a leftover: its folder is not on
// disk and it has no index. Such a path used to stay in the project list for as
// long as it had query history, which is every space that was ever used and then
// deleted. Nothing is removed here: its notes, memory, handoffs and query history
// stay in the databases under the same project_path, and if the folder comes back
// it is listed again and the next tool call indexes it as usual.
//
// A missing folder that still has an index stays listed until the deleted-project
// sweep drops that index, and the entry with an empty path (tool calls that named
// no project) is not a folder and is left alone.
func isGoneProject(projectPath string, symbols, files int) bool {
	if projectPath == "" || symbols > 0 || files > 0 {
		return false
	}
	_, err := os.Stat(projectPath)
	return errors.Is(err, fs.ErrNotExist)
}

func loadProjectsFresh() []components.Project {
	if db.IndexDB == nil || db.DB == nil {
		return nil
	}
	type symCount struct {
		symbols int
		files   int
	}
	ctx, cancel := context.WithTimeout(context.Background(), 3*time.Second)
	defer cancel()
	symCounts := map[string]symCount{}
	if conn, ierr := db.IndexReader(); ierr == nil {
		symRows, err := conn.QueryContext(ctx, selectSymbolCountsByProjectQuery)
		if err == nil {
			defer symRows.Close()
			for symRows.Next() {
				var pp string
				var sc symCount
				symRows.Scan(&pp, &sc.symbols, &sc.files)
				symCounts[pp] = sc
			}
		}
	}
	queryCounts := map[string]int{}
	rows, err := db.DB.QueryContext(ctx, selectQueryCountsByProjectQuery)
	if err == nil {
		defer rows.Close()
		for rows.Next() {
			var p string
			var c int
			rows.Scan(&p, &c)
			queryCounts[p] = c
		}
	}
	allPaths := map[string]bool{}
	for pp := range symCounts {
		allPaths[pp] = true
	}
	for pp := range queryCounts {
		allPaths[pp] = true
	}
	for _, pp := range projectmeta.DiscoverPaths() {
		allPaths[pp] = true
	}
	pinned := map[string]bool{}
	for _, p := range db.GetPinnedProjects() {
		pinned[p] = true
	}
	var ps []components.Project
	for pp := range allPaths {
		if projectmeta.IsExcluded(pp) {
			continue
		}
		sc := symCounts[pp]
		if isGoneProject(pp, sc.symbols, sc.files) {
			continue
		}
		meta := projectmeta.Enrich(pp)
		label := meta.Label
		if label == "" {
			label = filepath.Base(pp)
		}
		ps = append(ps, components.Project{
			Path:        pp,
			Name:        meta.RepoName,
			Label:       label,
			Workspace:   meta.Workspace,
			Branch:      meta.Branch,
			RepoKey:     meta.RepoKey,
			QueryCount:  queryCounts[pp],
			SymbolCount: sc.symbols,
			FileCount:   sc.files,
			Pinned:      pinned[pp],
		})
	}
	sort.Slice(ps, func(i, j int) bool {
		li, lj := strings.ToLower(ps[i].Label), strings.ToLower(ps[j].Label)
		if li != lj {
			return li < lj
		}
		return ps[i].Path < ps[j].Path
	})
	return ps
}
