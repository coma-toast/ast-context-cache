package codec

import (
	"database/sql"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"sync"

	"github.com/coma-toast/ast-context-cache/internal/db"
	"github.com/coma-toast/ast-context-cache/internal/tokens"
)

const (
	maxRecentPaths     = 256
	maxRecentDocs      = 20
	maxRecentDocsBytes = 256 << 10

	selectRootSessionQuery = `SELECT t.root_session_id FROM handoff_children c
		JOIN handoff_trees t ON t.tree_id = c.tree_id
		WHERE c.child_session_id = ? LIMIT 1`
	selectCodecSessionQuery = `SELECT project_path, alphabet, emitted_count FROM codec_sessions WHERE session_id = ?`
	selectCodecEntriesQuery = `SELECT entry_id, symbol, value, kind, COALESCE(arity, 0), orig_tokens, sym_tokens, seen_count
		FROM codec_entries WHERE session_id = ? ORDER BY entry_id ASC`
	upsertCodecSessionQuery = `INSERT INTO codec_sessions (session_id, project_path, alphabet, emitted_count, updated_at)
		VALUES (?, ?, ?, ?, datetime('now'))
		ON CONFLICT(session_id) DO UPDATE SET
			project_path = CASE WHEN excluded.project_path != '' THEN excluded.project_path ELSE codec_sessions.project_path END,
			emitted_count = excluded.emitted_count,
			updated_at = datetime('now')`
	insertCodecEntryQuery = `INSERT OR IGNORE INTO codec_entries
		(session_id, entry_id, symbol, value, kind, arity, orig_tokens, sym_tokens, seen_count)
		VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)`
	countCodecSessionsQuery = `SELECT COUNT(*) FROM codec_sessions`
	countCodecEntriesQuery  = `SELECT COUNT(*) FROM codec_entries`
)

// EncodeStats summarizes exact BPE token accounting for one ObserveAndEncode call.
type EncodeStats struct {
	RawTokens     int `json:"raw_tokens"`
	EncodedTokens int `json:"encoded_tokens"`
	LegendTokens  int `json:"legend_tokens"`
	NetTokens     int `json:"net_tokens"`
	TokensSaved   int `json:"tokens_saved"`
	EntriesTotal  int `json:"entries_total"`
	DeltaEntries  int `json:"delta_entries"`
}

// StoreStats reports aggregate codebook metrics across sessions.
type StoreStats struct {
	ActiveSessions   int      `json:"active_sessions"`
	TotalEntries     int      `json:"total_entries"`
	TotalTokensSaved int      `json:"total_tokens_saved"`
	Alphabet         Alphabet `json:"alphabet"`
}

type cachedManifest struct {
	filePath string
	modNano  int64
	manifest *RepoManifest
}

// ObserveOptions controls mining behaviour for a single ObserveAndEncode call.
type ObserveOptions struct {
	TemplatesOnly bool
}

type sessionState struct {
	mu              sync.Mutex
	sessionID       string
	projectPath     string
	cb              *Codebook
	persistedCount  int
	manifestChecked bool
	autoTemplates   bool
	unguidedMacros  bool
	emittedByCaller map[string]int
	recentPaths     []string
	recentDocs      []string
	recentDocBytes  int
}

// envBool returns true when the environment variable is set to a truthy value.
func envBool(key string) bool {
	v, err := strconv.ParseBool(strings.TrimSpace(os.Getenv(key)))
	return err == nil && v
}

// envInt returns a positive integer from the environment, or 0 when unset or invalid.
func envInt(key string) int {
	raw := strings.TrimSpace(os.Getenv(key))
	if raw == "" {
		return 0
	}
	n, err := strconv.Atoi(raw)
	if err != nil || n <= 0 {
		return 0
	}
	return n
}

// Store manages per-session append-only hybrid_full codebooks backed by context.db.
type Store struct {
	mu            sync.Mutex
	boundDB       *sql.DB
	sessions      map[string]*sessionState
	manifestCache map[string]cachedManifest
	totalSaved    int
}

// DefaultStore is the process-wide codec store used by MCP, HTTP APIs, and tests.
var DefaultStore = NewStore()

// NewStore creates an empty codec Store.
func NewStore() *Store {
	return &Store{
		sessions:      make(map[string]*sessionState),
		manifestCache: make(map[string]cachedManifest),
	}
}

func (s *Store) syncDBLocked() *sql.DB {
	conn := db.ContextDB
	if s.boundDB != conn {
		s.boundDB = conn
		s.sessions = make(map[string]*sessionState)
		s.manifestCache = make(map[string]cachedManifest)
		s.totalSaved = 0
	}
	return conn
}

// ResolveSessionKey maps a handoff child session ID to its tree root session ID so
// parent and child agents share one immutable codebook. Non-tree sessions return unchanged.
func (s *Store) ResolveSessionKey(sessionID string) string {
	if sessionID == "" {
		return ""
	}
	s.mu.Lock()
	conn := s.syncDBLocked()
	s.mu.Unlock()
	if conn == nil {
		return sessionID
	}
	var root string
	if err := conn.QueryRow(selectRootSessionQuery, sessionID).Scan(&root); err == nil && root != "" {
		return root
	}
	return sessionID
}

// ObserveAndEncode records paths/text for sessionID, grows the append-only hybrid_full
// codebook when new patterns break even, persists new entries to SQLite, and returns the
// encoded text prefixed by any incremental DeltaLegend().
func (s *Store) ObserveAndEncode(sessionID, projectPath string, paths []string, text string) (string, string, EncodeStats, error) {
	return s.ObserveAndEncodeForCaller(sessionID, sessionID, projectPath, paths, text)
}

// ObserveAndEncodeForCaller shares sessionID's immutable codebook across a handoff tree while
// tracking delta-legend emission independently for each callerSID (e.g. a fresh child session).
func (s *Store) ObserveAndEncodeForCaller(callerSID, sessionID, projectPath string, paths []string, text string) (string, string, EncodeStats, error) {
	return s.ObserveAndEncodeForCallerWithOptions(callerSID, sessionID, projectPath, paths, text, ObserveOptions{
		TemplatesOnly: envBool("AST_CODEC_TEMPLATES_ONLY"),
	})
}

// ObserveAndEncodeForCallerWithOptions is the full-featured variant accepting ObserveOptions.
func (s *Store) ObserveAndEncodeForCallerWithOptions(callerSID, sessionID, projectPath string, paths []string, text string, obs ObserveOptions) (string, string, EncodeStats, error) {
	if sessionID == "" || text == "" {
		raw := tokens.Count(text)
		return text, "", EncodeStats{RawTokens: raw, EncodedTokens: raw, NetTokens: raw}, nil
	}
	st, err := s.getOrLoad(sessionID, projectPath, true)
	if err != nil {
		return text, "", EncodeStats{}, err
	}

	st.mu.Lock()
	defer st.mu.Unlock()

	if projectPath != "" && st.projectPath == "" {
		st.projectPath = projectPath
	}
	if !st.manifestChecked && st.projectPath != "" {
		st.manifestChecked = true
		if m := s.loadRepoManifestCached(st.projectPath); m != nil {
			st.autoTemplates = m.AutoTemplates
			if m.UnguidedMacros != nil {
				st.unguidedMacros = *m.UnguidedMacros
			} else if m.AutoTemplates {
				st.unguidedMacros = false
			}
			for _, p := range m.Patterns {
				if _, used := st.cb.bySymbol[p.Symbol]; used {
					continue
				}
				if _, dup := st.cb.byValue[p.Template]; dup {
					continue
				}
				_, _ = st.cb.RegisterPattern(p.Symbol, p.Template)
			}
		}
	}
	st.appendObservations(paths, text)

	opts := DefaultMineOptions()
	st.cb.AddPaths(st.recentPaths, opts)
	autoTemplates := st.autoTemplates || obs.TemplatesOnly
	runMacros := st.unguidedMacros && !obs.TemplatesOnly
	if autoTemplates {
		repoOpts := DefaultRepoMineOptions()
		if n := envInt("AST_CODEC_MAX_TEMPLATE_ENTRIES"); n > 0 {
			repoOpts.MaxTemplateEntries = n
		}
		st.cb.MineTemplates(st.recentDocs, repoOpts)
		opts.RequireBalancedDelimiters = true
	}
	if runMacros {
		st.cb.MineMacros(st.recentDocs, opts)
	}

	rawTok := tokens.Count(text)
	if st.cb.Len() == 0 {
		return text, "", EncodeStats{RawTokens: rawTok, EncodedTokens: rawTok, NetTokens: rawTok}, nil
	}

	var deltaLeg string
	var deltaCount int
	if callerSID == "" || callerSID == st.sessionID {
		deltaLeg, deltaCount = st.cb.DeltaLegendFrom(st.cb.emittedCount)
		st.cb.MarkEmitted()
	} else {
		seen := st.emittedByCaller[callerSID]
		deltaLeg, deltaCount = st.cb.DeltaLegendFrom(seen)
		if st.emittedByCaller == nil {
			st.emittedByCaller = make(map[string]int)
		}
		st.emittedByCaller[callerSID] = st.cb.Len()
	}
	encBody := st.cb.Encode(text)

	if err := s.persistLocked(st); err != nil {
		return text, "", EncodeStats{}, err
	}

	legTok := 0
	if deltaLeg != "" {
		legTok = tokens.Count(deltaLeg)
	}
	bodyTok := tokens.Count(encBody)
	netTok := bodyTok + legTok
	saved := max(0, rawTok-netTok)
	if saved > 0 {
		s.mu.Lock()
		s.totalSaved += saved
		s.mu.Unlock()
	}

	out := encBody
	if deltaLeg != "" {
		out = deltaLeg + encBody
	}
	stats := EncodeStats{
		RawTokens:     rawTok,
		EncodedTokens: bodyTok,
		LegendTokens:  legTok,
		NetTokens:     netTok,
		TokensSaved:   saved,
		EntriesTotal:  st.cb.Len(),
		DeltaEntries:  deltaCount,
	}
	return out, deltaLeg, stats, nil
}

// SeedCallerLegend returns the active legend to attach to a newly opened handoff child's
// prompt window and advances callerSID's delta cursor so later tool calls emit only new entries.
// Forked children share the parent's context window and emitted cursor, returning "".
func (s *Store) SeedCallerLegend(callerSID, sessionID string, modeFork bool) string {
	if callerSID == "" || sessionID == "" {
		return ""
	}
	st, err := s.getOrLoad(sessionID, "", false)
	if err != nil || st == nil {
		return ""
	}
	st.mu.Lock()
	defer st.mu.Unlock()
	if st.cb.Len() == 0 {
		return ""
	}
	if st.emittedByCaller == nil {
		st.emittedByCaller = make(map[string]int)
	}
	if modeFork {
		st.emittedByCaller[callerSID] = st.cb.emittedCount
		return ""
	}
	st.emittedByCaller[callerSID] = st.cb.Len()
	return st.cb.Legend()
}

// EncodeWithExisting encodes text using sessionID's already-registered codebook entries
// without mining new entries or emitting a delta legend (used for offload heads).
func (s *Store) EncodeWithExisting(sessionID, text string) string {
	if sessionID == "" || text == "" {
		return text
	}
	st, err := s.getOrLoad(sessionID, "", false)
	if err != nil || st == nil {
		return text
	}
	st.mu.Lock()
	defer st.mu.Unlock()
	if st.cb.Len() == 0 {
		return text
	}
	return st.cb.Encode(text)
}

// DecodeForSession expands any codec symbols in text using sessionID's stored codebook.
func (s *Store) DecodeForSession(sessionID, text string) (string, bool, error) {
	if sessionID == "" || text == "" {
		return text, false, nil
	}
	st, err := s.getOrLoad(sessionID, "", false)
	if err != nil || st == nil {
		return text, false, err
	}
	st.mu.Lock()
	defer st.mu.Unlock()
	if st.cb.Len() == 0 && !strings.Contains(text, st.cb.escapeSigil) {
		return text, false, nil
	}
	dec := st.cb.Decode(text)
	return dec, dec != text, nil
}

// DecodeJSONArgs recursively decodes every string value inside args using sessionID's
// codebook. When nothing changes or no codebook exists, args is returned unchanged.
func (s *Store) DecodeJSONArgs(sessionID string, args map[string]any) (map[string]any, bool, error) {
	if sessionID == "" || len(args) == 0 {
		return args, false, nil
	}
	st, err := s.getOrLoad(sessionID, "", false)
	if err != nil || st == nil {
		return args, false, err
	}
	st.mu.Lock()
	defer st.mu.Unlock()
	if st.cb.Len() == 0 {
		return args, false, nil
	}
	decoded, changed := decodeMap(st.cb, args)
	if !changed {
		return args, false, nil
	}
	return decoded, true, nil
}

// DecodeJSONValue recursively decodes string values in any JSON-compatible value using cb.
func DecodeJSONValue(cb *Codebook, v any) (any, bool) {
	if cb == nil || v == nil {
		return v, false
	}
	switch x := v.(type) {
	case string:
		dec := cb.Decode(x)
		return dec, dec != x
	case map[string]any:
		return decodeMap(cb, x)
	case []any:
		changed := false
		out := make([]any, len(x))
		for i, item := range x {
			dv, ch := DecodeJSONValue(cb, item)
			out[i] = dv
			if ch {
				changed = true
			}
		}
		if !changed {
			return x, false
		}
		return out, true
	default:
		return v, false
	}
}

func decodeMap(cb *Codebook, m map[string]any) (map[string]any, bool) {
	changed := false
	out := make(map[string]any, len(m))
	for k, v := range m {
		dv, ch := DecodeJSONValue(cb, v)
		out[k] = dv
		if ch {
			changed = true
		}
	}
	if !changed {
		return m, false
	}
	return out, true
}

// SnapshotForSession returns the JSON-serializable codebook snapshot for sessionID.
func (s *Store) SnapshotForSession(sessionID string) (Snapshot, bool, error) {
	empty := Snapshot{Alphabet: AlphabetHybrid, EscapeSigil: escapeSigil}
	if sessionID == "" {
		return empty, false, nil
	}
	st, err := s.getOrLoad(sessionID, "", false)
	if err != nil || st == nil {
		return empty, false, err
	}
	st.mu.Lock()
	defer st.mu.Unlock()
	return st.cb.Snapshot(), st.cb.Len() > 0, nil
}

// Stats returns aggregate active session count, total entries, and tokens saved.
func (s *Store) Stats() StoreStats {
	s.mu.Lock()
	conn := s.syncDBLocked()
	saved := s.totalSaved
	memSessions := len(s.sessions)
	var memEntries int
	var snapStates []*sessionState
	for _, st := range s.sessions {
		snapStates = append(snapStates, st)
	}
	s.mu.Unlock()

	if conn != nil {
		var sessions, entries int
		if err := conn.QueryRow(countCodecSessionsQuery).Scan(&sessions); err == nil {
			if err2 := conn.QueryRow(countCodecEntriesQuery).Scan(&entries); err2 == nil {
				return StoreStats{
					ActiveSessions:   sessions,
					TotalEntries:     entries,
					TotalTokensSaved: saved,
					Alphabet:         AlphabetHybrid,
				}
			}
		}
	}
	for _, st := range snapStates {
		st.mu.Lock()
		memEntries += st.cb.Len()
		st.mu.Unlock()
	}
	return StoreStats{
		ActiveSessions:   memSessions,
		TotalEntries:     memEntries,
		TotalTokensSaved: saved,
		Alphabet:         AlphabetHybrid,
	}
}

func (s *Store) getOrLoad(sessionID, projectPath string, create bool) (*sessionState, error) {
	s.mu.Lock()
	conn := s.syncDBLocked()
	if st, ok := s.sessions[sessionID]; ok {
		s.mu.Unlock()
		return st, nil
	}
	s.mu.Unlock()

	st, found, err := loadSessionFromDB(conn, sessionID)
	if err != nil {
		return nil, err
	}
	if !found {
		if !create {
			return nil, nil
		}
		st = &sessionState{
			sessionID:      sessionID,
			projectPath:    projectPath,
			cb:             NewCodebook(AlphabetHybrid),
			unguidedMacros: true,
		}
	}

	s.mu.Lock()
	defer s.mu.Unlock()
	_ = s.syncDBLocked()
	if existing, ok := s.sessions[sessionID]; ok {
		return existing, nil
	}
	s.sessions[sessionID] = st
	return st, nil
}

func loadSessionFromDB(conn *sql.DB, sessionID string) (*sessionState, bool, error) {
	if conn == nil {
		return nil, false, nil
	}
	var projectPath, alpha string
	var emittedCount int
	err := conn.QueryRow(selectCodecSessionQuery, sessionID).Scan(&projectPath, &alpha, &emittedCount)
	if err == sql.ErrNoRows {
		return nil, false, nil
	}
	if err != nil {
		return nil, false, err
	}
	rows, err := conn.Query(selectCodecEntriesQuery, sessionID)
	if err != nil {
		return nil, false, err
	}
	defer rows.Close()

	var entries []Entry
	for rows.Next() {
		var e Entry
		var kind string
		if err := rows.Scan(&e.ID, &e.Symbol, &e.Value, &kind, &e.Arity, &e.OrigTokens, &e.SymTokens, &e.SeenCount); err != nil {
			return nil, false, err
		}
		e.Kind = Kind(kind)
		entries = append(entries, e)
	}
	if err := rows.Err(); err != nil {
		return nil, false, err
	}

	cb := LoadSnapshot(Snapshot{
		Alphabet:     Alphabet(alpha),
		EscapeSigil:  escapeSigil,
		Entries:      entries,
		EmittedCount: emittedCount,
	})
	return &sessionState{
		sessionID:      sessionID,
		projectPath:    projectPath,
		cb:             cb,
		persistedCount: len(entries),
		unguidedMacros: true,
	}, true, nil
}

func (s *Store) persistLocked(st *sessionState) error {
	s.mu.Lock()
	conn := s.syncDBLocked()
	s.mu.Unlock()
	if conn == nil {
		return nil
	}
	tx, err := conn.Begin()
	if err != nil {
		return err
	}
	defer tx.Rollback()

	if _, err := tx.Exec(upsertCodecSessionQuery, st.sessionID, st.projectPath, string(st.cb.Alphabet()), st.cb.emittedCount); err != nil {
		return err
	}
	for i := st.persistedCount; i < len(st.cb.entries); i++ {
		e := st.cb.entries[i]
		if _, err := tx.Exec(insertCodecEntryQuery,
			st.sessionID, e.ID, e.Symbol, e.Value, string(e.Kind), e.Arity, e.OrigTokens, e.SymTokens, e.SeenCount); err != nil {
			return err
		}
	}
	if err := tx.Commit(); err != nil {
		return err
	}
	st.persistedCount = len(st.cb.entries)
	return nil
}

func (s *Store) loadRepoManifestCached(projectPath string) *RepoManifest {
	var targetPath string
	var modNano int64
	for _, name := range []string{".ast-codec.yaml", ".ast-codec.yml"} {
		cand := filepath.Join(projectPath, name)
		info, err := os.Stat(cand)
		if err == nil && !info.IsDir() {
			targetPath = cand
			modNano = info.ModTime().UnixNano()
			break
		}
	}
	if targetPath == "" {
		return nil
	}

	s.mu.Lock()
	if s.manifestCache != nil {
		if c, ok := s.manifestCache[projectPath]; ok && c.filePath == targetPath && c.modNano == modNano {
			s.mu.Unlock()
			return c.manifest
		}
	}
	s.mu.Unlock()

	raw, err := os.ReadFile(targetPath)
	var parsed *RepoManifest
	if err == nil {
		if m, parseErr := ParseManifest(raw); parseErr == nil {
			parsed = m
		}
	}

	s.mu.Lock()
	if s.manifestCache == nil {
		s.manifestCache = make(map[string]cachedManifest)
	}
	s.manifestCache[projectPath] = cachedManifest{
		filePath: targetPath,
		modNano:  modNano,
		manifest: parsed,
	}
	s.mu.Unlock()
	return parsed
}

func (st *sessionState) appendObservations(paths []string, doc string) {
	for _, p := range paths {
		if p != "" {
			st.recentPaths = append(st.recentPaths, p)
		}
	}
	if len(st.recentPaths) > maxRecentPaths {
		st.recentPaths = append([]string(nil), st.recentPaths[len(st.recentPaths)-maxRecentPaths:]...)
	}

	st.recentDocs = append(st.recentDocs, doc)
	st.recentDocBytes += len(doc)
	for len(st.recentDocs) > maxRecentDocs || (st.recentDocBytes > maxRecentDocsBytes && len(st.recentDocs) > 1) {
		st.recentDocBytes -= len(st.recentDocs[0])
		st.recentDocs = st.recentDocs[1:]
	}
}
