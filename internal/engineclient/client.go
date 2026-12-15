// Package engineclient provides an optional, standalone-safe HTTP client for
// communicating with Dragonfly Engine (patched oMLX). When disabled or
// unreachable, every method degrades to a clean no-op without blocking core
// Dragonfly functionality.
package engineclient

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"io"
	"net/http"
	"net/url"
	"strings"
	"sync"
	"time"
)

const (
	defaultTimeout          = 5 * time.Second
	defaultFailureThreshold = 3
	defaultCooldown         = 30 * time.Second
)

// Config configures a Dragonfly Engine HTTP client.
type Config struct {
	Enabled          bool
	BaseURL          string
	APIKey           string
	Timeout          time.Duration
	FailureThreshold int
	Cooldown         time.Duration
}

// StatsResponse mirrors the subset of GET /admin/api/ngram/stats used by Dragonfly.
type StatsResponse struct {
	Connected    bool              `json:"connected"`
	Mode         string            `json:"mode"`
	Totals       map[string]any    `json:"totals,omitempty"`
	Repos        []map[string]any  `json:"repos,omitempty"`
	LoadedVocabs map[string]string `json:"loaded_vocabs,omitempty"`
	Error        string            `json:"error,omitempty"`
}

// PrewarmRequest is sent to POST /admin/api/ngram/prewarm.
type PrewarmRequest struct {
	RepoID         string   `json:"repo_id"`
	Model          string   `json:"model,omitempty"`
	VocabKey       string   `json:"vocab_key,omitempty"`
	Texts          []string `json:"texts,omitempty"`
	TokenSequences [][]int  `json:"token_sequences,omitempty"`
	Weight         int      `json:"weight,omitempty"`
}

// PrewarmResponse is returned by POST /admin/api/ngram/prewarm.
type PrewarmResponse struct {
	Status          string `json:"status"`
	RepoID          string `json:"repo_id"`
	VocabKey        string `json:"vocab_key"`
	EntriesBefore   int    `json:"entries_before"`
	EntriesAfter    int    `json:"entries_after"`
	EntriesAdded    int    `json:"entries_added"`
	IngestedEntries int    `json:"ingested_entries"`
	TotalEntries    int    `json:"total_entries"`
}

// ResetResponse is returned by POST /admin/api/ngram/stats/reset.
type ResetResponse struct {
	Status      string `json:"status"`
	TablesReset int    `json:"tables_reset"`
}

// Client talks to Dragonfly Engine over HTTP with circuit-breaker protection.
type Client struct {
	cfg  Config
	http *http.Client

	mu        sync.Mutex
	failures  int
	openUntil time.Time
}

// New creates a standalone-safe Dragonfly Engine client.
func New(cfg Config) *Client {
	cfg.BaseURL = strings.TrimRight(strings.TrimSpace(cfg.BaseURL), "/")
	if cfg.Timeout <= 0 {
		cfg.Timeout = defaultTimeout
	}
	if cfg.FailureThreshold <= 0 {
		cfg.FailureThreshold = defaultFailureThreshold
	}
	if cfg.Cooldown <= 0 {
		cfg.Cooldown = defaultCooldown
	}
	return &Client{
		cfg:  cfg,
		http: &http.Client{Timeout: cfg.Timeout},
	}
}

// Enabled reports whether Engine integration is enabled and configured.
func (c *Client) Enabled() bool {
	return c != nil && c.cfg.Enabled && c.cfg.BaseURL != ""
}

func (c *Client) circuitOpen(now time.Time) bool {
	c.mu.Lock()
	defer c.mu.Unlock()
	return !c.openUntil.IsZero() && now.Before(c.openUntil)
}

func (c *Client) recordSuccess() {
	c.mu.Lock()
	defer c.mu.Unlock()
	c.failures = 0
	c.openUntil = time.Time{}
}

func (c *Client) recordFailure(now time.Time) {
	c.mu.Lock()
	defer c.mu.Unlock()
	c.failures++
	if c.failures >= c.cfg.FailureThreshold {
		shift := min(c.failures-c.cfg.FailureThreshold, 4)
		c.openUntil = now.Add(c.cfg.Cooldown << shift)
	}
}

// GetStats fetches N-gram effectiveness analytics from Dragonfly Engine.
// When disabled, unconfigured, or unreachable, it returns Connected=false and nil error.
func (c *Client) GetStats(ctx context.Context, repoID string) (StatsResponse, error) {
	if !c.Enabled() || c.circuitOpen(time.Now()) {
		return StatsResponse{Connected: false, Mode: "standalone"}, nil
	}
	q := url.Values{}
	q.Set("top_k", "15")
	q.Set("include_recent", "true")
	q.Set("include_disk", "true")
	if repoID != "" {
		q.Set("repo_id", repoID)
	}
	endpoint := c.cfg.BaseURL + "/admin/api/ngram/stats?" + q.Encode()
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, endpoint, nil)
	if err != nil {
		return StatsResponse{Connected: false, Mode: "standalone"}, nil
	}
	if c.cfg.APIKey != "" {
		req.Header.Set("Authorization", "Bearer "+c.cfg.APIKey)
	}
	resp, err := c.http.Do(req)
	if err != nil {
		c.recordFailure(time.Now())
		return StatsResponse{Connected: false, Mode: "standalone"}, nil
	}
	defer resp.Body.Close()
	if resp.StatusCode >= 400 {
		c.recordFailure(time.Now())
		return StatsResponse{Connected: false, Mode: "standalone"}, nil
	}
	body, err := io.ReadAll(io.LimitReader(resp.Body, 4<<20))
	if err != nil {
		c.recordFailure(time.Now())
		return StatsResponse{Connected: false, Mode: "standalone"}, nil
	}
	var parsed StatsResponse
	if err := json.Unmarshal(body, &parsed); err != nil {
		c.recordFailure(time.Now())
		return StatsResponse{Connected: false, Mode: "standalone"}, nil
	}
	c.recordSuccess()
	parsed.Connected = true
	parsed.Mode = "connected"
	return parsed, nil
}

// ResetStats resets dynamic per-repo N-gram analytics counters (and optionally
// clears stored N-gram entries). When disabled or unreachable, it returns an
// empty ResetResponse and nil error.
func (c *Client) ResetStats(ctx context.Context, repoID string, clearEntries bool) (ResetResponse, error) {
	if !c.Enabled() || c.circuitOpen(time.Now()) {
		return ResetResponse{}, nil
	}
	q := url.Values{}
	if repoID != "" {
		q.Set("repo_id", repoID)
	}
	if clearEntries {
		q.Set("clear_entries", "true")
	} else {
		q.Set("clear_entries", "false")
	}
	endpoint := c.cfg.BaseURL + "/admin/api/ngram/stats/reset?" + q.Encode()
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, endpoint, nil)
	if err != nil {
		return ResetResponse{}, nil
	}
	if c.cfg.APIKey != "" {
		req.Header.Set("Authorization", "Bearer "+c.cfg.APIKey)
	}
	resp, err := c.http.Do(req)
	if err != nil {
		c.recordFailure(time.Now())
		return ResetResponse{}, nil
	}
	defer resp.Body.Close()
	if resp.StatusCode >= 400 {
		c.recordFailure(time.Now())
		return ResetResponse{}, nil
	}
	body, err := io.ReadAll(io.LimitReader(resp.Body, 1<<20))
	if err != nil {
		c.recordFailure(time.Now())
		return ResetResponse{}, nil
	}
	var out ResetResponse
	if err := json.Unmarshal(body, &out); err != nil {
		c.recordFailure(time.Now())
		return ResetResponse{}, nil
	}
	c.recordSuccess()
	return out, nil
}

// Prewarm sends non-destructive N-gram seed texts/sequences to Dragonfly Engine.
// When disabled or unreachable, it returns an empty response and nil error.
func (c *Client) Prewarm(ctx context.Context, payload PrewarmRequest) (PrewarmResponse, error) {
	if !c.Enabled() || c.circuitOpen(time.Now()) {
		return PrewarmResponse{}, nil
	}
	raw, err := json.Marshal(payload)
	if err != nil {
		return PrewarmResponse{}, err
	}
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, c.cfg.BaseURL+"/admin/api/ngram/prewarm", bytes.NewReader(raw))
	if err != nil {
		return PrewarmResponse{}, nil
	}
	req.Header.Set("Content-Type", "application/json")
	if c.cfg.APIKey != "" {
		req.Header.Set("Authorization", "Bearer "+c.cfg.APIKey)
	}
	resp, err := c.http.Do(req)
	if err != nil {
		c.recordFailure(time.Now())
		return PrewarmResponse{}, nil
	}
	defer resp.Body.Close()
	if resp.StatusCode >= 400 {
		c.recordFailure(time.Now())
		return PrewarmResponse{}, nil
	}
	body, err := io.ReadAll(io.LimitReader(resp.Body, 1<<20))
	if err != nil {
		c.recordFailure(time.Now())
		return PrewarmResponse{}, nil
	}
	var out PrewarmResponse
	if err := json.Unmarshal(body, &out); err != nil {
		c.recordFailure(time.Now())
		return PrewarmResponse{}, nil
	}
	c.recordSuccess()
	return out, nil
}

// Tokenize asks Dragonfly Engine's /tokenize endpoint to encode prompt text.
// Returns an error only when the caller explicitly requested live tokenization
// and the endpoint failed or was unavailable.
func (c *Client) Tokenize(ctx context.Context, model, prompt string) ([]int, error) {
	if !c.Enabled() || c.circuitOpen(time.Now()) {
		return nil, errors.New("dragonfly engine unavailable")
	}
	raw, err := json.Marshal(map[string]any{
		"model":              model,
		"prompt":             prompt,
		"add_special_tokens": false,
		"return_token_strs":  false,
	})
	if err != nil {
		return nil, err
	}
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, c.cfg.BaseURL+"/tokenize", bytes.NewReader(raw))
	if err != nil {
		return nil, err
	}
	req.Header.Set("Content-Type", "application/json")
	if c.cfg.APIKey != "" {
		req.Header.Set("Authorization", "Bearer "+c.cfg.APIKey)
	}
	resp, err := c.http.Do(req)
	if err != nil {
		c.recordFailure(time.Now())
		return nil, err
	}
	defer resp.Body.Close()
	if resp.StatusCode >= 400 {
		c.recordFailure(time.Now())
		return nil, errors.New("tokenize request failed: " + resp.Status)
	}
	body, err := io.ReadAll(io.LimitReader(resp.Body, 4<<20))
	if err != nil {
		c.recordFailure(time.Now())
		return nil, err
	}
	var parsed struct {
		Tokens []int `json:"tokens"`
	}
	if err := json.Unmarshal(body, &parsed); err != nil {
		c.recordFailure(time.Now())
		return nil, err
	}
	c.recordSuccess()
	return parsed.Tokens, nil
}
