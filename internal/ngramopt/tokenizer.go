package ngramopt

import (
	"context"
	"strings"
	"time"

	"github.com/daulet/tokenizers"

	"github.com/coma-toast/ast-context-cache/internal/engineclient"
	"github.com/coma-toast/ast-context-cache/internal/tokens"
)

const (
	TokenizerModeLiveOMLX        = "live_omlx"
	TokenizerModeLocalHF         = "local_hf"
	TokenizerModeOfflineFallback = "offline_fallback"
)

// TokenizerConfig selects the tokenization backend in priority order:
// live_omlx -> local_hf -> offline_fallback.
type TokenizerConfig struct {
	Mode               string
	EngineClient       *engineclient.Client
	Model              string
	LocalTokenizerPath string
}

// Tokenizer encodes source strings into token IDs and reports its active mode.
type Tokenizer interface {
	Mode() string
	Encode(text string) []int
	Count(text string) int
}

// NewTokenizer initializes the best available tokenizer per cfg.Mode.
func NewTokenizer(cfg TokenizerConfig) (Tokenizer, error) {
	mode := strings.TrimSpace(cfg.Mode)
	if (mode == "" || mode == TokenizerModeLiveOMLX) && cfg.EngineClient != nil && cfg.EngineClient.Enabled() {
		ctx, cancel := context.WithTimeout(context.Background(), 2*time.Second)
		ids, err := cfg.EngineClient.Tokenize(ctx, cfg.Model, "ok")
		cancel()
		if err == nil && len(ids) > 0 {
			return &liveOMLXTokenizer{client: cfg.EngineClient, model: cfg.Model}, nil
		}
	}
	if (mode == "" || mode == TokenizerModeLocalHF) && strings.TrimSpace(cfg.LocalTokenizerPath) != "" {
		tk, err := tokenizers.FromFile(cfg.LocalTokenizerPath)
		if err == nil {
			return &localHFTokenizer{tk: tk}, nil
		}
	}
	return offlineTokenizer{}, nil
}

type liveOMLXTokenizer struct {
	client *engineclient.Client
	model  string
}

func (l *liveOMLXTokenizer) Mode() string { return TokenizerModeLiveOMLX }

func (l *liveOMLXTokenizer) Encode(text string) []int {
	ctx, cancel := context.WithTimeout(context.Background(), 3*time.Second)
	defer cancel()
	ids, err := l.client.Tokenize(ctx, l.model, text)
	if err != nil || len(ids) == 0 {
		return tokens.EncodeIDs(text)
	}
	return ids
}

func (l *liveOMLXTokenizer) Count(text string) int {
	return len(l.Encode(text))
}

type localHFTokenizer struct {
	tk *tokenizers.Tokenizer
}

func (l *localHFTokenizer) Mode() string { return TokenizerModeLocalHF }

func (l *localHFTokenizer) Encode(text string) []int {
	u32, _ := l.tk.Encode(text, false)
	out := make([]int, len(u32))
	for i, id := range u32 {
		out[i] = int(id)
	}
	return out
}

func (l *localHFTokenizer) Count(text string) int {
	return len(l.Encode(text))
}

type offlineTokenizer struct{}

func (offlineTokenizer) Mode() string             { return TokenizerModeOfflineFallback }
func (offlineTokenizer) Encode(text string) []int { return tokens.EncodeIDs(text) }
func (offlineTokenizer) Count(text string) int    { return tokens.Count(text) }
