package embedder

import (
	"encoding/json"
	"fmt"
	"math"
	"net/http"
	"path/filepath"
	"sync"
	"time"

	"github.com/daulet/tokenizers"
	ort "github.com/yalue/onnxruntime_go"

	"github.com/coma-toast/ast-context-cache/internal/errs"
)

type Interface interface {
	Embed(texts []string) ([][]float32, error)
	EmbedSingle(text string) ([]float32, error)
}

const (
	ModelName  = "all-mpnet-base-v2"
	Dimensions = 768
	maxSeqLen  = 128
)

type Embedder struct {
	mu        sync.Mutex
	provider  string
	tokenizer *tokenizers.Tokenizer
	session   *ort.AdvancedSession
	inputIDs  *ort.Tensor[int64]
	attnMask  *ort.Tensor[int64]
	output    *ort.Tensor[float32]
}

type embedRequest struct {
	Texts []string `json:"texts"`
}

type embedResponse struct {
	Embeddings [][]float32 `json:"embeddings"`
}

type healthResponse struct {
	Status     string `json:"status"`
	Model      string `json:"model"`
	Device     string `json:"device"`
	Dimensions int    `json:"dimensions"`
	Runtime    string `json:"runtime"`
	Ready      bool   `json:"ready"`
}

// New opens the local ONNX embedder on the provider EMBED_ONNX_PROVIDER selects.
func New(modelDir string) (*Embedder, error) {
	return NewWithProvider(modelDir, ONNXProvider())
}

// NewWithProvider opens the local ONNX embedder on provider, falling back to the CPU when
// the provider can't start.
func NewWithProvider(modelDir, provider string) (*Embedder, error) {
	if err := ensureONNXRuntime(); err != nil {
		return nil, errs.WrapMessage("failed to init ONNX Runtime", err)
	}

	tokPath := filepath.Join(modelDir, "tokenizer.json")
	tk, err := tokenizers.FromFile(tokPath)
	if err != nil {
		return nil, errs.WrapMessage("failed to load tokenizer", err, "path", tokPath)
	}

	modelPath := filepath.Join(modelDir, "model.onnx")
	if fixed, err := ensureFixedShapeModel(modelDir); err != nil {
		logger.Warn("Using the dynamic-shape ONNX model", "error", err)
	} else {
		modelPath = fixed
	}

	inputIDs, err := ort.NewEmptyTensor[int64](ort.NewShape(1, maxSeqLen))
	if err != nil {
		return nil, errs.WrapMessage("failed to create input_ids tensor", err)
	}
	attnMask, err := ort.NewEmptyTensor[int64](ort.NewShape(1, maxSeqLen))
	if err != nil {
		inputIDs.Destroy()
		return nil, errs.WrapMessage("failed to create attention_mask tensor", err)
	}
	output, err := ort.NewEmptyTensor[float32](ort.NewShape(1, Dimensions))
	if err != nil {
		inputIDs.Destroy()
		attnMask.Destroy()
		return nil, errs.WrapMessage("failed to create output tensor", err)
	}

	inputs := []ort.ArbitraryTensor{inputIDs, attnMask}
	outputs := []ort.ArbitraryTensor{output}
	session, err := newONNXSession(modelPath, provider, inputs, outputs)
	if err != nil && provider != onnxProviderCPU {
		logger.Warn("ONNX execution provider unavailable; using the CPU", "provider", provider, "error", err)
		provider = onnxProviderCPU
		session, err = newONNXSession(modelPath, provider, inputs, outputs)
	}
	if err != nil {
		inputIDs.Destroy()
		attnMask.Destroy()
		output.Destroy()
		return nil, errs.WrapMessage("failed to create ONNX session", err, "path", modelPath)
	}

	logger.Info("ONNX embedder ready", "provider", provider, "model", ModelName)
	return &Embedder{
		provider:  provider,
		tokenizer: tk,
		session:   session,
		inputIDs:  inputIDs,
		attnMask:  attnMask,
		output:    output,
	}, nil
}

func (e *Embedder) Close() {
	if e == nil {
		return
	}
	e.mu.Lock()
	defer e.mu.Unlock()
	if e.session == nil {
		return
	}
	e.session.Destroy()
	e.inputIDs.Destroy()
	e.attnMask.Destroy()
	e.output.Destroy()
	e.tokenizer.Close()
	e.session = nil
	e.inputIDs = nil
	e.attnMask = nil
	e.output = nil
	e.tokenizer = nil
}

func (e *Embedder) Embed(texts []string) ([][]float32, error) {
	// Lock per text via EmbedSingle so other workers can interleave between
	// inferences (a multi-thousand-symbol file must not monopolize onnx).
	results := make([][]float32, len(texts))
	for i, text := range texts {
		emb, err := e.EmbedSingle(text)
		if err != nil {
			return nil, errs.WrapMessage("failed to embed text", err, "index", i)
		}
		results[i] = emb
	}
	return results, nil
}

func (e *Embedder) EmbedSingle(text string) ([]float32, error) {
	e.mu.Lock()
	defer e.mu.Unlock()
	return e.embedSingle(text)
}

func (e *Embedder) embedSingle(text string) ([]float32, error) {
	enc := e.tokenizer.EncodeWithOptions(text, true,
		tokenizers.WithReturnAttentionMask(),
	)
	ids := enc.IDs
	mask := enc.AttentionMask

	idsBuf := e.inputIDs.GetData()
	maskBuf := e.attnMask.GetData()
	for i := range idsBuf {
		idsBuf[i] = 0
	}
	for i := range maskBuf {
		maskBuf[i] = 0
	}

	n := len(ids)
	if n > maxSeqLen {
		n = maxSeqLen
	}
	for i := 0; i < n; i++ {
		idsBuf[i] = int64(ids[i])
		maskBuf[i] = int64(mask[i])
	}

	if err := e.session.Run(); err != nil {
		return nil, errs.WrapMessage("ONNX inference failed", err)
	}

	raw := e.output.GetData()
	result := make([]float32, Dimensions)
	copy(result, raw)

	NormalizeL2(result)
	return result, nil
}

// NormalizeL2 in-place L2-normalizes a vector (used for ONNX and remote embedders).
func NormalizeL2(v []float32) {
	var sum float64
	for _, x := range v {
		sum += float64(x) * float64(x)
	}
	norm := float32(math.Sqrt(sum))
	if norm > 0 {
		for i := range v {
			v[i] /= norm
		}
	}
}

// HandleEmbed provides backward-compatible /embed HTTP endpoint
func (e *Embedder) HandleEmbed(w http.ResponseWriter, r *http.Request) {
	var req embedRequest
	if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
		http.Error(w, `{"error":"invalid JSON"}`, http.StatusBadRequest)
		return
	}
	if len(req.Texts) == 0 {
		w.Header().Set("Content-Type", "application/json")
		json.NewEncoder(w).Encode(embedResponse{Embeddings: [][]float32{}})
		return
	}

	start := time.Now()
	embeddings, err := e.Embed(req.Texts)
	if err != nil {
		http.Error(w, fmt.Sprintf(`{"error":"%s"}`, err.Error()), http.StatusInternalServerError)
		return
	}
	elapsed := time.Since(start)
	logger.Debug("Embedded texts", "texts", len(req.Texts), "elapsed", elapsed, "ms_per_text", float64(elapsed.Milliseconds())/float64(len(req.Texts)))

	w.Header().Set("Content-Type", "application/json")
	json.NewEncoder(w).Encode(embedResponse{Embeddings: embeddings})
}

func (e *Embedder) HandleHealth(w http.ResponseWriter, r *http.Request) {
	w.Header().Set("Content-Type", "application/json")
	json.NewEncoder(w).Encode(healthResponse{
		Status:     "ok",
		Model:      ModelName,
		Device:     "cpu",
		Dimensions: Dimensions,
		Runtime:    "onnxruntime",
		Ready:      true,
	})
}
