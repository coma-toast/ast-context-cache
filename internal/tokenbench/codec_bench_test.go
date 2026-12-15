package tokenbench

import (
	"fmt"
	"strings"
	"testing"

	"github.com/stretchr/testify/require"

	"github.com/coma-toast/ast-context-cache/internal/codec"
	"github.com/coma-toast/ast-context-cache/internal/tokens"
)

// TestTokenBenchCodecAB measures o200k_base BPE compression across all 6 codec variants
// on the exact rendered MCP tool outputs of scenarios.yaml without modifying baseline.json.
func TestTokenBenchCodecAB(t *testing.T) {
	scenarios := loadScenarios(t)
	b := newBench(t)

	type captured struct {
		name string
		tool string
		text string
	}
	var outputs []captured
	for _, sc := range scenarios {
		vars := map[string]string{"${project}": b.project, "${setup_session}": "tb-codec-" + sc.Name + "-setup"}
		for _, call := range sc.Setup {
			out, isErr := b.call(call.Tool, expand(call.Args, vars))
			require.False(t, isErr, "%s setup %s: %s", sc.Name, call.Tool, out)
			saved := decodeObject(out)
			for name, field := range call.Save {
				v, _ := saved[field].(string)
				require.NotEmpty(t, v, "%s setup %s: no %q in %s", sc.Name, call.Tool, field, out)
				vars["${"+name+"}"] = v
			}
			if call.Tool == "store_memory" {
				ref, _ := saved["ref"].(string)
				b.waitMemoryVector(ref)
			}
		}
		sid := "tb-codec-" + sc.Name + "-a"
		vars["${session}"] = sid
		out, isErr := b.call(sc.Tool, expand(sc.Args, vars))
		require.False(t, isErr, "%s: %s", sc.Name, out)
		norm := b.normalize(out, sid)
		outputs = append(outputs, captured{name: sc.Name, tool: sc.Tool, text: norm})
	}

	var allPaths []string
	var corpus []string
	rawTotal := 0
	for _, o := range outputs {
		rawTotal += tokens.Count(o.text)
		corpus = append(corpus, o.text)
		hits, _ := b.hits(o.text)
		for k := range hits {
			if file, _, ok := strings.Cut(k, ":"); ok && strings.Contains(file, "/") {
				allPaths = append(allPaths, file)
			}
		}
	}

	type variant struct {
		name     string
		alphabet codec.Alphabet
		opts     codec.MineOptions
	}
	variants := []variant{
		{name: "raw", alphabet: codec.AlphabetSectionMnemonic, opts: codec.MineOptions{EnablePaths: false, EnableMacros: false}},
		{name: "section_mnemonic_paths", alphabet: codec.AlphabetSectionMnemonic, opts: codec.MineOptions{EnablePaths: true, EnableMacros: false, MinPathFreq: 2, MinPathTokens: 3, MinNetSavings: 4, MaxEntries: 64, AmortizeTurns: 1}},
		{name: "section_mnemonic_full", alphabet: codec.AlphabetSectionMnemonic, opts: codec.MineOptions{EnablePaths: true, EnableMacros: true, MinPathFreq: 2, MinPathTokens: 3, MinMacroFreq: 2, MinMacroTokens: 6, MinNetSavings: 4, MaxEntries: 64, AmortizeTurns: 1}},
		{name: "circled_single_paths", alphabet: codec.AlphabetCircledSingle, opts: codec.MineOptions{EnablePaths: true, EnableMacros: false, MinPathFreq: 2, MinPathTokens: 3, MinNetSavings: 4, MaxEntries: 64, AmortizeTurns: 1}},
		{name: "circled_single_full", alphabet: codec.AlphabetCircledSingle, opts: codec.MineOptions{EnablePaths: true, EnableMacros: true, MinPathFreq: 2, MinPathTokens: 3, MinMacroFreq: 2, MinMacroTokens: 6, MinNetSavings: 4, MaxEntries: 64, AmortizeTurns: 1}},
		{name: "hybrid_full", alphabet: codec.AlphabetHybrid, opts: codec.MineOptions{EnablePaths: true, EnableMacros: true, MinPathFreq: 2, MinPathTokens: 3, MinMacroFreq: 2, MinMacroTokens: 6, MinNetSavings: 4, MaxEntries: 64, AmortizeTurns: 1}},
	}

	fmt.Printf("\n=== TokenBench Fixture Codec A/B (%d scenarios, shallow fixture paths vs real repo) ===\n", len(outputs))
	fmt.Printf("%-24s %8s %8s %8s %8s %9s %8s %8s\n",
		"variant", "raw_tok", "body_tok", "leg_tok", "net_tok", "save%", "entries", "lossless")

	for _, v := range variants {
		if v.name == "raw" {
			fmt.Printf("%-24s %8d %8d %8d %8d %8.2f%% %8d %8v\n",
				v.name, rawTotal, rawTotal, 0, rawTotal, 0.0, 0, true)
			continue
		}
		cb := codec.NewCodebook(v.alphabet)
		cb.AddPaths(allPaths, v.opts)
		cb.MineMacros(corpus, v.opts)
		leg := cb.Legend()
		legTok := 0
		if leg != "" {
			legTok = tokens.Count(leg)
		}
		bodyTok := 0
		lossless := true
		for _, o := range outputs {
			enc := cb.Encode(o.text)
			if cb.Decode(enc) != o.text {
				lossless = false
			}
			bodyTok += tokens.Count(enc)
		}
		require.True(t, lossless, "lossless failed for %s", v.name)
		netTok := bodyTok + legTok
		savePct := 100.0 * float64(rawTotal-netTok) / float64(rawTotal)
		fmt.Printf("%-24s %8d %8d %8d %8d %8.2f%% %8d %8v\n",
			v.name, rawTotal, bodyTok, legTok, netTok, savePct, cb.Len(), lossless)
	}
	fmt.Println()
}
