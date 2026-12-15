// Package pathmap translates file and project paths between a remote guest
// (container, VM, or sandbox) and the host running dragonfly.
package pathmap

import (
	"fmt"
	"maps"
	"path/filepath"
	"slices"
	"sort"
	"strings"
)

// HeaderName is the HTTP header carrying comma-separated guest=host path mappings.
const HeaderName = "X-Dragonfly-Path-Map"

// Rule maps one guest path prefix to its corresponding host path prefix.
type Rule struct {
	Guest string
	Host  string
}

// Mapper rewrites paths and tool payloads between guest and host prefixes.
// A Mapper is immutable once constructed; nil *Mapper values are safe to call
// as no-op translators.
type Mapper struct {
	rules   []Rule
	byGuest []Rule
	byHost  []Rule
}

// Parse parses a comma- or semicolon-separated list of guest=host rules.
// Empty or whitespace-only input returns (nil, nil).
func Parse(raw string) (*Mapper, error) {
	items := splitItems(raw)
	if len(items) == 0 {
		return nil, nil
	}
	var rules []Rule
	for _, item := range items {
		r, err := parseRule(item)
		if err != nil {
			return nil, err
		}
		rules = upsertRule(rules, r)
	}
	return newMapper(rules), nil
}

// ParseHeaders parses zero or more X-Dragonfly-Path-Map header values, ignoring
// any malformed rules and merging valid rules in order. Returns nil when no
// valid rules are found.
func ParseHeaders(values []string) *Mapper {
	var rules []Rule
	for _, v := range values {
		for _, item := range splitItems(v) {
			r, err := parseRule(item)
			if err != nil {
				continue
			}
			rules = upsertRule(rules, r)
		}
	}
	if len(rules) == 0 {
		return nil
	}
	return newMapper(rules)
}

// Merge combines base and override into a new Mapper, with override winning
// whenever a rule matches an existing rule's Guest or Host prefix.
func Merge(base, override *Mapper) *Mapper {
	var rules []Rule
	if base != nil {
		rules = slices.Clone(base.rules)
	}
	if override != nil {
		for _, r := range override.rules {
			rules = upsertRule(rules, r)
		}
	}
	if len(rules) == 0 {
		return nil
	}
	return newMapper(rules)
}

// FormatHeader encodes m's rules as a HeaderName value.
func (m *Mapper) FormatHeader() string {
	if m == nil || len(m.rules) == 0 {
		return ""
	}
	parts := make([]string, len(m.rules))
	for i, r := range m.rules {
		parts[i] = r.Guest + "=" + r.Host
	}
	return strings.Join(parts, ",")
}

// Rules returns a defensive copy of m's rules.
func (m *Mapper) Rules() []Rule {
	if m == nil || len(m.rules) == 0 {
		return nil
	}
	return slices.Clone(m.rules)
}

// ToHost rewrites a guest path to its host equivalent using the longest
// matching Guest prefix on a strict path boundary.
func (m *Mapper) ToHost(p string) string {
	if m == nil || len(m.byGuest) == 0 || p == "" {
		return p
	}
	for _, r := range m.byGuest {
		if p == r.Guest || strings.HasPrefix(p, r.Guest+"/") {
			return r.Host + p[len(r.Guest):]
		}
	}
	return p
}

// ToGuest rewrites a host path to its guest equivalent using the longest
// matching Host prefix on a strict path boundary.
func (m *Mapper) ToGuest(p string) string {
	if m == nil || len(m.byHost) == 0 || p == "" {
		return p
	}
	for _, r := range m.byHost {
		if p == r.Host || strings.HasPrefix(p, r.Host+"/") {
			return r.Guest + p[len(r.Host):]
		}
	}
	return p
}

// RewriteArgs returns a copy of args with guest paths translated to host paths
// without mutating the caller's map or nested slices/maps.
// It rewrites project_path, path, file, and absolute-only path_prefix,
// changed_files entries, and pointers[].key fields.
func (m *Mapper) RewriteArgs(args map[string]any) map[string]any {
	if args == nil {
		return nil
	}
	out := maps.Clone(args)
	if m == nil || len(m.byGuest) == 0 {
		return out
	}

	for _, key := range []string{"project_path", "path", "file"} {
		if s, ok := out[key].(string); ok && s != "" {
			out[key] = m.ToHost(s)
		}
	}
	if s, ok := out["path_prefix"].(string); ok && filepath.IsAbs(s) {
		out["path_prefix"] = m.ToHost(s)
	}
	if raw, ok := out["changed_files"]; ok && raw != nil {
		out["changed_files"] = m.rewriteChangedFiles(raw)
	}
	if raw, ok := out["pointers"]; ok && raw != nil {
		out["pointers"] = m.rewritePointers(raw)
	}
	return out
}

func (m *Mapper) rewriteChangedFiles(raw any) any {
	switch v := raw.(type) {
	case []string:
		cp := make([]string, len(v))
		for i, s := range v {
			if filepath.IsAbs(s) {
				cp[i] = m.ToHost(s)
			} else {
				cp[i] = s
			}
		}
		return cp
	case []any:
		cp := make([]any, len(v))
		for i, item := range v {
			if s, ok := item.(string); ok && filepath.IsAbs(s) {
				cp[i] = m.ToHost(s)
			} else {
				cp[i] = item
			}
		}
		return cp
	default:
		return raw
	}
}

func (m *Mapper) rewritePointers(raw any) any {
	switch v := raw.(type) {
	case []map[string]any:
		cp := make([]map[string]any, len(v))
		for i, pm := range v {
			cp[i] = m.rewritePointerMap(pm)
		}
		return cp
	case []any:
		cp := make([]any, len(v))
		for i, item := range v {
			if pm, ok := item.(map[string]any); ok {
				cp[i] = m.rewritePointerMap(pm)
			} else {
				cp[i] = item
			}
		}
		return cp
	default:
		return raw
	}
}

func (m *Mapper) rewritePointerMap(pm map[string]any) map[string]any {
	if pm == nil {
		return nil
	}
	cp := maps.Clone(pm)
	if k, ok := cp["key"].(string); ok && filepath.IsAbs(k) {
		cp["key"] = m.ToHost(k)
	}
	return cp
}

// RewriteText performs a single-pass boundary-safe replacement of Host prefixes
// with Guest prefixes in arbitrary text, JSON, or Markdown output.
func (m *Mapper) RewriteText(s string) string {
	if m == nil || len(m.byHost) == 0 || s == "" {
		return s
	}
	var b strings.Builder
	last := 0
	changed := false
	for i := 0; i < len(s); {
		if !isTextStartBoundary(s, i) {
			i++
			continue
		}
		matched := false
		for _, r := range m.byHost {
			if strings.HasPrefix(s[i:], r.Host) && isTextEndBoundary(s, i+len(r.Host)) {
				b.WriteString(s[last:i])
				b.WriteString(r.Guest)
				i += len(r.Host)
				last = i
				matched = true
				changed = true
				break
			}
		}
		if !matched {
			i++
		}
	}
	if !changed {
		return s
	}
	b.WriteString(s[last:])
	return b.String()
}

func isTextStartBoundary(s string, i int) bool {
	if i == 0 {
		return true
	}
	switch s[i-1] {
	case ' ', '\t', '\r', '\n', '"', '\'', '(', '[', '{', ',', '=', ':', '#', '`':
		return true
	default:
		return false
	}
}

func isTextEndBoundary(s string, end int) bool {
	if end >= len(s) {
		return true
	}
	switch s[end] {
	case '/', '"', '\'', '\\', ':', ' ', '\t', '\r', '\n', ')', ']', '}', ',':
		return true
	default:
		return false
	}
}

func splitItems(raw string) []string {
	parts := strings.FieldsFunc(raw, func(r rune) bool {
		return r == ',' || r == ';'
	})
	out := make([]string, 0, len(parts))
	for _, p := range parts {
		if trimmed := strings.TrimSpace(p); trimmed != "" {
			out = append(out, trimmed)
		}
	}
	return out
}

func parseRule(item string) (Rule, error) {
	guest, host, ok := strings.Cut(item, "=")
	if !ok {
		return Rule{}, fmt.Errorf("invalid path map rule %q: missing '='", item)
	}
	guest = strings.TrimSpace(guest)
	host = strings.TrimSpace(host)
	if guest == "" || host == "" {
		return Rule{}, fmt.Errorf("invalid path map rule %q: empty path", item)
	}
	guest = filepath.Clean(guest)
	host = filepath.Clean(host)
	if guest == "/" || host == "/" {
		return Rule{}, fmt.Errorf("invalid path map rule %q: root \"/\" is not allowed", item)
	}
	return Rule{Guest: guest, Host: host}, nil
}

func upsertRule(rules []Rule, next Rule) []Rule {
	filtered := make([]Rule, 0, len(rules)+1)
	for _, r := range rules {
		if r.Guest == next.Guest || r.Host == next.Host {
			continue
		}
		filtered = append(filtered, r)
	}
	return append(filtered, next)
}

func newMapper(rules []Rule) *Mapper {
	if len(rules) == 0 {
		return nil
	}
	byGuest := slices.Clone(rules)
	sort.Slice(byGuest, func(i, j int) bool {
		if len(byGuest[i].Guest) != len(byGuest[j].Guest) {
			return len(byGuest[i].Guest) > len(byGuest[j].Guest)
		}
		return byGuest[i].Guest < byGuest[j].Guest
	})
	byHost := slices.Clone(rules)
	sort.Slice(byHost, func(i, j int) bool {
		if len(byHost[i].Host) != len(byHost[j].Host) {
			return len(byHost[i].Host) > len(byHost[j].Host)
		}
		return byHost[i].Host < byHost[j].Host
	})
	return &Mapper{
		rules:   slices.Clone(rules),
		byGuest: byGuest,
		byHost:  byHost,
	}
}
