package pathmap

import (
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestParse(t *testing.T) {
	t.Parallel()

	t.Run("empty and whitespace return nil", func(t *testing.T) {
		t.Parallel()
		for _, raw := range []string{"", "   ", "\t\n", ",", " ; , "} {
			m, err := Parse(raw)
			require.NoError(t, err, "input=%q", raw)
			assert.Nil(t, m, "input=%q", raw)
		}
	})

	t.Run("valid comma and semicolon rules with clean", func(t *testing.T) {
		t.Parallel()
		m, err := Parse(" /workspace/ = /Users/jason/app/ ; /data/../shared=/mnt/shared/ ")
		require.NoError(t, err)
		require.NotNil(t, m)
		assert.Equal(t, []Rule{
			{Guest: "/workspace", Host: "/Users/jason/app"},
			{Guest: "/shared", Host: "/mnt/shared"},
		}, m.Rules())
		assert.Equal(t, "/workspace=/Users/jason/app,/shared=/mnt/shared", m.FormatHeader())
	})

	t.Run("splits on first equals sign", func(t *testing.T) {
		t.Parallel()
		m, err := Parse("/workspace=/Users/jason/a=b")
		require.NoError(t, err)
		require.NotNil(t, m)
		assert.Equal(t, []Rule{{Guest: "/workspace", Host: "/Users/jason/a=b"}}, m.Rules())
	})

	t.Run("rejects invalid rules", func(t *testing.T) {
		t.Parallel()
		bad := []string{
			"/workspace",
			"=/Users/jason/app",
			"/workspace=",
			"   =   ",
			"/=/Users/jason/app",
			"/workspace=/",
			"///=/Users/jason/app",
			"/workspace=/a/..",
			"/a=/b,broken",
		}
		for _, raw := range bad {
			m, err := Parse(raw)
			assert.Error(t, err, "input=%q", raw)
			assert.Nil(t, m, "input=%q", raw)
		}
	})
}

func TestParseHeaders(t *testing.T) {
	t.Parallel()

	assert.Nil(t, ParseHeaders(nil))
	assert.Nil(t, ParseHeaders([]string{"", "bad", "/=/host"}))

	m := ParseHeaders([]string{
		"/a=/host/a, invalid-item",
		"/b=/host/b; /a=/host/a2",
	})
	require.NotNil(t, m)
	assert.Equal(t, []Rule{
		{Guest: "/b", Host: "/host/b"},
		{Guest: "/a", Host: "/host/a2"},
	}, m.Rules())
}

func TestMergeAndImmutability(t *testing.T) {
	t.Parallel()

	assert.Nil(t, Merge(nil, nil))

	base, err := Parse("/workspace=/Users/jason/app,/shared=/Users/jason/shared")
	require.NoError(t, err)
	override, err := Parse("/workspace=/Users/jason/override,/extra=/Users/jason/shared")
	require.NoError(t, err)

	assert.Equal(t, base.Rules(), Merge(base, nil).Rules())
	assert.Equal(t, override.Rules(), Merge(nil, override).Rules())

	merged := Merge(base, override)
	require.NotNil(t, merged)
	assert.Equal(t, []Rule{
		{Guest: "/workspace", Host: "/Users/jason/override"},
		{Guest: "/extra", Host: "/Users/jason/shared"},
	}, merged.Rules())

	// Returned Rules slice is a copy; mutating it must not affect Mapper.
	rules := merged.Rules()
	rules[0].Guest = "/mutated"
	assert.Equal(t, "/workspace", merged.Rules()[0].Guest)
	assert.Equal(t, "/Users/jason/override", merged.ToHost("/workspace"))
}

func TestNilSafe(t *testing.T) {
	t.Parallel()

	var m *Mapper
	assert.Equal(t, "", m.FormatHeader())
	assert.Nil(t, m.Rules())
	assert.Equal(t, "/a/b", m.ToHost("/a/b"))
	assert.Equal(t, "/a/b", m.ToGuest("/a/b"))
	assert.Equal(t, "hello /a/b", m.RewriteText("hello /a/b"))
	assert.Nil(t, m.RewriteArgs(nil))
	in := map[string]any{"project_path": "/a/b"}
	out := m.RewriteArgs(in)
	assert.Equal(t, in, out)
}

func TestToHostAndToGuest(t *testing.T) {
	t.Parallel()

	m, err := Parse("/workspace=/Users/jason/app,/workspace/sub=/Users/jason/sub,/other=/Users/jason/app/nested")
	require.NoError(t, err)

	// ToHost: longest Guest first and strict path boundary.
	assert.Equal(t, "/Users/jason/app", m.ToHost("/workspace"))
	assert.Equal(t, "/Users/jason/app/main.go", m.ToHost("/workspace/main.go"))
	assert.Equal(t, "/Users/jason/sub", m.ToHost("/workspace/sub"))
	assert.Equal(t, "/Users/jason/sub/file.go", m.ToHost("/workspace/sub/file.go"))
	assert.Equal(t, "/workspace2/file.go", m.ToHost("/workspace2/file.go"))
	assert.Equal(t, "/Users/jason/app/sub2/file.go", m.ToHost("/workspace/sub2/file.go"))
	assert.Equal(t, "relative/path.go", m.ToHost("relative/path.go"))
	assert.Equal(t, "", m.ToHost(""))

	// ToGuest: longest Host first and strict path boundary.
	assert.Equal(t, "/workspace", m.ToGuest("/Users/jason/app"))
	assert.Equal(t, "/workspace/main.go", m.ToGuest("/Users/jason/app/main.go"))
	assert.Equal(t, "/other/file.go", m.ToGuest("/Users/jason/app/nested/file.go"))
	assert.Equal(t, "/Users/jason/app2/file.go", m.ToGuest("/Users/jason/app2/file.go"))
	assert.Equal(t, "", m.ToGuest(""))
}

func TestRewriteArgs(t *testing.T) {
	t.Parallel()

	m, err := Parse("/workspace=/Users/jason/app")
	require.NoError(t, err)

	t.Run("rewrites targeted fields and preserves immutability", func(t *testing.T) {
		t.Parallel()
		changedFiles := []any{"/workspace/a.go", "internal/rel.go", 42}
		ptr1 := map[string]any{"key": "/workspace/b.go", "note": "keep"}
		ptr2 := map[string]any{"key": "internal/c.go", "note": "relative"}
		pointers := []any{ptr1, ptr2}
		args := map[string]any{
			"project_path":  "/workspace",
			"path":          "/workspace/dir",
			"file":          "/workspace/main.go",
			"path_prefix":   "/workspace/pkg",
			"changed_files": changedFiles,
			"pointers":      pointers,
			"other":         "/workspace/untouched",
		}

		got := m.RewriteArgs(args)
		assert.Equal(t, "/Users/jason/app", got["project_path"])
		assert.Equal(t, "/Users/jason/app/dir", got["path"])
		assert.Equal(t, "/Users/jason/app/main.go", got["file"])
		assert.Equal(t, "/Users/jason/app/pkg", got["path_prefix"])
		assert.Equal(t, []any{"/Users/jason/app/a.go", "internal/rel.go", 42}, got["changed_files"])
		assert.Equal(t, []any{
			map[string]any{"key": "/Users/jason/app/b.go", "note": "keep"},
			map[string]any{"key": "internal/c.go", "note": "relative"},
		}, got["pointers"])
		assert.Equal(t, "/workspace/untouched", got["other"])

		// Verify caller inputs were never mutated.
		assert.Equal(t, "/workspace", args["project_path"])
		assert.Equal(t, "/workspace/a.go", changedFiles[0])
		assert.Equal(t, "/workspace/b.go", ptr1["key"])
	})

	t.Run("leaves relative path_prefix untouched and handles typed slices", func(t *testing.T) {
		t.Parallel()
		changed := []string{"/workspace/x.go", "rel/y.go"}
		ptrs := []map[string]any{
			{"key": "/workspace/p.go"},
			{"key": "rel/q.go"},
		}
		args := map[string]any{
			"project_path":  "/workspace",
			"path_prefix":   "internal/mcp",
			"changed_files": changed,
			"pointers":      ptrs,
		}

		got := m.RewriteArgs(args)
		assert.Equal(t, "internal/mcp", got["path_prefix"])
		assert.Equal(t, []string{"/Users/jason/app/x.go", "rel/y.go"}, got["changed_files"])
		assert.Equal(t, []map[string]any{
			{"key": "/Users/jason/app/p.go"},
			{"key": "rel/q.go"},
		}, got["pointers"])

		assert.Equal(t, "/workspace/x.go", changed[0])
		assert.Equal(t, "/workspace/p.go", ptrs[0]["key"])
	})
}

func TestRewriteText(t *testing.T) {
	t.Parallel()

	m, err := Parse("/workspace=/Users/jason/app,/sub=/Users/jason/app/sub")
	require.NoError(t, err)

	tests := []struct {
		name string
		in   string
		want string
	}{
		{
			name: "empty",
			in:   "",
			want: "",
		},
		{
			name: "exact start to EOF",
			in:   "/Users/jason/app",
			want: "/workspace",
		},
		{
			name: "nested longest host first",
			in:   "/Users/jason/app/sub/file.go and /Users/jason/app/root.go",
			want: "/sub/file.go and /workspace/root.go",
		},
		{
			name: "rejects partial suffix match",
			in:   "/Users/jason/app2/file.go /Users/jason/apple",
			want: "/Users/jason/app2/file.go /Users/jason/apple",
		},
		{
			name: "rejects path prefix before host",
			in:   "/tmp/Users/jason/app/file.go foo/Users/jason/app",
			want: "/tmp/Users/jason/app/file.go foo/Users/jason/app",
		},
		{
			name: "json object and escaped json string",
			in:   `{"path":"/Users/jason/app/main.go","root":"/Users/jason/app","escaped":"\"/Users/jason/app\""}`,
			want: `{"path":"/workspace/main.go","root":"/workspace","escaped":"\"/workspace\""}`,
		},
		{
			name: "markdown headings and inline code",
			in:   "### /Users/jason/app/main.go:10-20 func Run\n###/Users/jason/app\nSee `/Users/jason/app/README.md`",
			want: "### /workspace/main.go:10-20 func Run\n###/workspace\nSee `/workspace/README.md`",
		},
		{
			name: "delimiters and brackets",
			in:   "(/Users/jason/app),[/Users/jason/app/a],{/Users/jason/app},key=/Users/jason/app,'/Users/jason/app',dir:/Users/jason/app\t\r\n",
			want: "(/workspace),[/workspace/a],{/workspace},key=/workspace,'/workspace',dir:/workspace\t\r\n",
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			t.Parallel()
			assert.Equal(t, tt.want, m.RewriteText(tt.in))
		})
	}

	t.Run("single pass avoids double rewrite when guest contains host", func(t *testing.T) {
		t.Parallel()
		overlap, err := Parse("/Users/jason/app/guest=/Users/jason/app")
		require.NoError(t, err)
		assert.Equal(t, `{"p":"/Users/jason/app/guest/a.go"}`, overlap.RewriteText(`{"p":"/Users/jason/app/a.go"}`))
	})
}
