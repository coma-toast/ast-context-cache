package httpguard

import (
	"context"
	"crypto/hmac"
	"crypto/sha256"
	"crypto/subtle"
	"encoding/base64"
	"html/template"
	"net"
	"net/http"
	"slices"
	"strings"
	"sync/atomic"
	"time"

	"github.com/coma-toast/dragonfly/internal/instance"
)

// SessionCookieName is the name of the session cookie, scoped per instance.
// It is initialized to the default value and updated via SetCookieScope.
var SessionCookieName = "astcache_session"

const (
	// LoginPath serves the dashboard login form (GET) and accepts the access token (POST).
	LoginPath = "/login"

	sessionMessage      = "astcache_session/v1"
	sessionMaxAge       = 30 * 24 * time.Hour
	loginTokenField     = "token"
	loginMaxBodyBytes   = 4 << 10
	dashboardHome       = "/dashboard/"
	unauthorizedBody    = `{"error":"unauthorized"}`
	mcpUnauthorizedBody = `{"jsonrpc":"2.0","error":{"code":-32001,"message":"unauthorized"}}`
	loginWrongToken     = "That token is not valid."
)

// tokenState is the configured access token and the session cookie value derived from it.
type tokenState struct {
	token   string
	session string
}

// access is nil while no token is configured, which leaves every client unauthenticated.
var access atomic.Pointer[tokenState]

// loginFailureDelay slows down guessing through the login form; tests set it to zero.
var loginFailureDelay = 500 * time.Millisecond

var loginPage = template.Must(template.New("login").Parse(loginHTML))

// SetAccessToken sets the token non-loopback clients must present; "" disables the
// requirement. Rotating it invalidates every session cookie issued for the old token.
func SetAccessToken(token string) {
	token = strings.TrimSpace(token)
	if token == "" {
		access.Store(nil)
		return
	}
	access.Store(&tokenState{token: token, session: sessionValue(token)})
}

// TokenRequired reports whether an access token is configured.
func TokenRequired() bool {
	return access.Load() != nil
}

// IsLoopbackRemote reports whether remoteAddr (an http.Request.RemoteAddr) is a
// loopback IP. Anything unparseable counts as remote, so it must authenticate.
func IsLoopbackRemote(remoteAddr string) bool {
	h, _, err := net.SplitHostPort(remoteAddr)
	if err != nil {
		h = remoteAddr
	}
	ip := net.ParseIP(h)
	return ip != nil && ip.IsLoopback()
}

// unixSocketContextKey marks requests accepted on a local Unix domain socket.
type contextKey int

const unixSocketContextKey contextKey = iota

// WithUnixSocket returns a child of ctx marked as arriving over a local Unix domain socket.
func WithUnixSocket(ctx context.Context) context.Context {
	if ctx == nil {
		ctx = context.Background()
	}
	return context.WithValue(ctx, unixSocketContextKey, true)
}

// IsUnixSocket reports whether r arrived over a local Unix domain socket.
func IsUnixSocket(r *http.Request) bool {
	if r == nil {
		return false
	}
	v, _ := r.Context().Value(unixSocketContextKey).(bool)
	return v
}

// WrapUnixSocket marks every request passed to next as arriving over a local Unix domain socket.
func WrapUnixSocket(next http.Handler) http.Handler {
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		next.ServeHTTP(w, r.WithContext(WithUnixSocket(r.Context())))
	})
}

// Authorized reports whether r may proceed: no token is configured, r comes from a
// local Unix domain socket or loopback address, or it carries "Authorization: Bearer <token>"
// or a valid session cookie.
func Authorized(r *http.Request) bool {
	st := access.Load()
	if st == nil || IsUnixSocket(r) || IsLoopbackRemote(r.RemoteAddr) {
		return true
	}
	if tok, ok := bearerToken(r); ok && tokenEqual(tok, st.token) {
		return true
	}
	c, err := r.Cookie(SessionCookieName)
	return err == nil && tokenEqual(c.Value, st.session)
}

// RequireMCPAuth enforces the access token on every path of the MCP port except
// exempt ones (the health probe), answering a JSON-RPC 401 with code -32001.
func RequireMCPAuth(next http.Handler, exempt ...string) http.Handler {
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if !slices.Contains(exempt, r.URL.Path) && !Authorized(r) {
			logger.Warn("Rejected unauthenticated MCP request", "method", r.Method, "path", r.URL.Path, "remote", r.RemoteAddr)
			writeUnauthorized(w, mcpUnauthorizedBody)
			return
		}
		next.ServeHTTP(w, r)
	})
}

// legacyCookieName is the original shared session cookie. It is expired on
// login/logout and whenever the scope rotates, so two instances on one host
// never read each other's session.
const legacyCookieName = "astcache_session"

// SetCookieScope updates the session cookie name to scope it per instance.
// The scope should be a short string like "jd" or "slide" or a hash prefix.
// Format: astcache_session_<scope>
func SetCookieScope(scope string) {
	SessionCookieName = instance.CookieName(scope)
}

// RotateCookieScope moves the session to the cookie for newScope, carrying over
// the request's current session value when it is valid, and expiring the old
// scoped cookie. Call it after the instance name changes so the user stays
// logged in under the new cookie name.
func RotateCookieScope(w http.ResponseWriter, r *http.Request, newScope string) {
	old := SessionCookieName
	var carried string
	if c, err := r.Cookie(old); err == nil {
		if st := access.Load(); st != nil && tokenEqual(c.Value, st.session) {
			carried = c.Value
		}
	}
	SetCookieScope(newScope)
	if carried != "" {
		setSessionCookie(w, r, SessionCookieName, carried)
	}
	if old != SessionCookieName {
		expireCookie(w, legacyCookieName)
		expireCookie(w, old)
	}
}

// instanceName holds the resolved instance name for use in the login page.
var instanceName string

// SetInstanceName sets the instance name used in the login page title.
func SetInstanceName(name string) {
	instanceName = name
}

// HandleLogin serves the dashboard login form. A POST with the right token sets the
// session cookie and redirects to the dashboard; a wrong one re-renders the form
// after a short delay. Without a configured token, or for a client that is already
// authorized, both methods just redirect to the dashboard.
func HandleLogin(w http.ResponseWriter, r *http.Request) {
	switch r.Method {
	case http.MethodGet, http.MethodHead:
		if Authorized(r) {
			http.Redirect(w, r, dashboardHome, http.StatusSeeOther)
			return
		}
		renderLogin(w, http.StatusOK, "", instanceName)
	case http.MethodPost:
		postLogin(w, r)
	default:
		w.Header().Set("Allow", "GET, POST")
		http.Error(w, "method not allowed", http.StatusMethodNotAllowed)
	}
}

func postLogin(w http.ResponseWriter, r *http.Request) {
	st := access.Load()
	if st == nil {
		http.Redirect(w, r, dashboardHome, http.StatusSeeOther)
		return
	}
	r.Body = http.MaxBytesReader(w, r.Body, loginMaxBodyBytes)
	if err := r.ParseForm(); err != nil || !tokenEqual(strings.TrimSpace(r.PostForm.Get(loginTokenField)), st.token) {
		logger.Warn("Rejected dashboard login", "remote", r.RemoteAddr)
		time.Sleep(loginFailureDelay)
		renderLogin(w, http.StatusUnauthorized, loginWrongToken, instanceName)
		return
	}
	setSessionCookie(w, r, SessionCookieName, st.session)
	// Expire the legacy shared cookie so a login on one instance does not
	// leave a session the other instance on the same host would accept.
	if SessionCookieName != legacyCookieName {
		expireCookie(w, legacyCookieName)
	}
	logger.Info("Dashboard login", "remote", r.RemoteAddr)
	http.Redirect(w, r, dashboardHome, http.StatusSeeOther)
}

func setSessionCookie(w http.ResponseWriter, r *http.Request, name, value string) {
	http.SetCookie(w, &http.Cookie{
		Name:     name,
		Value:    value,
		Path:     "/",
		MaxAge:   int(sessionMaxAge.Seconds()),
		HttpOnly: true,
		Secure:   r.TLS != nil,
		SameSite: http.SameSiteStrictMode,
	})
}

func expireCookie(w http.ResponseWriter, name string) {
	http.SetCookie(w, &http.Cookie{
		Name:   name,
		Value:  "",
		Path:   "/",
		MaxAge: -1,
	})
}

// renderLogin renders the login page with the given status and optional error message.
// If instanceName is provided, it is used in the page title for scoping.
func renderLogin(w http.ResponseWriter, status int, errMsg string, instanceName string) {
	h := w.Header()
	h.Set("Content-Type", "text/html; charset=utf-8")
	h.Set("Cache-Control", "no-store")
	h.Set("X-Frame-Options", "DENY")
	h.Set("Content-Security-Policy", "default-src 'none'; style-src 'unsafe-inline'; form-action 'self'; frame-ancestors 'none'")
	w.WriteHeader(status)
	if err := loginPage.Execute(w, map[string]interface{}{
		"Error":        errMsg,
		"Field":        loginTokenField,
		"Action":       LoginPath,
		"InstanceName": instanceName,
	}); err != nil {
		logger.Warn("Failed to render login page", "error", err)
	}
}

// HandleLogout clears the session cookie and redirects to the login page.
func HandleLogout(w http.ResponseWriter, r *http.Request) {
	expireCookie(w, SessionCookieName)
	// Also clear the legacy shared cookie if it exists
	expireCookie(w, legacyCookieName)
	http.Redirect(w, r, LoginPath, http.StatusSeeOther)
}

// denyDashboard answers an unauthenticated dashboard request: browsers navigating to
// a page are sent to the login form, while API, WebSocket and metrics calls get 401.
func denyDashboard(w http.ResponseWriter, r *http.Request) {
	if wantsHTML(r) {
		http.Redirect(w, r, LoginPath, http.StatusSeeOther)
		return
	}
	logger.Warn("Rejected unauthenticated dashboard request", "method", r.Method, "path", r.URL.Path, "remote", r.RemoteAddr)
	writeUnauthorized(w, unauthorizedBody)
}

func wantsHTML(r *http.Request) bool {
	if (r.Method != http.MethodGet && r.Method != http.MethodHead) || isStateChanging(r) {
		return false
	}
	p := r.URL.Path
	return !strings.HasPrefix(p, "/api/") && p != "/ws" && p != "/metrics"
}

func writeUnauthorized(w http.ResponseWriter, body string) {
	w.Header().Set("Content-Type", "application/json")
	w.Header().Set("WWW-Authenticate", `Bearer realm="ast-context-cache"`)
	w.WriteHeader(http.StatusUnauthorized)
	_, _ = w.Write([]byte(body))
}

func bearerToken(r *http.Request) (string, bool) {
	scheme, tok, ok := strings.Cut(r.Header.Get("Authorization"), " ")
	if !ok || !strings.EqualFold(scheme, "bearer") {
		return "", false
	}
	tok = strings.TrimSpace(tok)
	return tok, tok != ""
}

// sessionValue derives the cookie value from token, so the cookie never holds the
// token itself and changes whenever the token does.
func sessionValue(token string) string {
	mac := hmac.New(sha256.New, []byte(token))
	mac.Write([]byte(sessionMessage))
	return base64.RawURLEncoding.EncodeToString(mac.Sum(nil))
}

// tokenEqual compares in constant time. Hashing both sides first gives equal-length
// inputs, so the time taken doesn't reveal the expected token's length either.
func tokenEqual(got, want string) bool {
	a, b := sha256.Sum256([]byte(got)), sha256.Sum256([]byte(want))
	return subtle.ConstantTimeCompare(a[:], b[:]) == 1
}

const loginHTML = `<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="color-scheme" content="light dark">
<link rel="icon" href="/dashboard/favicon">
<title>{{if .InstanceName}}{{.InstanceName}} · Dragonfly login{{else}}Dragonfly login{{end}}</title>
<style>
:root { color-scheme: light dark; --bg: #f6f8fa; --card: #ffffff; --fg: #1f2328; --muted: #59636e; --border: #d1d9e0; --accent: #0969da; --err: #d1242f; }
@media (prefers-color-scheme: dark) { :root { --bg: #0d1117; --card: #161b22; --fg: #e6edf3; --muted: #9198a1; --border: #30363d; --accent: #4493f8; --err: #f85149; } }
* { box-sizing: border-box; }
body { margin: 0; min-height: 100vh; display: flex; align-items: center; justify-content: center; padding: 16px; background: var(--bg); color: var(--fg); font: 15px/1.5 system-ui, -apple-system, "Segoe UI", sans-serif; }
form { width: 100%; max-width: 380px; background: var(--card); border: 1px solid var(--border); border-radius: 10px; padding: 24px; }
.brand { display: flex; align-items: center; gap: 10px; margin: 0 0 8px; }
h1 { margin: 0; font-size: 19px; font-family: Georgia, "Iowan Old Style", serif; }
p { margin: 0 0 16px; color: var(--muted); font-size: 13px; }
label { display: block; font-size: 13px; margin-bottom: 6px; }
input { width: 100%; padding: 8px 10px; border-radius: 6px; border: 1px solid var(--border); background: var(--bg); color: var(--fg); font: inherit; }
button { margin-top: 16px; width: 100%; padding: 8px 12px; border: 0; border-radius: 6px; background: var(--accent); color: #fff; font: inherit; font-weight: 600; cursor: pointer; }
.err { color: var(--err); margin: 0 0 12px; font-size: 13px; }
</style>
</head>
<body>
<form method="post" action="{{.Action}}">
<div class="brand">
<svg width="30" height="30" viewBox="0 0 48 48" aria-hidden="true">
  <rect x="2.5" y="2.5" width="43" height="43" rx="11" fill="#142c26" stroke="#ddb968" stroke-width="2"/>
  <path d="M22.2 18.2C16.2 14 9 14.2 8.6 17.4 8.2 20.6 15.2 22 22.2 20Z" fill="#4cb8a8"/>
  <path d="M25.8 18.2C31.8 14 39 14.2 39.4 17.4 39.8 20.6 32.8 22 25.8 20Z" fill="#4cb8a8"/>
  <path d="M22.4 20.8C16.6 21.4 10.6 23.4 11 26.2 11.5 29 17.4 27.6 22.6 22.6Z" fill="#2e847c"/>
  <path d="M25.6 20.8C31.4 21.4 37.4 23.4 37 26.2 36.5 29 30.6 27.6 25.4 22.6Z" fill="#2e847c"/>
  <circle cx="24" cy="14" r="1.9" fill="#f0d898"/>
  <path d="M22.7 17.2C22.7 16.4 25.3 16.4 25.3 17.2L24.5 36.6C24.3 37.8 23.7 37.8 23.5 36.6Z" fill="#f0d898"/>
</svg>
<h1>{{if .InstanceName}}{{.InstanceName}} · Dragonfly{{else}}Dragonfly{{end}}</h1>
</div>
<p>This server requires an access token for remote connections.</p>
{{if .Error}}<div class="err" role="alert">{{.Error}}</div>{{end}}
<label for="token">Access token</label>
<input id="token" name="{{.Field}}" type="password" autocomplete="current-password" autofocus required>
<button type="submit">Sign in</button>
</form>
</body>
</html>
`
