package localserver

import (
	"context"
	"errors"
	"net/http"
	"net/http/httptest"
	"os"
	"testing"
	"time"
)

// TestModelsDirFollowsEachSystem: one default per system, each that
// system's convention, and JITLLM_MODELS over all of them.
func TestModelsDirFollowsEachSystem(t *testing.T) {
	// Each system's paths in its own spelling, whatever host runs the test.
	for _, c := range []struct {
		goos, data, home, local, want string
	}{
		{"linux", "", "/h", "", "/h/.local/share/jitllm/models"},
		{"linux", "/xdg", "/h", "", "/xdg/jitllm/models"},
		{"linux", "relative", "/h", "", "/h/.local/share/jitllm/models"},
		{"freebsd", "/xdg", "/h", "", "/xdg/jitllm/models"},
		{"darwin", "/xdg", "/h", "", "/h/Library/Application Support/jitllm/models"},
		{"windows", "", `C:\Users\h`, `C:\Users\h\AppData\Local`, `C:\Users\h\AppData\Local\jitllm\models`},
		{"windows", "", `C:\Users\h`, "", `C:\Users\h\AppData\Local\jitllm\models`},
	} {
		got := ModelsDirFor(c.goos, c.data, c.home, c.local)
		if got != c.want {
			t.Errorf("%s data=%q local=%q: %q, want %q", c.goos, c.data, c.local, got, c.want)
		}
	}
	if got := ModelsDir("/explicit", "/xdg"); got != "/explicit" {
		t.Errorf("JITLLM_MODELS set: %q", got)
	}
}

// TestSearchDirsFindsTheLegacyFolder: ./models is still searched, after the
// new folder, and only when it exists.
func TestSearchDirsFindsTheLegacyFolder(t *testing.T) {
	t.Chdir(t.TempDir())
	if d := SearchDirs("/new"); len(d) != 1 {
		t.Fatalf("no ./models: %v", d)
	}
	if err := os.Mkdir(LegacyDir, 0o755); err != nil {
		t.Fatal(err)
	}
	if d := SearchDirs("/new"); len(d) != 2 || d[1] != LegacyDir {
		t.Fatalf("with ./models: %v", d)
	}
	if d := SearchDirs(LegacyDir); len(d) != 1 {
		t.Fatalf("./models as the primary is not listed twice: %v", d)
	}
}

// TestProbeTellsAbsentFromIncompatible.
func TestProbeTellsAbsentFromIncompatible(t *testing.T) {
	serve := func(body string) *httptest.Server {
		return httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			if r.URL.Path != "/v1/capabilities" {
				http.NotFound(w, r)
				return
			}
			w.Write([]byte(body))
		}))
	}
	ok := serve(`{"schema":1,"server_api":1,"build":{"version":"v1"}}`)
	defer ok.Close()
	if in, err := Probe(context.Background(), ok.URL); err != nil || in.Version != "v1" {
		t.Fatalf("a jitllmd: %+v %v", in, err)
	}
	newer := serve(`{"schema":1,"server_api":2}`)
	defer newer.Close()
	if _, err := Probe(context.Background(), newer.URL); !errors.Is(err, ErrIncompatible) {
		t.Fatalf("API 2: %v, want ErrIncompatible", err)
	}
	other := serve(`{"hello":1}`)
	defer other.Close()
	if _, err := Probe(context.Background(), other.URL); err == nil || errors.Is(err, ErrIncompatible) {
		t.Fatalf("not a jitllmd: %v", err)
	}
}

// TestProbeWaitsForASlowAnswer: a jitllmd that takes the connection and
// answers after ConnectWait is there, not absent.
func TestProbeWaitsForASlowAnswer(t *testing.T) {
	s := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		time.Sleep(ConnectWait + time.Second)
		w.Write([]byte(`{"schema":1,"server_api":1,"build":{"version":"slow"}}`))
	}))
	defer s.Close()
	if in, err := Probe(context.Background(), s.URL); err != nil || in.Version != "slow" {
		t.Fatalf("a slow jitllmd: %+v %v", in, err)
	}
}
