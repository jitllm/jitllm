package testmodels

import (
	"crypto/sha256"
	"encoding/hex"
	"errors"
	"fmt"
	"io"
	"net/http"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

// FetchedEnv names the directory fetched artifacts are kept in. Unset, it is
// fetched/ inside Dir.
const FetchedEnv = "JITLLM_FETCHED"

// FetchedDir is where Fetched and Kept keep what they fetch.
func FetchedDir() string {
	if d := strings.TrimSpace(os.Getenv(FetchedEnv)); d != "" {
		return d
	}
	return filepath.Join(Dir(), "fetched")
}

// maxFetched bounds what one fetch reads (RULE 9: the size is the network's
// claim). The table's largest file is a few MB.
const maxFetched = 64 << 20

// Fetched is the path of a public artifact a test reads: a file its
// publisher serves, named in the artifacts table by URL and sha256 (Kept).
func Fetched(t testing.TB, name string) string {
	t.Helper()
	a, ok := artifact(name)
	if !ok {
		t.Fatalf("%s is not in internal/testmodels' artifacts table: add its URL and sha256", name)
	}
	return Kept(t, a.name, a.sha256, a.url, func() ([]byte, error) { return get(a.url) })
}

// FetchedPath is Fetched for a caller with no test to fail: the error says
// why the path is not the artifact.
func FetchedPath(name string) (string, error) {
	a, ok := artifact(name)
	if !ok {
		return "", fmt.Errorf("%s is not in internal/testmodels' artifacts table: add its URL and sha256", name)
	}
	return keptPath(a.name, a.sha256, a.url, func() ([]byte, error) { return get(a.url) })
}

// ReadFetched is the bytes of Fetched(t, name).
func ReadFetched(t testing.TB, name string) []byte {
	t.Helper()
	b, err := os.ReadFile(Fetched(t, name))
	if err != nil {
		t.Fatal(err)
	}
	return b
}

// Kept is the path of name inside FetchedDir, held to sha256. A copy already
// there is used when its sha256 is the pinned one and refused by name when it
// is not. A missing one is fetch's bytes, checked against the pin before they
// are kept; origin says where they come from in a message. A fetch that fails
// is a missing artefact (Missing); in the model-free run nothing is fetched.
func Kept(t testing.TB, name, sum, origin string, fetch func() ([]byte, error)) string {
	t.Helper()
	p, err := keptPath(name, sum, origin, fetch)
	switch {
	case err == nil:
		return p
	case errors.Is(err, errNotTheArtifact):
		t.Fatal(err)
	case Free():
		t.Skipf("%s is not in %s, and the model-free run fetches nothing", name, FetchedDir())
	default:
		Missing(t, "ARTIFACT MISSING: %s: %v (set %s to a directory holding it)", name, err, FetchedEnv)
	}
	return p
}

// errNotTheArtifact is what a copy whose bytes are not the pinned ones wraps.
const errNotTheArtifact fetchError = "the copy is not the artifact"

type fetchError string

func (e fetchError) Error() string { return string(e) }

func keptPath(name, sum, origin string, fetch func() ([]byte, error)) (string, error) {
	p := filepath.Join(FetchedDir(), filepath.FromSlash(name))
	err := held(p, sum, origin)
	if err == nil || !os.IsNotExist(err) {
		return p, err
	}
	if Free() {
		return p, fmt.Errorf("%s is not in %s, and the model-free run fetches nothing", name, FetchedDir())
	}
	b, err := fetch()
	if err == nil {
		err = keep(p, b, sum, origin)
	}
	return p, err
}

// held checks the copy at p against sum: nil when it is the artifact, an
// os.IsNotExist error when there is none, and an error naming both hashes
// when it is some other file.
func held(p, sum, origin string) error {
	f, err := os.Open(p)
	if err != nil {
		return err
	}
	defer f.Close()
	h := sha256.New()
	if _, err := io.Copy(h, f); err != nil {
		return err
	}
	if got := hex.EncodeToString(h.Sum(nil)); got != sum {
		return fmt.Errorf("%s: sha256 %s, the table pins %s (%s): %w", p, got, sum, origin, errNotTheArtifact)
	}
	return nil
}

// keep writes b at p once its sha256 is sum, through a temporary file of its
// own: two test processes fetching one artifact each land a whole file, and a
// half one never carries the name.
func keep(p string, b []byte, sum, origin string) error {
	if got := sha256.Sum256(b); hex.EncodeToString(got[:]) != sum {
		return fmt.Errorf("%s gave sha256 %x, the table pins %s: %w", origin, got, sum, errNotTheArtifact)
	}
	if err := os.MkdirAll(filepath.Dir(p), 0o755); err != nil {
		return err
	}
	f, err := os.CreateTemp(filepath.Dir(p), filepath.Base(p)+".part*")
	if err != nil {
		return err
	}
	defer os.Remove(f.Name())
	if _, err := f.Write(b); err != nil {
		f.Close()
		return err
	}
	if err := f.Close(); err != nil {
		return err
	}
	return os.Rename(f.Name(), p)
}

func get(url string) ([]byte, error) {
	resp, err := http.Get(url)
	if err != nil {
		return nil, err
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		return nil, fmt.Errorf("GET %s: %s", url, resp.Status)
	}
	b, err := io.ReadAll(io.LimitReader(resp.Body, maxFetched+1))
	if err != nil {
		return nil, err
	}
	if len(b) > maxFetched {
		return nil, fmt.Errorf("GET %s: more than %d bytes", url, maxFetched)
	}
	return b, nil
}
