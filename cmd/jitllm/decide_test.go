package main

import (
	"bytes"
	"encoding/json"
	"os"
	"path/filepath"
	"regexp"
	"strings"
	"testing"

	"github.com/jitllm/jitllm/engine"
	"github.com/jitllm/jitllm/model"

	"github.com/jitllm/jitllm/internal/testmodels"
)

// TestDecideRestoresThePrefix runs `jitllm decide -lines` over the same
// request twice and holds each response line to what a Decider with no store
// writes, byte for byte. The questions share the template's preamble and the
// state, so the first request restores it for every question after its
// first; between requests the store keeps what the last prompt holds, so
// the second restores more.
func TestDecideRestoresThePrefix(t *testing.T) {
	path := modelPath(t, filepath.Join("openjev", "tinyopenjev-for-testing-Q8_0.jlm"))
	raw, err := os.ReadFile(testmodels.Ref(t, "engine/testdata/decision/support.json"))
	if err != nil {
		t.Fatal(err)
	}
	var line bytes.Buffer
	if err := json.Compact(&line, raw); err != nil {
		t.Fatal(err)
	}

	m, err := model.Open(path)
	if err != nil {
		t.Fatal(err)
	}
	in, err := engine.NewInstance(m, 8192)
	if err != nil {
		m.Close()
		t.Fatal(err)
	}
	d, err := engine.NewDecider(in)
	if err != nil {
		t.Fatal(err)
	}
	_, state, qs, err := engine.ParseDecisionRequest(line.Bytes())
	if err != nil {
		t.Fatal(err)
	}
	ans, err := d.Decide(state, qs)
	if err != nil {
		t.Fatal(err)
	}
	want := string(d.DecisionResponse(path, qs, ans))
	in.Close()
	m.Close()

	stdin := filepath.Join(t.TempDir(), "requests")
	if err := os.WriteFile(stdin, []byte(line.String()+"\n"+line.String()+"\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	f, err := os.Open(stdin)
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	old := os.Stdin
	os.Stdin = f
	defer func() { os.Stdin = old }()
	stdout, stderr, err := capture(t, func() error {
		return decideCmd([]string{"-lines", "-devices", "cpu", path})
	})
	if err != nil {
		t.Fatalf("decide: %v\n%s", err, stderr)
	}
	got := strings.Split(strings.TrimSuffix(stdout, "\n"), "\n")
	if len(got) != 2 {
		t.Fatalf("%d response lines for 2 requests:\n%s", len(got), stdout)
	}
	for i, g := range got {
		if g != want {
			t.Fatalf("request %d: the response is not the Decider's:\n got %s\nwant %s", i, g, want)
		}
	}
	var restored []int
	for _, s := range regexp.MustCompile(`tokens \((\d+) restored\)`).FindAllStringSubmatch(stderr, -1) {
		restored = append(restored, atoi(t, s[1]))
	}
	if len(restored) != 2 {
		t.Fatalf("%d restore counts for 2 requests:\n%s", len(restored), stderr)
	}
	if restored[0] == 0 || restored[1] <= restored[0] {
		t.Fatalf("restored %v tokens: the questions' shared prefix was not found\n%s", restored, stderr)
	}
	t.Logf("restored %d tokens in the first request, %d in the same again", restored[0], restored[1])
}
