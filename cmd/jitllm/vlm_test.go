package main

import (
	"image"
	"image/png"
	"os"
	"path/filepath"
	"regexp"
	"strconv"
	"strings"
	"testing"
	"time"

	"github.com/jitllm/jitllm/engine"
	"github.com/jitllm/jitllm/engine/device/gpu"
	"github.com/jitllm/jitllm/sched"
)

// TestImageRunsThroughThePictureInput runs `jitllm run -image` on SmolVLM-256M, on
// the CPU device, completed by its chat template, and with a cached prefix:
// the coloured quadrants and yellow disc are described by the disc's colour,
// and a blank grey picture is not -- a projector wired to nothing still answers
// fluently, so the blank is the violation.
func TestImageRunsThroughThePictureInput(t *testing.T) {
	path := modelPath(t, "SmolVLM-256M-Instruct-Q8_0-vlm.jlm")
	pic := filepath.Join("..", "..", "engine", "testdata", "quad-and-disc.png")
	if _, err := os.Stat(pic); err != nil {
		t.Fatalf("IMAGE MISSING: %v", err)
	}
	blank := filepath.Join(t.TempDir(), "blank.png")
	g := image.NewGray(image.Rect(0, 0, 384, 384))
	for i := range g.Pix {
		g.Pix[i] = 128
	}
	f, err := os.Create(blank)
	if err != nil {
		t.Fatal(err)
	}
	if err := png.Encode(f, g); err != nil {
		t.Fatal(err)
	}
	f.Close()
	ask := func(img, cache string) string {
		t.Helper()
		out, stderr, err := capture(t, func() error {
			return run(path, "Describe this image in one sentence.", 32, 0, "cpu", -1, sched.Mem{}, 1<<30, gpu.KeepFree{}, false, false,
				false, false, &engine.Sampler{}, mediaSpec{image: img}, nil, nil, cache, 0, 0, nil, nil)
		})
		if err != nil {
			t.Fatalf("run -image %s: %v\n%s", img, err, stderr)
		}
		return strings.ToLower(out)
	}
	got := ask(pic, "")
	none := ask(blank, "")
	t.Logf("picture %q", got)
	t.Logf("blank   %q", none)
	if !strings.Contains(got, "yellow") {
		t.Errorf("the description does not name the yellow disc: %q", got)
	}
	if strings.Contains(none, "yellow") {
		t.Errorf("a blank picture is yellow too (%q): the picture is not what answered", none)
	}
	// The same through a prompt cache, written by one run and read by the
	// next: the run restored past the picture answers as the uncached run did.
	dir := t.TempDir()
	if first := ask(pic, dir); first != got {
		t.Errorf("a cached run's first answer %q differs from the uncached %q", first, got)
	}
	if again := ask(pic, dir); again != got {
		t.Errorf("a run restored past the picture answers %q, not %q", again, got)
	}
}

// TestSpeedTimesAPictureRequest: `speed -ttft -image` times a request that
// carries a picture, its rows among the prompt's positions, and prints the
// line a board reads. A model that sees no picture, and -image without
// -ttft, are refused rather than timed as text.
func TestSpeedTimesAPictureRequest(t *testing.T) {
	path := modelPath(t, "SmolVLM-256M-Instruct-Q8_0-vlm.jlm")
	pic := filepath.Join("..", "..", "engine", "testdata", "quad-and-disc.png")
	if _, err := os.Stat(pic); err != nil {
		t.Fatalf("IMAGE MISSING: %v", err)
	}
	stdout, stderr, err := capture(t, func() error {
		return speedCmd(time.Now(), []string{"-devices", "cpu", "-p", "8", "-r", "2", "-ttft", "-image", pic, path})
	})
	if err != nil {
		t.Fatalf("speed -ttft -image: %v\n%s", err, stderr)
	}
	rate := `[0-9]+\.[0-9]{2}`
	line := regexp.MustCompile(`(?m)^ttft ([0-9]+) tok   cold [0-9.]+ ms \(open to the first prompt's token\)   warm ` +
		rate + ` / ` + rate + ` ms \(median [0-9.]+, a fresh session\)$`)
	m := line.FindStringSubmatch(stdout)
	if m == nil {
		t.Fatalf("speed -ttft -image printed no ttft line:\n%s", stdout)
	}
	rows := regexp.MustCompile(`(?m)^ttft picture .*: ([0-9]+) of the ([0-9]+) positions are its rows$`).FindStringSubmatch(stdout)
	if rows == nil {
		t.Fatalf("speed -ttft -image printed no picture line:\n%s", stdout)
	}
	if picRows := mustAtoi(t, rows[1]); picRows == 0 || rows[2] != m[1] || picRows >= mustAtoi(t, m[1]) {
		t.Errorf("the picture is %s of %s positions, the request %s: no picture reached the prompt", rows[1], rows[2], m[1])
	}
	text := modelPath(t, "stories260K.jlm")
	for _, tc := range []struct {
		args []string
		want string
	}{
		{[]string{"-devices", "cpu", "-p", "8", "-r", "1", "-ttft", "-image", pic, text}, "does not accept images"},
		{[]string{"-devices", "cpu", "-p", "8", "-r", "1", "-image", pic, path}, "needs -ttft"},
	} {
		_, _, err := capture(t, func() error { return speedCmd(time.Now(), tc.args) })
		if err == nil || !strings.Contains(err.Error(), tc.want) {
			t.Errorf("speed %v: %v, want an error naming %q", tc.args, err, tc.want)
		}
	}
}

func mustAtoi(t *testing.T, s string) int {
	t.Helper()
	n, err := strconv.Atoi(s)
	if err != nil {
		t.Fatal(err)
	}
	return n
}
