//go:build linux

package engine

import (
	"image"
	"image/png"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/jitllm/jitllm/common/session"
	"github.com/jitllm/jitllm/internal/testmodels"
	"github.com/jitllm/jitllm/internal/testmodels/fresh"
)

// A picture attached in the app must reach the model as the picture.
//
// It runs the engine as the screen drives it (session.ChatMessages carrying a
// path, the worker encoding with the picture input and prefilling spans), which
// model.TestAPictureInputSeesThePicture does not cover. A blank picture runs
// beside it, because a picture input wired to nothing still answers fluently.
func TestAnAttachedPictureReachesTheModel(t *testing.T) {
	pictureModel := testmodels.Path("SmolVLM-256M-Instruct-Q8_0-vlm.jlm")
	fresh.Must(t, pictureModel)
	if _, err := os.Stat(pictureModel); err != nil {
		testmodels.Missing(t, "MODEL MISSING: %v (set JITLLM_MODELS to the model directory) -- this gate proved nothing", err)
	}
	pic := filepath.Join("..", "..", "engine", "testdata", "quad-and-disc.png")
	if _, err := os.Stat(pic); err != nil {
		t.Fatalf("IMAGE MISSING: %v", err)
	}
	blank := filepath.Join(t.TempDir(), "blank.png")
	writeGrey(t, blank, 384)
	// A private cache folder: the prefix cache outlives the process, and pages
	// an earlier run left would restore this test's prompts whole, the picture input
	// running for none of them.
	t.Setenv("XDG_CACHE_HOME", t.TempDir())

	sh := newTestShell()
	st := sh.Store
	e := New(sh, sh.state())
	defer e.Close()
	e.Load(pictureModel)
	pump(t, sh, 180*time.Second, "the model to load", func() bool { return st.Loaded.Get() })
	if !st.TakesPictures.Get() {
		t.Fatal("a VLM loaded and Store.TakesPictures is false: the attach control stays disabled")
	}

	ask := func(chat bool, hist []session.Turn, prompt string, imgs ...string) string {
		t.Helper()
		reply := st.AppendTurn(session.Turn{Role: session.RoleAssistant})
		e.Send(session.ChatRequest{
			Chat: chat, Prompt: prompt, Reply: reply, MaxTokens: 32,
			Messages: session.ChatMessages("", hist, prompt, imgs...),
		})
		pump(t, sh, 120*time.Second, "generation to finish", func() bool { return !st.Busy.Get() })
		return strings.ToLower(st.Turn(reply).Text)
	}

	// Completion mode, as the app defaults: the picture still goes through the
	// template, which is what the screen builds Messages for.
	//
	// The question does not name the answer: a leading question got "a circle"
	// for a blank square too.
	const describe = "Describe this image in one sentence."
	got := ask(false, nil, describe, pic)
	none := ask(false, nil, describe, blank)
	t.Logf("picture %q", got)
	t.Logf("blank   %q", none)
	if !strings.Contains(got, "yellow") {
		t.Errorf("the description does not name the yellow disc: %q", got)
	}
	if strings.Contains(none, "yellow") {
		t.Errorf("a BLANK picture is yellow too (%q): the picture is not what answered", none)
	}

	// A follow-up turn carries the picture in its history. The question is
	// leading, so this half proves the history path, not sight.
	hist := []session.Turn{
		{Role: session.RoleUser, Text: "What shape is in the middle?", Images: []string{pic}},
		{Role: session.RoleAssistant, Text: "The shape in the middle is a circle."},
	}
	follow := ask(true, hist, "What colour is the circle?")
	t.Logf("follow  %q", follow)
	if !strings.Contains(follow, "yellow") {
		t.Errorf("the follow-up does not see the picture from the history: %q", follow)
	}
}

// The memory map draws the model's whole block space. The blocks a picture's rows cross
// are blocks of the model, placed and paged like the text blocks, so a map
// that stopped at the text blocks would hide them.
func TestTheMemoryMapCoversEveryBlock(t *testing.T) {
	pictureModel := testmodels.Path("SmolVLM-256M-Instruct-Q8_0-vlm.jlm")
	fresh.Must(t, pictureModel)
	if _, err := os.Stat(pictureModel); err != nil {
		testmodels.Missing(t, "MODEL MISSING: %v (set JITLLM_MODELS to the model directory) -- this gate proved nothing", err)
	}
	sh := newTestShell()
	e := New(sh, sh.state())
	defer e.Close()
	e.Load(pictureModel)
	pump(t, sh, 180*time.Second, "the model to load", func() bool { return sh.Store.Loaded.Get() })
	text, all := e.m.Cfg.NLayer, e.m.Blocks()
	if all <= text {
		t.Fatalf("%s has %d blocks against %d text blocks: no blocks a picture runs through to draw, so this proves nothing", pictureModel, all, text)
	}
	if got := len(sh.Store.BlockMap.Get()); got != all {
		t.Fatalf("the memory map draws %d blocks, the model has %d (%d of them text)", got, all, text)
	}
	t.Logf("the memory map draws all %d blocks, %d of them the picture input's", all, all-text)
}

func writeGrey(t *testing.T, path string, n int) {
	t.Helper()
	img := image.NewRGBA(image.Rect(0, 0, n, n))
	for i := 0; i < len(img.Pix); i += 4 {
		img.Pix[i], img.Pix[i+1], img.Pix[i+2], img.Pix[i+3] = 128, 128, 128, 255
	}
	f, err := os.Create(path)
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	if err := png.Encode(f, img); err != nil {
		t.Fatal(err)
	}
}
