package server

import (
	"context"
	"fmt"
	"image"
	"image/color"
	"math"
	"os"
	"slices"
	"strings"
	"sync"
	"testing"

	"github.com/jitllm/jitllm/engine"
	"github.com/jitllm/jitllm/model"
)

// A prompt carried as spans -- token runs and embedding rows, a picture's
// among them -- is a row of the step loop like any other: its prefix is
// restored from the session's prompt store by the rows' names (a token's id,
// an embedding span's key), the rest is fed a chunk at a time beside the
// decoding rows, and a span of rows is never cut across two chunks.

type spanRun struct {
	started  *Started
	finished *Finished
	ids      []int32
	err      error
}

func spansOn(e *Engine, o GenerateOptions) spanRun {
	var r spanRun
	r.err = e.Generate(context.Background(), o, func(ev Event) error {
		switch ev.Kind {
		case EventStarted:
			r.started = ev.Started
		case EventToken:
			if ev.Token.ID >= 0 {
				r.ids = append(r.ids, ev.Token.ID)
			}
		case EventFinished:
			r.finished = ev.Finished
		}
		return nil
	})
	return r
}

// spanKind is a prompt of spans and the prompt that extends it.
type spanKind struct {
	name   string
	prompt []model.Span
	longer []model.Span
	// keptTo and keptFrom bound the positions the second generate restores
	// from the first's seal: at least keptFrom, at most keptTo. Pages restore
	// whole, so a keyed span's rows are restored when a page boundary lies
	// past them.
	keptFrom, keptTo int
}

// embdRows is n rows of embeddings, deterministic and of an ordinary scale.
func embdRows(n, nEmbd int, seed float64) []float32 {
	out := make([]float32, n*nEmbd)
	for i := range out {
		out[i] = float32(0.05 * math.Sin(seed+float64(i)*0.37))
	}
	return out
}

func textKinds(lm *LoadedModel) []spanKind {
	nEmbd := lm.m.Cfg.NEmbd
	enc := func(s string) model.Span { return model.Span{Tokens: lm.m.Vocab.Encode(s, false)} }
	a := enc("The little dog ran to the park and the old man sat by the tree with a big red ball and")
	b := enc(" then they all went home to rest and")
	t := enc(" saw a bird")
	rows := func(seed float64, key byte, bidir bool) model.Span {
		sp := model.Span{Embd: embdRows(6, nEmbd, seed), Bidir: bidir}
		if key != 0 {
			k := model.RowsKey{key, 7}
			sp.Key = &k
		}
		return sp
	}
	pos := func(sp ...model.Span) int { return model.SpanPositions(sp, nEmbd) }
	longer := func(p []model.Span) []model.Span { return append(slices.Clone(p), t) }
	var out []spanKind
	add := func(name string, prompt []model.Span, from, to int) {
		out = append(out, spanKind{name, prompt, longer(prompt), from, to})
	}
	add("token spans", []model.Span{a, b}, 1, pos(a, b))
	e1 := rows(1, 1, false)
	add("a keyed embedding span", []model.Span{a, e1, b}, pos(a, e1), pos(a, e1, b))
	e2 := rows(2, 0, false)
	add("an unkeyed embedding span", []model.Span{a, e2, b}, 1, pos(a))
	e3 := rows(3, 3, true)
	add("a keyed bidirectional embedding span", []model.Span{a, e3, b}, pos(a, e3), pos(a, e3, b))
	return out
}

// TestSpanPromptsAreRows: prompts of spans -- tokens alone, tokens around a
// keyed embedding span, around an unkeyed one, around a bidirectional one --
// each on a session with a prompt store of its own, seeded by a first generate
// and then asked a longer prompt. The four longer prompts, admitted together,
// each restore what the rule for its span allows (past a keyed span's rows, up
// to an unkeyed one), run the rest as rows of shared host passes, and come
// out as the same pair of generates does on a model with no step loop.
//
// Against a step loop that leaves a prompt of spans out of the batch, no
// generate here is Batched.
func TestSpanPromptsAreRows(t *testing.T) { spanPromptsAreRows(t, false) }

// TestSpanPromptsAreRowsOnACard is the same on a model whose every block and
// head are on a card, against the same pair of generates alone on the card.
func TestSpanPromptsAreRowsOnACard(t *testing.T) { spanPromptsAreRows(t, true) }

// spanRig is the engines a gate compares: the step loop's, and the same model
// with no loop.
type spanRig struct {
	e, alone *Engine
	lm, alm  *LoadedModel
	c        clients
}

func newSpanRig(t *testing.T, name string, onCard bool, sessions int) spanRig {
	t.Helper()
	if !onCard {
		e, lm, c := hostBatchEngine(t, name, Config{JointSteps: JointAlways, NoMemCache: true, DefaultMaxSeq: 4096})
		alone, alm := spansAloneEngine(t, name)
		return spanRig{e, alone, lm, alm, c}
	}
	alone, alm, _ := batchEngineNoLoop(t, name)
	e, lm, c := batchEngine(t, name, Config{JointSteps: JointAlways, DefaultMaxSeq: 4096}, sessions, nil)
	return spanRig{e, alone, lm, alm, c}
}

// sharedRows is the rows the model's step loop has run as shared passes: the
// host's routed rows, a card's session rows.
func sharedRows(lm *LoadedModel) int64 {
	if lm.gpu != nil {
		return int64(lm.gpu.Stats().SessionRows)
	}
	return lm.inst.RoutedStepRows()
}

func spanPromptsAreRows(t *testing.T, onCard bool) {
	const gen = 8
	rig := newSpanRig(t, deviceModel, onCard, 4)
	e, lm, c, alone, alm := rig.e, rig.lm, rig.c, rig.alone, rig.alm
	kinds := textKinds(lm)
	if got := textKinds(alm); len(got) != len(kinds) {
		t.Fatal("the two engines differ")
	}
	pair := func(e *Engine, kinds []spanKind, i int) (spanRun, spanRun) {
		s := storeSession(t, e, kinds[i].name)
		first := spansOn(e, GenerateOptions{SessionID: s.ID(), Prompt: Prompt{Kind: PromptSpans, Spans: kinds[i].prompt}, MaxTokens: 2, Sampling: &engine.Sampler{}})
		if first.err != nil {
			t.Fatalf("%s seeding: %v", kinds[i].name, first.err)
		}
		return first, spansOn(e, GenerateOptions{SessionID: s.ID(), Prompt: Prompt{Kind: PromptSpans, Spans: kinds[i].longer}, MaxTokens: gen, Sampling: &engine.Sampler{}})
	}
	want := make([]spanRun, len(kinds))
	for i := range kinds {
		if _, want[i] = pair(alone, kinds, i); want[i].err != nil {
			t.Fatalf("%s alone: %v", kinds[i].name, want[i].err)
		}
	}

	sess := make([]*Session, len(kinds))
	for i, k := range kinds {
		sess[i] = storeSession(t, e, k.name)
		first := spansOn(e, GenerateOptions{SessionID: sess[i].ID(), Prompt: Prompt{Kind: PromptSpans, Spans: k.prompt}, MaxTokens: 2, Sampling: &engine.Sampler{}})
		if first.err != nil {
			t.Fatalf("%s seeding: %v", k.name, first.err)
		}
		if !first.started.Batched {
			t.Fatalf("%s: the generate of a prompt of spans did not run as a row of the step loop", k.name)
		}
	}
	before, h0 := batchStats(t, c), sharedRows(lm)
	release := holdGates(t, e, lm)
	got := make([]spanRun, len(kinds))
	var wg sync.WaitGroup
	for i, k := range kinds {
		wg.Add(1)
		go func() {
			defer wg.Done()
			got[i] = spansOn(e, GenerateOptions{SessionID: sess[i].ID(), Prompt: Prompt{Kind: PromptSpans, Spans: k.longer}, MaxTokens: gen, Sampling: &engine.Sampler{}})
		}()
	}
	waitFor(t, "every request to wait for a row", func() bool { return waitingFor(lm.loop) == len(kinds) })
	release()
	wg.Wait()
	for i, k := range kinds {
		g := got[i]
		if g.err != nil {
			t.Fatalf("%s: %v", k.name, g.err)
		}
		if !g.started.Batched {
			t.Fatalf("%s did not run as a row of the step loop", k.name)
		}
		if g.started.Restored < k.keptFrom || g.started.Restored > k.keptTo {
			t.Fatalf("%s restored %d positions, want between %d and %d", k.name, g.started.Restored, k.keptFrom, k.keptTo)
		}
		if g.started.PromptTokens != want[i].started.PromptTokens || g.finished.PromptTokens != want[i].finished.PromptTokens {
			t.Fatalf("%s: prompt %d (finished %d), alone %d (%d)", k.name, g.started.PromptTokens, g.finished.PromptTokens,
				want[i].started.PromptTokens, want[i].finished.PromptTokens)
		}
		if !agreeingReplies(onCard, g.ids, want[i].ids) || len(g.ids) < gen/2 {
			t.Fatalf("%s: %v, the same pair of generates alone %v", k.name, g.ids, want[i].ids)
		}
		t.Logf("%s: restored %d of %d positions, %d tokens", k.name, g.started.Restored, g.started.PromptTokens, len(g.ids))
	}
	after := batchStats(t, c)
	rows := sharedRows(lm) - h0
	if rows == 0 || after.GetJointRows()-before.GetJointRows() != rows {
		t.Fatalf("no rows shared a pass: the model ran %d step row(s), stats %+v", rows, after)
	}
	if after.GetMaxSessionsPerStep() < int32(len(kinds)) {
		t.Fatalf("at most %d sessions a step, want %d", after.GetMaxSessionsPerStep(), len(kinds))
	}
}

// picture is a flat-coloured square, enough to differ between rows.
func picture(c color.RGBA) image.Image {
	img := image.NewRGBA(image.Rect(0, 0, 96, 96))
	for y := range 96 {
		for x := range 96 {
			if (x/16+y/16)%2 == 0 {
				img.Set(x, y, c)
			} else {
				img.Set(x, y, color.RGBA{255 - c.R, 255 - c.G, 255 - c.B, 255})
			}
		}
	}
	return img
}

// TestPicturePromptsAreRows: chats with a picture each, on sessions with
// stores of their own, are seeded and asked a follow-up turn; the follow-ups,
// admitted together, restore through the picture's rows by its key (so no
// block a picture runs through runs for them), feed the rest as rows of the step loop and come
// out as the same pair does on a model with no step loop.
func TestPicturePromptsAreRows(t *testing.T) {
	names := []string{"synth-gemma4v-vlm.jlm", "synth-qwen2vl-vlm.jlm", "synth-qwen3vl-vlm.jlm"}
	if env := os.Getenv("JITLLM_SPAN_VISION_MODELS"); env != "" {
		names = strings.Split(env, ",")
	}
	for _, name := range names {
		t.Run(name, func(t *testing.T) { picturePromptsAreRows(t, name, false) })
	}
}

// TestPicturePromptsAreRowsOnACard is the same on a card, on the multi-axis
// rotary family.
func TestPicturePromptsAreRowsOnACard(t *testing.T) {
	picturePromptsAreRows(t, "synth-qwen2vl-vlm.jlm", true)
}

func picturePromptsAreRows(t *testing.T, name string, onCard bool) {
	const gen = 6
	rig := newSpanRig(t, name, onCard, 3)
	e, lm, c, alone, alm := rig.e, rig.lm, rig.c, rig.alone, rig.alm
	colors := []color.RGBA{{200, 30, 30, 255}, {30, 200, 30, 255}, {30, 30, 200, 255}}
	prompts := func(m *LoadedModel, col color.RGBA) (first, second []model.Span) {
		pic, err := m.m.PictureSpan(picture(col))
		if err != nil {
			t.Fatal(err)
		}
		turn := model.ChatMessage{Role: "user", Content: askPicture, Images: 1}
		opts := model.ChatOptions{AddGenerationPrompt: true}
		if first, err = m.m.ChatSpans([]model.ChatMessage{turn}, []model.Span{pic}, nil, opts); err != nil {
			t.Fatal(err)
		}
		reply := model.ChatMessage{Role: "assistant", Content: "A pattern of squares."}
		follow := model.ChatMessage{Role: "user", Content: "Which colours?"}
		if second, err = m.m.ChatSpans([]model.ChatMessage{turn, reply, follow}, []model.Span{pic}, nil, opts); err != nil {
			t.Fatal(err)
		}
		return first, second
	}
	pictureEnd := func(sp []model.Span) int {
		at := 0
		for _, s := range sp {
			at += s.N(lm.m.Cfg.NEmbd)
			if s.Input != nil {
				return at
			}
		}
		t.Fatal("the prompt carries no picture")
		return 0
	}
	type pair struct{ first, second []model.Span }
	var ps []pair
	for _, col := range colors {
		f, s := prompts(lm, col)
		ps = append(ps, pair{f, s})
	}
	for _, sp := range ps[0].second {
		if sp.Input != nil {
			t.Logf("%s: the picture is %d rows, bidirectional %v", name, sp.N(lm.m.Cfg.NEmbd), sp.Bidir)
		}
	}
	want := make([]spanRun, len(ps))
	var wantFirst []spanRun
	for i, col := range colors {
		f, s := prompts(alm, col)
		sess := storeSession(t, alone, fmt.Sprint(col))
		r := spansOn(alone, GenerateOptions{SessionID: sess.ID(), Prompt: Prompt{Kind: PromptSpans, Spans: f}, MaxTokens: 2, Sampling: &engine.Sampler{}})
		if r.err != nil {
			t.Fatal(r.err)
		}
		wantFirst = append(wantFirst, r)
		if want[i] = spansOn(alone, GenerateOptions{SessionID: sess.ID(), Prompt: Prompt{Kind: PromptSpans, Spans: s}, MaxTokens: gen, Sampling: &engine.Sampler{}}); want[i].err != nil {
			t.Fatal(want[i].err)
		}
	}
	sess := make([]*Session, len(ps))
	for i, p := range ps {
		sess[i] = storeSession(t, e, fmt.Sprint(colors[i]))
		first := spansOn(e, GenerateOptions{SessionID: sess[i].ID(), Prompt: Prompt{Kind: PromptSpans, Spans: p.first}, MaxTokens: 2, Sampling: &engine.Sampler{}})
		if first.err != nil {
			t.Fatal(first.err)
		}
		if !first.started.Batched {
			t.Fatalf("picture %d: the chat with a picture did not run as a row of the step loop", i)
		}
		if !agreeingReplies(onCard, first.ids, wantFirst[i].ids) {
			t.Fatalf("picture %d: the first turn gave %v as a row, %v alone", i, first.ids, wantFirst[i].ids)
		}
	}
	before, h0 := batchStats(t, c), sharedRows(lm)
	release := holdGates(t, e, lm)
	got := make([]spanRun, len(ps))
	var wg sync.WaitGroup
	for i, p := range ps {
		wg.Add(1)
		go func() {
			defer wg.Done()
			got[i] = spansOn(e, GenerateOptions{SessionID: sess[i].ID(), Prompt: Prompt{Kind: PromptSpans, Spans: p.second}, MaxTokens: gen, Sampling: &engine.Sampler{}})
		}()
	}
	waitFor(t, "every request to wait for a row", func() bool { return waitingFor(lm.loop) == len(ps) })
	release()
	wg.Wait()
	for i, p := range ps {
		g := got[i]
		if g.err != nil {
			t.Fatalf("picture %d: %v", i, g.err)
		}
		if !g.started.Batched {
			t.Fatalf("picture %d did not run as a row of the step loop", i)
		}
		if end := pictureEnd(p.second); g.started.Restored < end {
			t.Fatalf("picture %d restored %d positions, fewer than the %d through its picture's rows", i, g.started.Restored, end)
		}
		if !agreeingReplies(onCard, g.ids, want[i].ids) || len(g.ids) == 0 {
			t.Fatalf("picture %d: %v, the same pair of generates alone %v", i, g.ids, want[i].ids)
		}
		if g.started.PromptTokens != want[i].started.PromptTokens {
			t.Fatalf("picture %d: prompt %d, alone %d", i, g.started.PromptTokens, want[i].started.PromptTokens)
		}
	}
	after := batchStats(t, c)
	rows := sharedRows(lm) - h0
	if rows == 0 || after.GetJointRows()-before.GetJointRows() != rows {
		t.Fatalf("no rows shared a pass: the model ran %d step row(s), stats %+v", rows, after)
	}
}

// spansAloneEngine loads name on the host with no step loop.
func spansAloneEngine(t *testing.T, name string) (*Engine, *LoadedModel) {
	t.Helper()
	e := New(admitConfig(Config{Probe: oneCardProbe, Version: "test", DefaultMaxSeq: 4096, MaxBatchRows: 1, NoMemCache: true}))
	t.Cleanup(e.Close)
	lm, err := e.LoadModel(LoadOptions{Path: modelPath(t, name), ModelID: "dev", DeviceIDs: []string{CPUGateID}})
	if err != nil {
		t.Fatalf("loading %s on the host: %v", name, err)
	}
	if lm.loop != nil {
		t.Fatal("MaxBatchRows 1 still built a step loop")
	}
	return e, lm
}

// agreeingReplies says two greedy replies agree: token for token on the host, and
// on a card up to a tie the device's reduction order may break the other way,
// which parts the replies after their first token.
func agreeingReplies(onCard bool, a, b []int32) bool {
	if slices.Equal(a, b) {
		return true
	}
	return onCard && len(a) > 0 && len(b) > 0 && a[0] == b[0]
}
