package server

import (
	"bufio"
	"context"
	"fmt"
	"io"
	"os"
	"os/exec"
	"runtime"
	"slices"
	"strconv"
	"strings"
	"testing"
	"time"

	"github.com/jitllm/jitllm/backend"
	"github.com/jitllm/jitllm/engine"
	"github.com/jitllm/jitllm/internal/testdevices"
)

// TestASecondSessionOnACardTheLoadFilled is the report's load: Qwen3.5-4B
// onto "auto" on a card another device handle holds down to the
// 2,144,993,280 bytes the report's card had free, LoadOptions.Sessions
// unset, so the load fills the card itself and puts the rest on the CPU. The
// arms give the card that budget too ("auto=BYTES"), as a card whose
// keep-free floor is spent, except held, which loads "auto" alone. A first
// session answers and stays open, its state on the card; a second session's
// prompt and generate run after it, and again while the first is
// mid-generate, and as two model_id requests at once and a third after
// them. Each answers as it does alone, up to a near tie.
func TestASecondSessionOnACardTheLoadFilled(t *testing.T) {
	path := modelPath(t, "qwen35/Qwen3.5-4B-Q4_K_M.jlm")
	// Held once, for every arm, and let go after every engine has closed.
	holdTheCard(t, 2144993280)
	prompts := []string{"The capital of France is Paris. The capital of Italy is", "Once upon a time, in a small village by the sea,"}
	const n = 16
	report := func(t *testing.T, e *Engine, what string) {
		t.Helper()
		lm, err := e.Model("m")
		if err != nil {
			t.Fatal(err)
		}
		var placed, relocated int
		lm.inst.With(func(in *engine.Instance) { placed, relocated = in.GPULayers(), in.Relocations() })
		st := lm.gpuTier().Stats()
		t.Logf("%s: %d blocks on the card, %d relocated, %d seat(s) declined, %d bytes of the budget used", what, placed, relocated, st.SessionDeclines, st.BudgetUsed)
	}
	load := func(t *testing.T) *Engine {
		t.Helper()
		e := New(admitConfig(Config{Version: "test"}))
		t.Cleanup(e.Close)
		ids := []string{"auto=2144993280"}
		if t.Name() == "TestASecondSessionOnACardTheLoadFilled/held" {
			ids = []string{"auto"}
		}
		lm, err := e.LoadModel(LoadOptions{Path: path, ModelID: "m", DeviceIDs: ids})
		if err != nil {
			t.Fatal(err)
		}
		g := lm.gpuTier()
		if g == nil {
			t.Fatal("auto opened no card")
		}
		var placed int
		lm.inst.With(func(in *engine.Instance) { placed = in.GPULayers() })
		st := g.Stats()
		t.Logf("the load placed %d of %d blocks, %d bytes of the budget used", placed, lm.m.Cfg.NLayer, st.BudgetUsed)
		if placed == 0 || placed == lm.m.Cfg.NLayer {
			t.Fatalf("the load placed %d of %d blocks: not the report's card", placed, lm.m.Cfg.NLayer)
		}
		return e
	}
	// gen runs prompt on session sid, or with sid empty on a session the
	// request opens (ModelID), as a model_id request does.
	gen := func(e *Engine, sid, prompt string, first func() error) ([]int32, error) {
		var got []int32
		start := time.Now()
		var ttft time.Duration
		o := GenerateOptions{SessionID: sid, Prompt: Prompt{Kind: PromptText, Text: prompt}, MaxTokens: n, IgnoreEOS: true}
		if sid == "" {
			o.ModelID = "m"
		}
		err := e.Generate(context.Background(), o, func(ev Event) error {
			if ev.Kind == EventToken && ev.Token.ID >= 0 {
				got = append(got, ev.Token.ID)
				if len(got) == 1 {
					ttft = time.Since(start)
				}
				if len(got) == 1 && first != nil {
					return first()
				}
			}
			return nil
		})
		if err == nil && len(got) > 1 {
			rest := time.Since(start) - ttft
			t.Logf("session %q: TTFT %v, %.1f tok/s over the %d tokens after the first", sid, ttft.Round(time.Millisecond), float64(len(got)-1)/rest.Seconds(), len(got)-1)
		}
		return got, err
	}
	open := func(t *testing.T, e *Engine, sid string) {
		t.Helper()
		if _, err := e.CreateSession(SessionOptions{ModelID: "m", SessionID: sid}); err != nil {
			t.Fatal(err)
		}
	}
	alone := make([][]int32, len(prompts))
	for i, p := range prompts {
		t.Run(fmt.Sprintf("alone%d", i), func(t *testing.T) {
			e := load(t)
			open(t, e, "x")
			got, err := gen(e, "x", p, nil)
			if err != nil {
				t.Fatalf("prompt %d alone: %v", i, err)
			}
			alone[i] = got
		})
	}
	if t.Failed() {
		return
	}
	same := func(t *testing.T, i int, got []int32) {
		t.Helper()
		// Held to the first eight: a token past them may be a near tie the
		// reduction order flips.
		if !slices.Equal(got[:8], alone[i][:8]) {
			t.Errorf("session %d answered %v, %v alone", i, got, alone[i])
		}
	}
	t.Run("after", func(t *testing.T) {
		e := load(t)
		open(t, e, "a")
		open(t, e, "b")
		a, err := gen(e, "a", prompts[0], nil)
		if err != nil {
			t.Fatalf("the first session: %v", err)
		}
		same(t, 0, a)
		b, err := gen(e, "b", prompts[1], nil)
		if err != nil {
			t.Fatalf("the second session, the first open beside it: %v", err)
		}
		same(t, 1, b)
		report(t, e, "after the second session")
		if _, err := gen(e, "a", prompts[0], nil); err != nil {
			t.Fatalf("the first session after the second: %v", err)
		}
	})
	t.Run("held", func(t *testing.T) {
		e := load(t)
		open(t, e, "a")
		open(t, e, "b")
		a, err := gen(e, "a", prompts[0], nil)
		if err != nil {
			t.Fatalf("the first session: %v", err)
		}
		same(t, 0, a)
		b, err := gen(e, "b", prompts[1], nil)
		if err != nil {
			t.Fatalf("the second session, the first open beside it: %v", err)
		}
		same(t, 1, b)
		report(t, e, "after the second session")
		if _, err := gen(e, "a", prompts[0], nil); err != nil {
			t.Fatalf("the first session after the second: %v", err)
		}
	})
	t.Run("beside", func(t *testing.T) {
		e := load(t)
		open(t, e, "a")
		open(t, e, "b")
		var b []int32
		var berr error
		done := make(chan struct{})
		started := false
		a, err := gen(e, "a", prompts[0], func() error {
			started = true
			go func() {
				defer close(done)
				b, berr = gen(e, "b", prompts[1], nil)
			}()
			return nil
		})
		if !started {
			t.Fatalf("the first session gave no token: %v", err)
		}
		<-done
		if err != nil {
			t.Fatalf("the first session: %v", err)
		}
		if berr != nil {
			t.Fatalf("the second session, while the first generates: %v", berr)
		}
		same(t, 0, a)
		same(t, 1, b)
		report(t, e, "after both")
	})
	t.Run("requests", func(t *testing.T) {
		e := load(t)
		var b []int32
		var berr error
		done := make(chan struct{})
		started := false
		a, err := gen(e, "", prompts[0], func() error {
			started = true
			go func() {
				defer close(done)
				b, berr = gen(e, "", prompts[1], nil)
			}()
			return nil
		})
		if !started {
			t.Fatalf("the first request gave no token: %v", err)
		}
		<-done
		if err != nil || berr != nil {
			t.Fatalf("two model_id requests at once: %v; %v", err, berr)
		}
		same(t, 0, a)
		same(t, 1, b)
		if b, err = gen(e, "", prompts[1], nil); err != nil {
			t.Fatalf("a request after both: %v", err)
		}
		same(t, 1, b)
		report(t, e, "after three requests")
	})
}

// holdTheCard holds the first CUDA card's memory down to free bytes from a
// process of its own, as another program holding it would: this test binary
// again, whose TestMain holds it (holdTheCardHere) until its stdin closes,
// which t's end does.
func holdTheCard(t *testing.T, free uint64) {
	t.Helper()
	cmd := exec.Command(os.Args[0])
	cmd.Env = append(os.Environ(), "JITLLM_TEST_HOLD_CARD="+strconv.FormatUint(free, 10))
	in, err := cmd.StdinPipe()
	if err != nil {
		t.Fatal(err)
	}
	out, err := cmd.StdoutPipe()
	if err != nil {
		t.Fatal(err)
	}
	cmd.Stderr = os.Stderr
	if err := cmd.Start(); err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() {
		in.Close()
		if err := cmd.Wait(); err != nil {
			t.Errorf("the process holding the card: %v", err)
		}
	})
	line, err := bufio.NewReader(out).ReadString('\n')
	if err != nil || !strings.HasPrefix(line, "held ") {
		t.Fatalf("the process holding the card said %q: %v", line, err)
	}
	t.Log(strings.TrimSpace(line))
}

// holdTheCardHere is holdTheCard's process: it allocates the first CUDA
// card's memory down to free bytes, says so on stdout, and holds it until
// stdin closes.
func holdTheCardHere(free string) {
	want, err := strconv.ParseUint(free, 10, 64)
	if err != nil {
		fmt.Println("refused:", err)
		os.Exit(2)
	}
	d, err := backend.OpenCUDAWith(0, backend.Opts{Admit: testdevices.Admit()})
	if err != nil {
		fmt.Println("refused:", err)
		os.Exit(2)
	}
	fr, ok := d.(backend.FreeReader)
	if !ok {
		fmt.Println("refused: the CUDA device reads no free memory")
		os.Exit(2)
	}
	const chunk = 256 << 20
	var bufs []backend.Buf
	var held uint64
	for {
		now, _, err := fr.FreeMem()
		if err != nil {
			fmt.Println("refused:", err)
			os.Exit(2)
		}
		if now <= want {
			fmt.Printf("held %d bytes; the card has %d free\n", held, now)
			break
		}
		n := min(uint64(chunk), now-want)
		b, err := d.Alloc(int(n))
		if err != nil {
			fmt.Println("refused:", err)
			os.Exit(2)
		}
		bufs, held = append(bufs, b), held+n
	}
	io.Copy(io.Discard, os.Stdin)
	runtime.KeepAlive(bufs)
	os.Exit(0)
}
