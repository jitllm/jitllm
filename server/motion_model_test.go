package server

import (
	"context"
	"errors"
	"slices"
	"sync"
	"testing"

	"connectrpc.com/connect"

	"github.com/jitllm/jitllm/engine"
	v1 "github.com/jitllm/jitllm/server/gen/jitllm/v1"
)

const motionModel = "kimodo/kimodo-soma-test.jlm"

// motionBand is how far a request whose rows follow another's in a
// denoising pass may sit from the motion made alone (the engine's
// kimodoMotionBound).
const motionBand = 1e-6

// motionStream runs one Motion RPC, its progress events and its result.
func motionStream(ctx context.Context, c clients, req *v1.MotionRequest) ([][2]int32, *v1.MotionResult, error) {
	st, err := c.inference.Motion(ctx, connect.NewRequest(req))
	if err != nil {
		return nil, nil, err
	}
	defer st.Close()
	var prog [][2]int32
	var res *v1.MotionResult
	for st.Receive() {
		switch e := st.Msg().Event.(type) {
		case *v1.MotionResponse_Progress:
			prog = append(prog, [2]int32{e.Progress.StepsDone, e.Progress.StepsTotal})
		case *v1.MotionResponse_Result:
			res = e.Result
		}
	}
	return prog, res, st.Err()
}

// TestMotionRequestsMatchTheEngine: motion requests sent together over the
// InferenceService share the denoiser's steps (the instance counts passes
// carrying several) and each gets the motion the engine's own instance
// makes for it -- bit for bit where its rows lead a pass, within motionBand
// where they follow another's -- after one progress event a step; a cancelled
// request ends between steps and leaves the others theirs. The
// violation: another seed is another motion.
func TestMotionRequestsMatchTheEngine(t *testing.T) {
	_, lm, c := loadedEngine(t, motionModel, "motion", LoadOptions{})
	in, err := engine.NewInstance(lm.m, 1024)
	if err != nil {
		t.Fatal(err)
	}
	defer in.Close()
	reqs := []*v1.MotionRequest{
		{ModelId: "motion", Text: "a person walks forward", Frames: 40, Steps: 24, Seed: 1},
		{ModelId: "motion", Text: "a person jumps", Frames: 40, Steps: 6, Seed: 2, Cfg: []float32{2, 2}},
		{ModelId: "motion", Text: "a person waves", Frames: 40, Steps: 9, Seed: 3, EveryWindow: true},
	}
	want := make([][]*v1.MotionArray, len(reqs))
	for i, r := range reqs {
		rows, err := in.GenerateMotion(engine.MotionRequest{Text: r.Text, Frames: int(r.Frames), Steps: int(r.Steps), Seed: r.Seed,
			CFG: slices.Clone(r.Cfg), EveryWindow: r.EveryWindow})
		if err != nil {
			t.Fatal(err)
		}
		for _, a := range rows.Arrays() {
			shape := make([]int32, len(a.Shape))
			for k, d := range a.Shape {
				shape[k] = int32(d)
			}
			want[i] = append(want[i], &v1.MotionArray{Name: a.Name, Shape: shape, Values: a.Data})
		}
	}
	ctx := context.Background()
	cut, cancel := context.WithCancel(ctx)
	var wg sync.WaitGroup
	got := make([]*v1.MotionResult, len(reqs))
	prog := make([][][2]int32, len(reqs))
	errs := make([]error, len(reqs)+1)
	for i, r := range reqs {
		wg.Go(func() { prog[i], got[i], errs[i] = motionStream(ctx, c, r) })
	}
	var cutProg [][2]int32
	wg.Go(func() {
		st, err := c.inference.Motion(cut, connect.NewRequest(&v1.MotionRequest{ModelId: "motion", Text: "a person runs", Frames: 40, Steps: 500, Seed: 9}))
		if err != nil {
			errs[len(reqs)] = err
			return
		}
		defer st.Close()
		for st.Receive() {
			if p := st.Msg().GetProgress(); p != nil {
				cutProg = append(cutProg, [2]int32{p.StepsDone, p.StepsTotal})
				if p.StepsDone == 3 {
					cancel()
				}
			}
		}
		errs[len(reqs)] = st.Err()
	})
	wg.Wait()
	far, exact := 0.0, 0
	for i, r := range reqs {
		if errs[i] != nil {
			t.Fatalf("request %d: %v", i, errs[i])
		}
		if len(prog[i]) != int(r.Steps) || prog[i][len(prog[i])-1] != [2]int32{r.Steps, r.Steps} {
			t.Fatalf("request %d of %d steps had progress %v", i, r.Steps, prog[i])
		}
		if len(got[i].Arrays) != len(want[i]) {
			t.Fatalf("request %d: %d arrays, the engine's %d", i, len(got[i].Arrays), len(want[i]))
		}
		for k, a := range want[i] {
			g := got[i].Arrays[k]
			if g.Name != a.Name || !slices.Equal(g.Shape, a.Shape) {
				t.Fatalf("request %d: array %s %v, the engine's %s %v", i, g.Name, g.Shape, a.Name, a.Shape)
			}
			var num, den float64
			for x, w := range a.Values {
				d := float64(g.Values[x]) - float64(w)
				num += d * d
				den += float64(w) * float64(w)
			}
			e := num / max(den, 1e-30)
			if e > motionBand {
				t.Fatalf("request %d: %s at NMSE %.3e of the engine's (band %.0e)", i, a.Name, e, motionBand)
			}
			far = max(far, e)
			if slices.Equal(g.Values, a.Values) {
				exact++
			}
		}
	}
	if ce := new(connect.Error); !errors.As(errs[len(reqs)], &ce) || ce.Code() != connect.CodeCanceled {
		t.Fatalf("the cancelled request ended with %v after progress %v", errs[len(reqs)], cutProg)
	}
	if n := len(cutProg); n == 0 || cutProg[n-1][0] >= 500 {
		t.Fatalf("the cancelled request ran %v", cutProg)
	}
	if b := lm.inst.MotionBatched(); b == 0 {
		t.Fatal("no denoising pass carried more than one request: the requests did not share steps")
	}
	_, other, err := motionStream(ctx, c, &v1.MotionRequest{ModelId: "motion", Text: reqs[1].Text, Frames: 40, Steps: 6, Seed: 3, Cfg: reqs[1].Cfg})
	if err != nil {
		t.Fatal(err)
	}
	if slices.Equal(other.Arrays[0].Values, want[1][0].Values) {
		t.Fatal("VIOLATION: seeds 2 and 3 made the same motion")
	}
	t.Logf("3 requests over the InferenceService, each the engine's motion (%d arrays bit for bit, the worst at NMSE %.3e), %d passes carrying several; a cancel stopped one at step %d",
		exact, far, lm.inst.MotionBatched(), cutProg[len(cutProg)-1][0])
}
