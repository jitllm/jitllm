package engine

import (
	"context"
	"errors"
	"fmt"
	"slices"
	"sort"
	"testing"

	"github.com/jitllm/jitllm/engine/device/gpu"
	"github.com/jitllm/jitllm/model"
	"github.com/jitllm/jitllm/sched"
)

// kimodoMotionRequests are six motions of the golden's texts, of other
// steps, seeds, guidance and windows, two of 40 frames and four of 90: the
// 40-frame ones share a pass, the 90-frame ones two, the form holding no
// more of them.
func kimodoMotionRequests(t *testing.T) []MotionRequest {
	cs := kimodoMotionGolden(t)
	names := make([]string, 0, len(cs))
	for n := range cs {
		names = append(names, n)
	}
	sort.Strings(names)
	text := func(i int) string { return cs[names[i%len(names)]].Text }
	return []MotionRequest{
		{Text: text(0), Frames: 40, Steps: 6, Seed: 11},
		{Text: text(1), Frames: 40, Steps: 10, Seed: 12, Heading: 0.7, EveryWindow: true},
		{Text: text(2), Frames: 90, Steps: 4, Seed: 13, CFG: []float32{1.5, 3}},
		{Text: text(3), Frames: 90, Steps: 8, Seed: 14, EveryWindow: true},
		{Text: text(4), Frames: 90, Steps: 5, Seed: 15, EveryWindow: true},
		{Text: text(5), Frames: 90, Steps: 7, Seed: 16, EveryWindow: true},
	}
}

// soloMotions is each request's motion made alone by the instance.
func soloMotions(t *testing.T, s *Instance, reqs []MotionRequest) [][]float32 {
	t.Helper()
	out := make([][]float32, len(reqs))
	for i, r := range reqs {
		rows, err := s.GenerateMotion(r)
		if err != nil {
			t.Fatal(err)
		}
		out[i] = slices.Clone(rows.Rows)
	}
	return out
}

// batchMotions runs reqs as motion sessions of pool pl sharing its
// instance's steps: the first two begun, two steps run, the others begun,
// then every session stepped together until each is done (StepMotions);
// meddle, where given, runs before each batched step. It is each session's
// motion and the passes that carried more than one request.
func batchMotions(t *testing.T, pl *Pool, in *Instance, reqs []MotionRequest, meddle func(k int, ss []*Session)) ([][]float32, int) {
	t.Helper()
	ctx := context.Background()
	ss := make([]*Session, len(reqs))
	for i := range ss {
		s, err := pl.NewMotionSession()
		if err != nil {
			t.Fatal(err)
		}
		defer s.Close()
		ss[i] = s
	}
	begin := func(i int) {
		if err := ss[i].BeginMotion(ctx, reqs[i]); err != nil {
			t.Fatal(err)
		}
	}
	begin(0)
	begin(1)
	mr, err := in.motionRun()
	if err != nil {
		t.Fatal(err)
	}
	b0 := mr.batched
	for range 2 {
		if err := in.StepMotions(ss[:2]); err != nil {
			t.Fatal(err)
		}
	}
	for i := 2; i < len(ss); i++ {
		begin(i)
	}
	for k := 0; ; k++ {
		left := false
		for _, s := range ss {
			if s.motion.next >= 0 {
				left = true
			}
		}
		if !left {
			break
		}
		if meddle != nil {
			meddle(k, ss)
		}
		if err := in.StepMotions(ss); err != nil {
			t.Fatal(err)
		}
	}
	out := make([][]float32, len(ss))
	for i, s := range ss {
		if d, n := s.MotionProgress(); d != n || n != reqs[i].Steps {
			t.Fatalf("session %d has run %d of %d steps, and its request takes %d", i, d, n, reqs[i].Steps)
		}
		r, err := s.Motion(ctx)
		if err != nil {
			t.Fatal(err)
		}
		out[i] = slices.Clone(r.Rows)
	}
	return out, mr.batched - b0
}

// servedPool is a pool serving s for every phase.
func servedPool(t *testing.T, s *Instance) *Pool {
	t.Helper()
	pl := NewPool()
	if err := pl.Serve(s, 0); err != nil {
		t.Fatal(err)
	}
	return pl
}

// TestKimodoMotionSessionsShareSteps is batching for the denoiser: four
// motion sessions, begun at different times and each at its own step of
// its own schedule, share the instance's steps -- the chained blocks once
// over every request's rows a pass, each row attending its own window's --
// and each makes the motion it makes alone, bit for bit on the CPU device.
// The arm counts the passes that carried more than one request. The
// violation: two sessions' step indices swapped for one step, each motion
// is another.
func TestKimodoMotionSessionsShareSteps(t *testing.T) {
	m, err := model.Open(kimodoMotion(t))
	if err != nil {
		t.Fatal(err)
	}
	defer m.Close()
	reqs := kimodoMotionRequests(t)
	s := testInstance(t, m, 256)
	defer s.Close()
	want := soloMotions(t, s, reqs)
	pl := servedPool(t, s)
	got, batched := batchMotions(t, pl, s, reqs, nil)
	if batched == 0 {
		t.Fatal("no pass carried more than one request: the arm proved nothing")
	}
	far := 0.0
	exact := 0
	for i := range reqs {
		e := motionNMSE(got[i], want[i])
		if e > kimodoMotionBound {
			t.Errorf("request %d of %d frames batched at NMSE %.3e of its solo motion (bound %.0e)", i, reqs[i].Frames, e, kimodoMotionBound)
		}
		if slices.Equal(got[i], want[i]) {
			exact++
		}
		far = max(far, e)
	}
	swapped, _ := batchMotions(t, pl, s, reqs, func(k int, ss []*Session) {
		if k == 1 || k == 2 {
			a, b := ss[0].motion, ss[1].motion
			a.next, b.next = b.next, a.next
		}
	})
	worst := 0.0
	for i := range 2 {
		worst = max(worst, motionNMSE(swapped[i], want[i]))
	}
	if worst < 1e-4 {
		t.Fatalf("VIOLATION: two sessions' step indices swapped for a step make motions within NMSE %.3e of their own", worst)
	}
	t.Logf("%d requests of 40 and 90 frames batched in %d passes carrying several: %d bit for bit, the worst at NMSE %.3e of its solo motion; swapped steps NMSE %.3e", len(reqs), batched, exact, far, worst)
}

// TestKimodoMotionRefinesInSteps is the iterate phase: a session's motion
// refined a few steps at a time reports step i of N, stops between steps
// where its context ends and goes on from there, refuses its motion before
// its last step, and makes the motion the instance makes in one call, bit
// for bit. The violation: a session whose context has ended runs no step.
func TestKimodoMotionRefinesInSteps(t *testing.T) {
	m, err := model.Open(kimodoMotion(t))
	if err != nil {
		t.Fatal(err)
	}
	defer m.Close()
	req := kimodoMotionRequests(t)[1]
	s := testInstance(t, m, 256)
	defer s.Close()
	want := soloMotions(t, s, []MotionRequest{req})[0]
	pl := servedPool(t, s)
	sess, err := pl.NewMotionSession()
	if err != nil {
		t.Fatal(err)
	}
	defer sess.Close()
	ctx := context.Background()
	if _, _, err := sess.RefineMotion(ctx, 1); err == nil {
		t.Fatal("a session that began no motion refined one")
	}
	if err := sess.BeginMotion(ctx, req); err != nil {
		t.Fatal(err)
	}
	if d, n := sess.MotionProgress(); d != 0 || n != req.Steps {
		t.Fatalf("a begun motion reports %d of %d steps, and takes %d", d, n, req.Steps)
	}
	d, n, err := sess.RefineMotion(ctx, 3)
	if err != nil || d != 3 || n != req.Steps {
		t.Fatalf("three steps refined: %d of %d, %v", d, n, err)
	}
	if _, err := sess.Motion(ctx); err == nil {
		t.Fatal("the motion read after 3 of its steps")
	}
	cut, cancel := context.WithCancel(ctx)
	cancel()
	d, _, err = sess.RefineMotion(cut, 0)
	if !errors.Is(err, context.Canceled) || d != 3 {
		t.Fatalf("VIOLATION: a cancelled refinement ran to step %d (%v)", d, err)
	}
	if d, n, err = sess.RefineMotion(ctx, 0); err != nil || d != n {
		t.Fatalf("the rest refined: %d of %d, %v", d, n, err)
	}
	r, err := sess.Motion(ctx)
	if err != nil {
		t.Fatal(err)
	}
	sameWords(t, "the motion refined in steps", r.Rows, want)
	t.Logf("%d steps: 3, a cancelled call stopped at 3, the rest; the motion bit for bit", req.Steps)
}

// TestKimodoMotionSessionsPage is paging on the iterate path: batched
// motion sessions on an instance whose page budget holds one block make
// the motions they make resident, bit for bit, the blocks read again.
func TestKimodoMotionSessionsPage(t *testing.T) {
	path := kimodoMotion(t)
	reqs := kimodoMotionRequests(t)
	run := func(budget uint64) ([][]float32, int64) {
		m, err := model.Open(path)
		if err != nil {
			t.Fatal(err)
		}
		defer m.Close()
		var opts []Option
		if budget > 0 {
			opts = append(opts, WithPageBudget(sched.Bytes(budget)))
		}
		s := testInstance(t, m, 256, opts...)
		defer s.Close()
		pl := servedPool(t, s)
		_, in0, _ := m.PageStats(s.fr)
		got, batched := batchMotions(t, pl, s, reqs, nil)
		if batched == 0 {
			t.Fatal("no pass carried more than one request")
		}
		_, in1, _ := m.PageStats(s.fr)
		return got, in1 - in0
	}
	want, _ := run(0)
	m, err := model.Open(path)
	if err != nil {
		t.Fatal(err)
	}
	page := uint64(0)
	for li := m.SegmentBase(); li < len(m.Layers); li++ {
		page = max(page, m.Container.PageBytes(li))
	}
	m.Close()
	got, read := run(page)
	if read == 0 {
		t.Fatalf("under one page (%d bytes) the batched sessions read no page: the arm proved nothing", page)
	}
	for i := range reqs {
		sameWords(t, fmt.Sprintf("request %d under one page", i), got[i], want[i])
	}
	t.Logf("batched sessions under one page of %d bytes bit for bit, %d pages read", page, read)
}

// TestKimodoMotionSessionStepDoesNotAllocate is the allocation principle on
// the iterate path: a warm batched step of two sessions and a warm step
// refined under a session's lease make no engine heap allocation.
func TestKimodoMotionSessionStepDoesNotAllocate(t *testing.T) {
	m, err := model.Open(kimodoMotion(t))
	if err != nil {
		t.Fatal(err)
	}
	defer m.Close()
	reqs := kimodoMotionRequests(t)
	s := testInstance(t, m, 256)
	defer s.Close()
	pl := servedPool(t, s)
	ctx := context.Background()
	ss := make([]*Session, 2)
	for i := range ss {
		if ss[i], err = pl.NewMotionSession(); err != nil {
			t.Fatal(err)
		}
		defer ss[i].Close()
		r := reqs[1]
		r.Steps = 1000
		if err := ss[i].BeginMotion(ctx, r); err != nil {
			t.Fatal(err)
		}
	}
	step := func() {
		if err := s.StepMotions(ss); err != nil {
			t.Fatal(err)
		}
	}
	step()
	warm := countAllocs(step)
	refine := func() {
		if _, _, err := ss[0].RefineMotion(ctx, 1); err != nil {
			t.Fatal(err)
		}
	}
	refine()
	one := countAllocs(refine)
	if warm.engine != 0 || one.engine != 0 {
		t.Fatalf("a warm batched step made %d engine allocations, a refined step %d:\n%s%s", warm.engine, one.engine, warm.where, one.where)
	}
	t.Logf("a warm batched step and a refined step: 0 engine allocations (%d, %d in the runtime's caches)", warm.caches, one.caches)
}

// TestKimodoMotionSessionsRelocate is relocation on the iterate path: the
// instance's blocks moved between the CPU device and a card while batched
// sessions are mid-motion, and a session moved between two instances
// placed apart mid-motion, make the motions the CPU device makes alone
// within the relocation gate's bound. The violation: a session's frames
// lost at the move.
func TestKimodoMotionSessionsRelocate(t *testing.T) {
	m, err := model.Open(kimodoMotion(t))
	if err != nil {
		t.Fatal(err)
	}
	defer m.Close()
	reqs := kimodoMotionRequests(t)
	host := testInstance(t, m, 256)
	want := soloMotions(t, host, reqs)
	host.Close()
	nb := len(rowsGraphs(m).Blocks)
	var dev *gpu.GPU
	var name string
	for _, d := range stepDevices() {
		gd, err := openGPU(t, gpu.WithDevices(d), gpu.WithDeviceTune(gpu.TuneOff))
		if err != nil || gd == nil {
			continue
		}
		defer gd.Close()
		dev, name = gd, d
		break
	}
	if dev == nil {
		noDevice(t, "a card", nil)
	}
	const bound = 1e-5
	check := func(what string, got [][]float32) float64 {
		worst := 0.0
		for i := range reqs {
			e := motionNMSE(got[i], want[i])
			if e > bound {
				t.Errorf("%s: request %d at NMSE %.3e of the CPU device's (bound %.0e)", what, i, e, bound)
			}
			worst = max(worst, e)
		}
		return worst
	}
	for _, arm := range []struct {
		what     string
		from, to int
	}{{"cpu to " + name, 0, nb}, {name + " to cpu", nb, 0}, {"half to " + name, nb / 2, nb}} {
		s := testInstance(t, m, 256)
		if err := s.PlaceMotionChain(dev, arm.from); err != nil {
			t.Fatal(err)
		}
		pl := servedPool(t, s)
		got, _ := batchMotions(t, pl, s, reqs, func(k int, _ []*Session) {
			if k == 2 {
				if err := s.PlaceMotionChain(dev, arm.to); err != nil {
					t.Fatal(err)
				}
			}
		})
		t.Logf("%s after the batch's third step: worst NMSE %.3e", arm.what, check(arm.what, got))
		s.Close()
	}

	a, b := testInstance(t, m, 256), testInstance(t, m, 256)
	defer a.Close()
	defer b.Close()
	if err := b.PlaceMotionChain(dev, nb); err != nil {
		t.Fatal(err)
	}
	move := func(spoil bool) []float32 {
		pl := servedPool(t, a)
		sess, err := pl.NewMotionSession()
		if err != nil {
			t.Fatal(err)
		}
		defer sess.Close()
		ctx := context.Background()
		r := reqs[1]
		if err := sess.BeginMotion(ctx, r); err != nil {
			t.Fatal(err)
		}
		if _, _, err := sess.RefineMotion(ctx, r.Steps/2); err != nil {
			t.Fatal(err)
		}
		sess.Release()
		if err := pl.Unserve(a); err != nil {
			t.Fatal(err)
		}
		if err := pl.Serve(b, 0); err != nil {
			t.Fatal(err)
		}
		if spoil {
			clear(sess.motion.in[:r.Frames*int(m.Container.Vision().Motion.Dim)])
		}
		if _, _, err := sess.RefineMotion(ctx, 0); err != nil {
			t.Fatal(err)
		}
		if sess.lease.Instance != b {
			t.Fatal("the session's second half was not leased the card's instance")
		}
		got, err := sess.Motion(ctx)
		if err != nil {
			t.Fatal(err)
		}
		sess.Release()
		if err := pl.Unserve(b); err != nil {
			t.Fatal(err)
		}
		return slices.Clone(got.Rows)
	}
	e := motionNMSE(move(false), want[1])
	if e > bound {
		t.Fatalf("a session moved from the CPU device's instance to %s's mid-motion: NMSE %.3e (bound %.0e)", name, e, bound)
	}
	if v := motionNMSE(move(true), want[1]); v < 1e-4 {
		t.Fatalf("VIOLATION: the session's frames cleared at the move make a motion within NMSE %.3e", v)
	}
	t.Logf("a session moved between instances on the CPU device and %s mid-motion: NMSE %.3e", name, e)
}
