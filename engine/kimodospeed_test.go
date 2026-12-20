package engine

import (
	"fmt"
	"maps"
	"os"
	"slices"
	"strconv"
	"strings"
	"testing"
	"time"

	"github.com/jitllm/jitllm/engine/device/cpudev"
	"github.com/jitllm/jitllm/engine/device/gpu"
	"github.com/jitllm/jitllm/format/jlm"
	"github.com/jitllm/jitllm/model"
	"github.com/jitllm/jitllm/nn"
)

// TestKimodoMotionSpeed times the golden's longest motion (300 frames) from
// its text: the text's encoding, then each step's entry, blocks (the root
// stage's and the body stage's) and head, then the readout, with each
// stage's rate in GFLOP/s of its matrix products. A measurement:
// JITLLM_KIMODO_SPEED=n steps (100, the publisher's default, by default),
// every block on the device JITLLM_KIMODO_DEV names (the CPU device
// unset).
func TestKimodoMotionSpeed(t *testing.T) {
	v := os.Getenv("JITLLM_KIMODO_SPEED")
	if v == "" {
		t.Skip("a measurement: set JITLLM_KIMODO_SPEED=steps")
	}
	steps, err := strconv.Atoi(v)
	if err != nil || steps < 1 {
		t.Fatalf("JITLLM_KIMODO_SPEED=%q", v)
	}
	c := kimodoMotionGolden(t)["long"]
	m, err := model.Open(kimodoMotion(t))
	if err != nil {
		t.Fatal(err)
	}
	defer m.Close()
	var opts []Option
	prof := os.Getenv("JITLLM_KIMODO_PROF") != ""
	if prof {
		opts = append(opts, WithProfile(true))
	}
	s := testInstance(t, m, 256, opts...)
	defer s.Close()
	where := "the CPU device"
	var gd *gpu.GPU
	if dev := os.Getenv("JITLLM_KIMODO_DEV"); dev != "" {
		gd, err = openGPU(t, gpu.WithDevices(dev))
		if err != nil || gd == nil {
			t.Fatalf("%s: %v", dev, err)
		}
		defer gd.Close()
		if err := s.PlaceChain(jlm.ReadsRows, gd, len(rowsGraphs(m).Blocks)); err != nil {
			t.Fatalf("%s: %v (%s)", dev, err, gd.Err())
		}
		where = dev
	}
	mo := statedOf(m, jlm.ReadsRows)
	req := MotionRequest{Text: c.Text, Frames: c.Frames, Steps: steps, CFG: c.CFG, Heading: c.Heading, Noise: c.Noise}
	t0 := time.Now()
	if _, err := s.motionBegin(&req); err != nil {
		t.Fatal(err)
	}
	begin := time.Since(t0)
	mr := runOf(s, jlm.ReadsRows).steps
	tr := mr.tr
	tg := rowsGraphs(s.m)
	ch := tr.parts.(nn.ChainedParts)
	nl := int(blocksOf(s.m, jlm.ReadsRows)) / 2
	var entry, head time.Duration
	stage := make([]time.Duration, 2)
	first := time.Duration(0)
	if gd != nil && prof {
		gd.Counters().SetCUDAKernelTiming(true)
		gd.Counters().CUDAKernelTimes()
	}
	leave := s.fr.Enter()
	for i := steps - 1; i >= 0; i-- {
		ts := time.Now()
		mr.stepWords(i)
		cl := tg.Classes[0]
		tr.size(cl.Rows, 0)
		tr.posTab[0] = uint32(mr.live)
		e := cl.Entry[0]
		o := e.Values[e.Out[0]]
		cur := tr.act[0][:o.Rows*o.Width]
		if err := tr.entry(cl.BandRuns[0], 0, 0, mr.words, cl.Rows, cur); err != nil {
			t.Fatal(err)
		}
		entry += time.Since(ts)
		tr.posTab[0] = uint32(mr.live)
		k := 0
		for b, g := range tg.Blocks {
			tb := time.Now()
			li := tr.base + b
			o := g.Values[g.Out[0]]
			out := tr.act[(b+1)%2][:o.Rows*o.Width]
			if dev := tr.chainDev(b); dev != nil {
				n := g.Values[g.In[0]].Rows
				if !dev.RunRows(tr.chainParts[b], n, tr.req[:tr.blockReq], tr.posTab[:n+1], nil, cur, out) {
					t.Fatalf("block %d did not run on its device: %s", b, gd.Err())
				}
			} else {
				w, err := tr.lease.Ensure(li)
				if err != nil {
					t.Fatal(err)
				}
				if err := ch.ChainBlock(b, li, w, tr.req, tr.posTab, [][]float32{cur}, out); err != nil {
					t.Fatal(err)
				}
			}
			if k < len(tg.HeadFrom) && tg.HeadFrom[k] == b {
				copy(tr.kept[k], out)
				k++
			}
			cur = out
			stage[min(b/nl, 1)] += time.Since(tb)
		}
		th := time.Now()
		tr.headIn[0] = cur
		copy(tr.headIn[1:], tr.kept)
		if err := ch.ChainHead(tr.req, tr.posTab, mr.words, tr.headIn, mr.out); err != nil {
			t.Fatal(err)
		}
		n := mr.frames * int(outOf(s.m, jlm.ReadsRows))
		copy(mr.in[:n], mr.out[:n])
		head += time.Since(th)
		if i == steps-1 {
			first = time.Since(ts)
		}
	}
	tr0 := time.Now()
	if _, err := runOf(s, jlm.ReadsRows).steps.readout(); err != nil {
		t.Fatal(err)
	}
	readout := time.Since(tr0)
	leave()
	total := time.Since(t0)
	// A block's matrix products over its live rows: q, k, v and the output
	// (4 E^2), the two feed-forward matrices (2 E F), and attention's scores
	// and values over each window's rows (2 R E a row).
	E, F, R, live := float64(embdOf(s.m, jlm.ReadsRows)), float64(segOf(s.m, jlm.ReadsRows).NFFN), float64(int(mo.CondRows)+2+c.Frames), float64(mr.live)
	flops := 2 * live * (4*E*E + 2*E*F + 2*R*E)
	fs := float64(steps)
	var b strings.Builder
	fmt.Fprintf(&b, "%s: %d frames, %d steps, %d live rows a step, %d blocks: total %v; the text %v; the readout %v\n",
		where, c.Frames, steps, mr.live, len(tg.Blocks), total.Round(time.Millisecond), begin.Round(time.Millisecond), readout.Round(time.Millisecond))
	fmt.Fprintf(&b, "  a step: %.1f ms (the first %.1f ms): entry %.2f ms, root stage %.1f ms, body stage %.1f ms, head %.2f ms\n",
		float64((entry+stage[0]+stage[1]+head).Microseconds())/1e3/fs, float64(first.Microseconds())/1e3,
		float64(entry.Microseconds())/1e3/fs, float64(stage[0].Microseconds())/1e3/fs, float64(stage[1].Microseconds())/1e3/fs, float64(head.Microseconds())/1e3/fs)
	for i, d := range stage {
		fmt.Fprintf(&b, "  stage %d: a block %.2f ms, %.1f GFLOP/s of its %.2f GFLOP\n", i, float64(d.Microseconds())/1e3/fs/float64(nl),
			flops*fs*float64(nl)/d.Seconds()/1e9, flops/1e9)
	}
	if ct, ok := tr.parts.(*cpudev.Statement); ok && prof {
		type row struct {
			name        string
			calls       []int
			nanos, runs int64
		}
		by := map[string]*row{}
		var tot int64
		for _, f := range ct.ChainForms() {
			for i := range f.Codes {
				p := f.Codes[i].Profile()
				r := by[p.Name]
				if r == nil {
					r = &row{name: p.Name, calls: p.Calls}
					by[p.Name] = r
				}
				r.nanos += p.Nanos
				r.runs += p.Runs
				tot += p.Nanos
			}
		}
		rows := slices.SortedFunc(maps.Values(by), func(a, b *row) int { return int(b.nanos - a.nanos) })
		fmt.Fprintf(&b, "  the blocks' kernels: %.1f ms a step\n", float64(tot)/1e6/fs)
		for _, r := range rows[:min(len(rows), 25)] {
			fmt.Fprintf(&b, "    %-90.90s %9.2f ms a step %5.1f%%  launches a step %5.1f calls %v\n", r.name, float64(r.nanos)/1e6/fs, 100*float64(r.nanos)/float64(max(tot, 1)), float64(r.runs)/fs, r.calls)
		}
	}
	if gd != nil && prof {
		us, n := gd.Counters().CUDAKernelTimes()
		gd.Counters().SetCUDAKernelTiming(false)
		names := slices.SortedFunc(maps.Keys(us), func(a, b string) int { return int(us[b] - us[a]) })
		var tot float64
		for _, k := range names {
			tot += us[k]
		}
		fmt.Fprintf(&b, "  the card's kernels: %.1f ms a step\n", tot/1e3/fs)
		for _, k := range names[:min(len(names), 20)] {
			fmt.Fprintf(&b, "    %-90.90s %9.2f ms a step %5.1f%%  launches a step %5.1f\n", k, us[k]/1e3/fs, 100*us[k]/tot, float64(n[k])/fs)
		}
	}
	t.Log(b.String())
}
