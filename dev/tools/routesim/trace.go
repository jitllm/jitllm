package main

import (
	"bufio"
	"encoding/binary"
	"fmt"
	"io"
	"math"
	"os"
	"slices"
)

// routeMagic opens each record of cmd/jitllm's routing trace (routetrace.go).
const routeMagic = 0x32525452

// row is one row's routing at one block: its picks, the router's 32 best
// experts by its product (best first) and, for a decode row, the next
// block's router applied to this block's input (next32, best first).
type row struct {
	pos    int
	picks  []uint32
	top32  []uint32
	next32 []uint32
}

// session is one traced run: its prompt rows and its decode steps, each a
// row a block.
type session struct {
	name   string
	k      int
	blocks int
	// prompt[li] is block li's prompt rows in position order.
	prompt [][]row
	// steps[t][li] is decode step t's row at block li.
	steps [][]row
	// agree counts decode rows whose product's top-k is the selection.
	agree, rows int
}

// routers is each block's router weight, rows of k floats, and the scale c
// its code reads its input at (the product is c * W * in), fitted.
type routers struct {
	w     [][]float32
	k     int
	scale float64
}

type record struct {
	li, n, k, w, e int
	step           bool
	pos, picks     []uint32
	in, out        []float32
}

func readRecord(r io.Reader, rec *record) error {
	var h [7]uint32
	if err := binary.Read(r, binary.LittleEndian, &h); err != nil {
		return err
	}
	if h[0] != routeMagic {
		return fmt.Errorf("bad record magic %#x", h[0])
	}
	rec.li, rec.n, rec.k, rec.w, rec.e, rec.step = int(h[1]), int(h[2]), int(h[3]), int(h[4]), int(h[5]), h[6]&1 != 0
	rec.pos = slices.Grow(rec.pos[:0], rec.n)[:rec.n]
	rec.picks = slices.Grow(rec.picks[:0], rec.n*rec.k)[:rec.n*rec.k]
	rec.in = slices.Grow(rec.in[:0], rec.n*rec.w)[:rec.n*rec.w]
	rec.out = slices.Grow(rec.out[:0], rec.n*rec.e)[:rec.n*rec.e]
	for _, v := range []any{rec.pos, rec.picks, rec.in, rec.out} {
		if err := binary.Read(r, binary.LittleEndian, v); err != nil {
			return err
		}
	}
	return nil
}

// topN is the n largest of v's indices, best first.
func topN(v []float32, n int) []uint32 {
	idx := make([]uint32, len(v))
	for i := range idx {
		idx[i] = uint32(i)
	}
	slices.SortStableFunc(idx, func(a, b uint32) int {
		switch {
		case v[a] > v[b]:
			return -1
		case v[a] < v[b]:
			return 1
		}
		return 0
	})
	return idx[:min(n, len(idx))]
}

// readSession reads one trace file. rt, where given, ranks the next block's
// router over each decode row's input.
func readSession(name, path string, nBlocks int, rt *routers) (*session, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer f.Close()
	br := bufio.NewReaderSize(f, 1<<20)
	s := &session{name: name, blocks: nBlocks, prompt: make([][]row, nBlocks)}
	var rec record
	type single struct {
		li int
		r  row
	}
	var singles []single
	promptLen := 0
	prod := make([]float32, 0, 512)
	for {
		if err := readRecord(br, &rec); err != nil {
			if err == io.EOF {
				break
			}
			return nil, fmt.Errorf("%s: %w", path, err)
		}
		s.k = rec.k
		if rec.li >= nBlocks {
			return nil, fmt.Errorf("%s: block %d of %d", path, rec.li, nBlocks)
		}
		for i := range rec.n {
			r := row{pos: int(rec.pos[i]), picks: slices.Clone(rec.picks[i*rec.k : (i+1)*rec.k])}
			if rec.e > 0 && rec.step {
				o := rec.out[i*rec.e : (i+1)*rec.e]
				r.top32 = topN(o, 32)
				s.rows++
				if sameSet(r.top32[:rec.k], r.picks) {
					s.agree++
				}
			}
			if rec.step && rt != nil && rec.w > 0 && rec.li+1 < nBlocks {
				in := rec.in[i*rec.w : (i+1)*rec.w]
				w := rt.w[rec.li+1]
				prod = prod[:0]
				for e := 0; e+rt.k <= len(w); e += rt.k {
					var acc float64
					for j, x := range w[e : e+rt.k] {
						acc += float64(x) * float64(in[j])
					}
					prod = append(prod, float32(acc))
				}
				r.next32 = topN(prod, 32)
			}
			if rec.step {
				singles = append(singles, single{rec.li, r})
			} else {
				s.prompt[rec.li] = append(s.prompt[rec.li], r)
				promptLen = max(promptLen, r.pos+1)
			}
		}
	}
	// A call that ran one row is traced as a step whatever the row is
	// (cpudev.Routed.Step is set from the call's width): a row at a position
	// the batched blocks ran as the prompt is a prompt row run singly.
	base := promptLen
	if base == 0 && len(singles) > 0 {
		base = singles[0].r.pos
	}
	for _, x := range singles {
		if x.r.pos < promptLen {
			s.prompt[x.li] = append(s.prompt[x.li], x.r)
			continue
		}
		t := x.r.pos - base
		for t >= len(s.steps) {
			s.steps = append(s.steps, make([]row, nBlocks))
		}
		s.steps[t][x.li] = x.r
	}
	// A step whose blocks are not all traced (a run cut short) is dropped.
	for len(s.steps) > 0 && s.steps[len(s.steps)-1][nBlocks-1].picks == nil {
		s.steps = s.steps[:len(s.steps)-1]
	}
	return s, nil
}

// firstStep is the position of s's first decode step.
func firstStep(s *session) int {
	if len(s.steps) == 0 {
		return 0
	}
	for _, r := range s.steps[0] {
		if r.picks != nil {
			return r.pos
		}
	}
	return 0
}

func sameSet(a, b []uint32) bool {
	return len(a) == len(b) && !slices.ContainsFunc(a, func(x uint32) bool { return !slices.Contains(b, x) })
}

// fitScale fits c in product = c * W * in over a decode record, and the
// worst relative residual, to check the trace's input is the router's.
func fitScale(rt *routers, li int, in, out []float32) (c, resid float64) {
	w := rt.w[li]
	var num, den float64
	wx := make([]float64, len(out))
	for e := range out {
		var acc float64
		for j, x := range w[e*rt.k : (e+1)*rt.k] {
			acc += float64(x) * float64(in[j])
		}
		wx[e] = acc
		num += acc * float64(out[e])
		den += acc * acc
	}
	c = num / den
	var worst, scale float64
	for e := range out {
		scale = max(scale, math.Abs(float64(out[e])))
	}
	for e := range out {
		worst = max(worst, math.Abs(c*wx[e]-float64(out[e]))/scale)
	}
	return c, worst
}
