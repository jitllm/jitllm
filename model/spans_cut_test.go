package model

import (
	"slices"
	"testing"
)

// TestSpansAreCutOnlyInsideTokens: a prompt of spans is cut at any row of a
// token span and at a boundary of a span of rows, never inside one.
func TestSpansAreCutOnlyInsideTokens(t *testing.T) {
	const nEmbd = 4
	spans := []Span{
		{Tokens: []int32{1, 2, 3, 4, 5}},
		{Embd: make([]float32, 3*nEmbd)},
		{Tokens: []int32{6, 7}},
	}
	// A token span reads as its ids, a span of rows as minus its count.
	flat := func(sp []Span) (out []int32) {
		for _, s := range sp {
			if s.Rows() {
				out = append(out, -int32(s.N(nEmbd)))
			} else {
				out = append(out, s.Tokens...)
			}
		}
		return out
	}
	for _, c := range []struct {
		n        int
		from, to []int32
	}{
		{0, []int32{1, 2, 3, 4, 5, -3, 6, 7}, nil},
		{2, []int32{3, 4, 5, -3, 6, 7}, []int32{1, 2}},
		{5, []int32{-3, 6, 7}, []int32{1, 2, 3, 4, 5}},
		{8, []int32{6, 7}, []int32{1, 2, 3, 4, 5, -3}},
		{9, []int32{7}, []int32{1, 2, 3, 4, 5, -3, 6}},
		{10, nil, []int32{1, 2, 3, 4, 5, -3, 6, 7}},
	} {
		from, ok := SpansFrom(spans, c.n, nEmbd)
		if !ok || !slices.Equal(flat(from), c.from) {
			t.Fatalf("SpansFrom %d: %v %v, want %v", c.n, flat(from), ok, c.from)
		}
		to, ok := SpansTo(spans, c.n, nEmbd)
		if !ok || !slices.Equal(flat(to), c.to) {
			t.Fatalf("SpansTo %d: %v %v, want %v", c.n, flat(to), ok, c.to)
		}
	}
	for _, n := range []int{6, 7} {
		if _, ok := SpansFrom(spans, n, nEmbd); ok {
			t.Fatalf("SpansFrom %d cut a span of rows", n)
		}
		if _, ok := SpansTo(spans, n, nEmbd); ok {
			t.Fatalf("SpansTo %d cut a span of rows", n)
		}
	}
}
