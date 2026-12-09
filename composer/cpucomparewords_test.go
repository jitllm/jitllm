package composer

import (
	"fmt"
	"testing"

	"github.com/jitllm/jitllm/format/jlm"
	"github.com/jitllm/jitllm/graph"
)

// CompareWordsShapes are the rows and widths a stated compare of words is
// formed at: one row ragged from one word to several vectors of them, then
// a word a row, then both.
func CompareWordsShapes() [][2]int {
	var s [][2]int
	for _, w := range []int{1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 24, 33} {
		s = append(s, [2]int{1, w})
	}
	for _, r := range []int{2, 3, 5, 9, 17} {
		s = append(s, [2]int{r, 1})
	}
	return append(s, [2]int{3, 7}, [2]int{5, 17})
}

// CompareWordsGraph is a stated expression over a row of words x into a
// word a word, each output the bits of nine compares of u32 words: x <
// 2^31, 2^31-1 < x, x < 2^32-1, x < y and y < x where y = x + 2^31-1 wraps,
// 0 < x, x < 1, and two of words the form knows, 2^32-1 < 7 and 2^31-1 <
// 2^31.
func CompareWordsGraph(width int) *graph.Graph {
	in := graph.Arg{Kind: graph.ArgIn, Index: 0}
	k := func(v uint32) graph.Arg { return graph.Arg{Kind: graph.ArgConst, Const: float64(v)} }
	tm := func(i int) graph.Arg { return graph.Arg{Kind: graph.ArgTerm, Index: i} }
	fn := func(f graph.MapFn, a, b graph.Arg) graph.Term { return graph.Term{Fn: f, Args: [3]graph.Arg{a, b}} }
	terms := []graph.Term{
		fn(graph.MapLess, in, k(1<<31)),
		fn(graph.MapLess, k(1<<31-1), in),
		fn(graph.MapLess, in, k(1<<32-1)),
		fn(graph.MapAdd, in, k(1<<31-1)),
		fn(graph.MapLess, in, tm(3)),
		fn(graph.MapLess, tm(3), in),
		fn(graph.MapLess, k(0), in),
		fn(graph.MapLess, in, k(1)),
		fn(graph.MapLess, k(1<<32-1), k(7)),
		fn(graph.MapLess, k(1<<31-1), k(1<<31)),
	}
	acc := tm(0)
	for bit, t := range []int{1, 2, 4, 5, 6, 7, 8, 9} {
		terms = append(terms, fn(graph.MapShl, tm(t), k(uint32(bit+1))))
		terms = append(terms, fn(graph.MapOr, acc, tm(len(terms)-1)))
		acc = tm(len(terms) - 1)
	}
	b := graph.New()
	x := b.In("x", width)
	b.G.Values[x].Elem = graph.ElemU32
	out := b.Expr("cmp", width, terms, nil, x)
	b.G.Values[out].Elem = graph.ElemU32
	b.Out(out)
	return b.G
}

// CompareWordsInput is n words: zero, one, 2^31-1, 2^31 and 2^32-1 in turn,
// then words of either half.
func CompareWordsInput(n int) []uint32 {
	specials := []uint32{0, 1, 1<<31 - 1, 1 << 31, 1<<32 - 1}
	w := make([]uint32, n)
	s := uint32(0x9E3779B9)
	for i := range w {
		if i < 2*len(specials) {
			w[i] = specials[i%len(specials)]
			continue
		}
		s = s*1664525 + 1013904223
		w[i] = s
	}
	return w
}

// CompareWordsWant is CompareWordsGraph's word for x, its compares ordered
// as less orders words.
func CompareWordsWant(x uint32, less func(a, b uint32) bool) uint32 {
	y := x + 1<<31 - 1
	var w uint32
	for bit, c := range []bool{less(x, 1<<31), less(1<<31-1, x), less(x, 1<<32-1), less(x, y), less(y, x), less(0, x), less(x, 1), less(1<<32-1, 7), less(1<<31-1, 1<<31)} {
		if c {
			w |= 1 << bit
		}
	}
	return w
}

// CompareUnsigned and CompareSigned are the two orders of words a compare
// may take.
func CompareUnsigned(a, b uint32) bool { return a < b }
func CompareSigned(a, b uint32) bool   { return int32(a) < int32(b) }

// TestComposedCPUCompareWords forms CompareWordsGraph on the CPU device at
// every shape CompareWordsShapes names -- the words in vector lanes and in
// general registers, ragged -- over words straddling 2^31, with guard words
// after the output: every output word is its compares' bits as u32 words
// order. The same form runs on the cards (TestComposedGPUCompareWords). A
// u32 compared signed parts from it on every word across 2^31.
func TestComposedCPUCompareWords(t *testing.T) { gateComposedCPUCompareWords(t, hostArm()) }
func gateComposedCPUCompareWords(t *testing.T, cpuOn cpuArm) {
	ran, parted := 0, 0
	for _, sh := range CompareWordsShapes() {
		rows, width := sh[0], sh[1]
		name := fmt.Sprintf("%d rows of %d words", rows, width)
		g := CompareWordsGraph(width)
		_, codes, err := Default().Form(Request{Graph: g, Formats: map[jlm.Role]jlm.Type{}, Step: Step{Rows: rows, Page: 64, Keys: 1}, Device: cpuDevice(cpuOn)})
		if err != nil {
			t.Fatalf("%s: %v", name, err)
		}
		xs := CompareWordsInput(rows * width)
		vals := map[graph.ValueID][]uint32{g.In[0]: xs}
		if err := runCPUGridValues(cpuOn, codes, g, vals, [3][]uint32{}, nil, func(graph.ValueID) int { return rows }, nil); err != nil {
			t.Fatalf("%s: %v", name, err)
		}
		got := vals[g.Out[0]]
		bad := 0
		for i, x := range xs {
			want := CompareWordsWant(x, CompareUnsigned)
			if got[i] != want {
				bad++
				if bad <= 4 {
					t.Errorf("%s: word %d, %#x: bits %09b, want %09b", name, i, x, got[i], want)
				}
			}
			if want != CompareWordsWant(x, CompareSigned) {
				parted++
			}
		}
		if bad > 0 {
			t.Errorf("%s: %d of %d words' compares out of order", name, bad, len(xs))
			continue
		}
		ran++
	}
	if ran != len(CompareWordsShapes()) {
		t.Fatalf("%d of %d shapes held", ran, len(CompareWordsShapes()))
	}
	if parted == 0 {
		t.Fatal("the signed order agrees with every word: the gate cannot see a signed compare")
	}
	t.Logf("%d shapes held to the u32 order; %d words part from the signed order", ran, parted)
}
