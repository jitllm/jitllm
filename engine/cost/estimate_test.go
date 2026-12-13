package cost

import (
	"math"
	"testing"
	"time"

	"github.com/jitllm/jitllm/composer"
	"github.com/jitllm/jitllm/format/jlm"
)

// estimateRun is each kernel's estimate when the whole model runs on d at
// step s, in order.
func estimateRun(t *testing.T, d Device, s composer.Step) ([]*composer.Kernel, []Cost) {
	t.Helper()
	f := composing(t, composeModel()+".jlm")
	parts, err := composer.Front(f, false)
	if err != nil {
		t.Fatal(err)
	}
	var run []composer.PartPlan
	for _, p := range parts {
		run = append(run, composer.PartPlan{Part: p, Device: d.Device})
	}
	ks, err := composer.Default().Kernels(f, run, 0, s)
	if err != nil {
		t.Fatal(err)
	}
	m := costModel{d: d, s: s, keys: composer.NewStorageKeys(parts)}
	var cs []Cost
	for _, k := range ks {
		cs = append(cs, m.cost(k))
	}
	return ks, cs
}

func testCPU() Device {
	return Device{Device: composer.Device{Kind: composer.DeviceCPU, Slots: 6, Lanes: 8, ExactDiv: true}, Bandwidth: 40e9, Thread: 15e9, Launch: 50e-9,
		Caches: [3]Cache{{Bytes: 32 << 10, Rate: Rate{Thread: 100e9}}, {Bytes: 1 << 20, Rate: Rate{Thread: 50e9}}, {Bytes: 12 << 20, Rate: Rate{Thread: 30e9}}},
		Rates:  [NumClasses]Rate{ClassFloat: {Thread: 8e9}}}
}

func testGPU() Device {
	return Device{Device: composer.Device{Kind: composer.DeviceGPU, Slots: 80 * 2048, Lanes: 32}, Bandwidth: 800e9, Thread: 2e7, Launch: 4e-6,
		Caches: [3]Cache{{Bytes: 6 << 20, Rate: Rate{Total: 2.5e12}}}, Rates: [NumClasses]Rate{ClassFloat: {Total: 14e12}}}
}

// TestEstimateDecidesEveryTrip holds the estimate to deciding every loop's
// trips from the step on both devices.
func TestEstimateDecidesEveryTrip(t *testing.T) {
	for _, d := range []Device{testCPU(), testGPU()} {
		_, cs := estimateRun(t, d, composer.Step{Rows: 1, Page: 64, Keys: 5})
		for i, c := range cs {
			if c.Unknown > 0 {
				t.Errorf("%v kernel %d: %d loops whose trips the step does not decide", d.Kind, i, c.Unknown)
			}
		}
	}
}

// TestEstimateGrowsWithTheHistory holds the bytes a step moves to growing
// by the same amount for each equal step of the history's length, and
// growing at all.
func TestEstimateGrowsWithTheHistory(t *testing.T) {
	for _, d := range []Device{testCPU(), testGPU()} {
		var bytes []int64
		for _, keys := range []int{8, 16, 24} {
			_, cs := estimateRun(t, d, composer.Step{Rows: 1, Page: 64, Keys: keys})
			var n int64
			for _, c := range cs {
				n += c.Bytes
			}
			bytes = append(bytes, n)
		}
		if a, b := bytes[1]-bytes[0], bytes[2]-bytes[1]; a <= 0 || a != b {
			t.Errorf("%v: bytes at 8, 16, 24 positions %v: steps %d and %d", d.Kind, bytes, a, b)
		}
		t.Logf("%v: bytes at 8, 16, 24 positions %v", d.Kind, bytes)
	}
}

// TestEstimateServesReuseFromCache holds a step's later reads of what it
// wrote to its caches where the device has them, and to its memory where
// it has none.
func TestEstimateServesReuseFromCache(t *testing.T) {
	s := composer.Step{Rows: 1, Page: 64, Keys: 5}
	_, cached := estimateRun(t, testCPU(), s)
	bare := testCPU()
	bare.Caches = [3]Cache{}
	_, none := estimateRun(t, bare, s)
	var hit, miss, total int64
	for i := range cached {
		hit += cached[i].Served[0] + cached[i].Served[1] + cached[i].Served[2]
		miss += none[i].Served[0] + none[i].Served[1] + none[i].Served[2]
		total += cached[i].Bytes
	}
	if hit == 0 || miss != 0 {
		t.Errorf("served from caches: %d with caches, %d without", hit, miss)
	}
	t.Logf("%d bytes from caches of %d unique", hit, total)
}

// TestEstimateReadsTheHeadOnce holds the kernel that reads the model's
// largest weight, the head's projection, to moving that weight once: its
// bytes at least the weight's and no more than the weight's, the logits it
// writes and the row it reads.
func TestEstimateReadsTheHeadOnce(t *testing.T) {
	for _, d := range []Device{testCPU(), testGPU()} {
		ks, cs := estimateRun(t, d, composer.Step{Rows: 1, Page: 64, Keys: 5})
		var weight, out, got int64
		for i, k := range ks {
			for _, b := range k.Bufs {
				if b.Operand.Kind != composer.OperandWeight || b.Shape == nil {
					continue
				}
				n := int64(composer.ElemBytes(b))
				for _, x := range b.Shape {
					n *= int64(x)
				}
				if n > weight {
					weight, got = n, cs[i].Bytes
					out = int64(4 * b.Shape[0])
				}
			}
		}
		if got < weight || got > weight+out+4*1024 {
			t.Errorf("%v: the head's kernel moves %d bytes for a weight of %d", d.Kind, got, weight)
		}
		t.Logf("%v: the head's kernel moves %d bytes, its weight %d", d.Kind, got, weight)
	}
}

// TestEstimateMovesTheWeightsOnce holds a real model's step on each CPU in
// the table to the bytes its weights are: within a tenth of them at one
// row, and at sixteen within a further quarter, the activations the rows
// write and read between kernels. A CPU form deals a weight's rows over
// its workers' calls and walks them by cursors, one stepping back over the
// weight for each row: each call and each row reads the weight's places
// once. A k-quant's planes are flat buffers, their scales read a few bytes
// a run by vector loads that overlap: a plane's distinct bytes are at most
// its extent's.
func TestEstimateMovesTheWeightsOnce(t *testing.T) {
	for _, name := range []string{"Qwen3-0.6B-Q8_0.jlm", "Llama-3.2-1B-Instruct-Q4_K_M.jlm"} {
		t.Run(name, func(t *testing.T) { movesTheWeightsOnce(t, name) })
	}
}

func movesTheWeightsOnce(t *testing.T, name string) {
	f := composing(t, name)
	var weights int64
	for _, e := range f.Entries() {
		n, err := jlm.StoredBytes(e.Type, e.Dims, e.NDim)
		if err != nil {
			t.Fatal(err)
		}
		weights += int64(n)
	}
	r := composer.Default()
	cpus := 0
	for _, p := range Hardware() {
		if p.Device.Kind != composer.DeviceCPU {
			continue
		}
		cpus++
		for _, at := range []struct {
			rows int
			most float64
		}{{1, 1.1}, {16, 1.35}} {
			c, err := Estimate(r, f, composer.Step{Rows: at.rows, Page: 64, Keys: 1}, func(composer.Part) Device { return p.Device })
			if err != nil {
				t.Fatal(err)
			}
			x := float64(c.Bytes) / float64(weights)
			if x < 0.95 || x > at.most {
				t.Errorf("%s, %d rows: %d bytes, %.3f times the weights' %d", p.Name, at.rows, c.Bytes, x, weights)
			}
			t.Logf("%s, %d rows: %.2f ms, %d bytes, %.3f times the weights'", p.Name, at.rows, c.Seconds*1e3, c.Bytes, x)
		}
	}
	if cpus == 0 {
		t.Fatal("no CPU in the table")
	}
}

// countingFormer counts the runs r forms.
type countingFormer struct {
	r Former
	n int
}

func (c *countingFormer) Kernels(f composer.Model, run []composer.PartPlan, first int, s composer.Step) ([]*composer.Kernel, error) {
	c.n++
	return c.r.Kernels(f, run, first, s)
}

// TestKeptPricesWithoutForming prices a model on each device once, then
// every placement of its first parts on the card and the rest on the host,
// and the history short of the step it was formed at, from kept kernels:
// holding them to forming nothing and to the estimate of kernels formed
// afresh, exactly. A step of more keys forms again, for twice the keys,
// and priced there is the estimate of kernels formed there afresh.
func TestKeptPricesWithoutForming(t *testing.T) {
	f := composing(t, composeModel()+".jlm")
	parts, err := composer.Front(f, false)
	if err != nil {
		t.Fatal(err)
	}
	cpu, gpu := testCPU(), testGPU()
	first := func(k int) Placement {
		on := map[[2]int]Device{}
		for i, p := range parts {
			on[[2]int{int(p.Kind), p.Block}] = map[bool]Device{true: gpu, false: cpu}[i < k]
		}
		return func(p composer.Part) Device { return on[[2]int{int(p.Kind), p.Block}] }
	}
	n := &countingFormer{r: composer.Default()}
	kept := Keep(n, f)
	s := composer.Step{Rows: 1, Page: 64, Keys: 9}
	for _, k := range []int{0, len(parts)} {
		if _, err := Estimate(kept, f, s, first(k)); err != nil {
			t.Fatal(err)
		}
	}
	formed := n.n
	if formed != 2*len(parts) || kept.Formed() != formed {
		t.Fatalf("%d parts on two devices formed %d runs, %d kept", len(parts), formed, kept.Formed())
	}
	fresh := composer.Default()
	for _, st := range []composer.Step{s, {Rows: 1, Page: 64, Keys: 5}} {
		for k := range len(parts) + 1 {
			got, err := Estimate(kept, f, st, first(k))
			if err != nil {
				t.Fatal(err)
			}
			if n.n != formed {
				t.Fatalf("%d keys, the first %d parts on the card: formed %d runs", st.Keys, k, n.n-formed)
			}
			if st.Keys != s.Keys {
				continue
			}
			want, err := Estimate(fresh, f, st, first(k))
			if err != nil {
				t.Fatal(err)
			}
			if got != want {
				t.Errorf("the first %d parts on the card: kept %+v, formed afresh %+v", k, got, want)
			}
		}
	}
	more := composer.Step{Rows: 1, Page: 64, Keys: 17}
	if _, err := Estimate(kept, f, more, first(1)); err != nil {
		t.Fatal(err)
	}
	if n.n == formed {
		t.Fatalf("%d keys, past the %d formed for: formed nothing", more.Keys, s.Keys)
	}
	formed = n.n
	twice := composer.Step{Rows: 1, Page: 64, Keys: 2 * s.Keys}
	got, err := Estimate(kept, f, twice, first(1))
	if err != nil {
		t.Fatal(err)
	}
	want, err := Estimate(fresh, f, twice, first(1))
	if err != nil {
		t.Fatal(err)
	}
	if n.n != formed || got != want {
		t.Errorf("%d keys: formed %d runs, kept %+v, formed afresh %+v", twice.Keys, n.n-formed, got, want)
	}
}

// TestBookPricesEveryK holds a Book of a real model to pricing the first k
// blocks on a card, for every k, in milliseconds, from its statement alone
// and from its formed kernels once formed; and the statement's price of
// each to the formed price within [bookLow, bookHigh], on a host and on a
// card of the table.
func TestBookPricesEveryK(t *testing.T) {
	f := composing(t, "Qwen3-0.6B-Q8_0.jlm")
	host, ok := Known("Intel(R) Xeon(R) CPU E5-2680 v4 @ 2.40GHz", "amd64")
	card, ok2 := Known("Tesla V100-SXM2-16GB", "ptx")
	if !ok || !ok2 {
		t.Fatal("the table lost the Xeon E5-2680 v4 or the V100")
	}
	b, err := NewBook(f)
	if err != nil {
		t.Fatal(err)
	}
	s := composer.Step{Rows: 1, Page: 64, Keys: 512}
	every := func(what string) []Price {
		t0 := time.Now()
		ps := b.EveryK(host.Device, card.Device, s)
		took := time.Since(t0)
		t.Logf("%s: %d placements priced in %v", what, len(ps), took)
		if took > bookTook {
			t.Errorf("%s: %d placements took %v, more than %v", what, len(ps), took, bookTook)
		}
		return ps
	}
	stated := every("stated")
	if err := b.Form(composer.Default(), s, host.Device, card.Device); err != nil {
		t.Fatal(err)
	}
	for _, d := range []Device{host.Device, card.Device} {
		if n := b.Formed(d); n != len(b.Parts()) {
			t.Fatalf("%v: %d of %d parts formed", d.Kind, n, len(b.Parts()))
		}
	}
	formed := every("formed")
	for k := range formed {
		if formed[k].Formed != formed[k].Parts {
			t.Errorf("k=%d: %d of %d parts priced from formed kernels", k, formed[k].Formed, formed[k].Parts)
		}
		x := stated[k].Seconds / formed[k].Seconds
		if x < bookLow || x > bookHigh {
			t.Errorf("k=%d: stated %.3f ms, formed %.3f ms: %.2fx, outside [%.2f, %.2f]", k, stated[k].Seconds*1e3, formed[k].Seconds*1e3, x, bookLow, bookHigh)
		}
		if k%7 == 0 || k == len(formed)-1 {
			t.Logf("k=%d: stated %.3f ms, formed %.3f ms: %.2fx", k, stated[k].Seconds*1e3, formed[k].Seconds*1e3, x)
		}
	}
	whole, err := Estimate(composer.Default(), f, s, func(composer.Part) Device { return card.Device })
	if err != nil {
		t.Fatal(err)
	}
	t.Logf("every part on the card: the book's %.3f ms, Estimate's %.3f ms", formed[len(formed)-1].Seconds*1e3, whole.Seconds*1e3)
}

// bookTook is the most pricing every placement of a model's first k blocks
// may take; bookLow and bookHigh bound the statement's price against the
// formed one.
const (
	bookTook          = 50 * time.Millisecond
	bookLow, bookHigh = 0.7, 1.4
)

// TestBookStartsFromAPrior observes a model's steps on the host at twice
// their price, and holds a second book given the first's scales (Prior) to
// pricing at that scale before it observes anything, where a book given
// none prices at one; a later run's steps still move a prior; and a scale
// that is not finite and positive is no prior.
func TestBookStartsFromAPrior(t *testing.T) {
	f := composing(t, composeModel()+".jlm")
	host := testCPU()
	s := composer.Step{Rows: 1, Page: 64, Keys: 64}
	first, err := NewBook(f)
	if err != nil {
		t.Fatal(err)
	}
	all := first.FirstOn(0, false, host, host)
	base := first.Price(all, s).Seconds
	for range 40 {
		first.Observe(all, s, 2*base)
	}
	got := first.Scales()[host]
	if got.Steps != 40 || got.Scale < 1.9 || got.Scale > 2.05 {
		t.Fatalf("observed %+v, want a scale near 2 over 40 steps", got)
	}
	fresh, err := NewBook(f)
	if err != nil {
		t.Fatal(err)
	}
	if x := fresh.Price(all, s).Seconds / base; x != 1 {
		t.Fatalf("a book with no prior prices at %.3f of the statement", x)
	}
	second, err := NewBook(f)
	if err != nil {
		t.Fatal(err)
	}
	second.Prior(host, got)
	if x := second.Price(all, s).Seconds / base; x < 1.9 || x > 2.05 {
		t.Fatalf("a book given the prior prices at %.3f of the statement, want its scale", x)
	}
	for range 40 {
		second.Observe(all, s, 3*base)
	}
	if x := second.Price(all, s).Seconds / base; x < 2.2 || x > 3 {
		t.Fatalf("forty steps at 3x moved the prior of 2x to %.3f", x)
	}
	if sc := second.Scales()[host]; sc.Steps != 80 {
		t.Fatalf("the second book's scale is over %d steps, want its 40 and the prior's 40", sc.Steps)
	}
	for _, bad := range []Scale{{Scale: 0, Steps: 4}, {Scale: math.Inf(1), Steps: 4}, {Scale: math.NaN(), Steps: 4}, {Scale: 2, Steps: 0}} {
		b, err := NewBook(f)
		if err != nil {
			t.Fatal(err)
		}
		b.Prior(host, bad)
		if x := b.Price(all, s).Seconds / base; x != 1 {
			t.Fatalf("prior %+v priced at %.3f", bad, x)
		}
	}
}
