package sched

import "testing"

// TestOneRangeIsTheCyclicScan: a model's order of one range gives every
// block NextUse's distance, so a text model pages as the cyclic scan did.
func TestOneRangeIsTheCyclicScan(t *testing.T) {
	o := Order{{0, 36}}
	for cur := range 36 {
		for li := -1; li <= 40; li++ {
			if li == cur {
				continue
			}
			if got, want := o.NextUse(li, At{0, cur}), NextUse(li, cur, 0, 36); got != want {
				t.Fatalf("block %d from %d: %d, the cyclic scan's %d", li, cur, got, want)
			}
		}
	}
}

// TestTheOrderRunsItsRangesThenGoesRound: the blocks an input's rows cross, then the
// text's, which repeat. From the block the input's rows cross 40, its blocks run so far
// are not run again; the text's are reached after the input's rest, the
// text's last furthest; the head after the text's last block.
func TestTheOrderRunsItsRangesThenGoesRound(t *testing.T) {
	o := Order{{36, 68}, {0, 36}}
	at := At{0, 40}
	cases := []struct{ li, want int }{
		{41, 1}, {67, 27}, {39, Never}, {36, Never}, {0, 28}, {35, 63}, {68, Never},
	}
	for _, c := range cases {
		if got := o.NextUse(c.li, at); got != c.want {
			t.Errorf("block %d from %v: %d, want %d", c.li, at, got, c.want)
		}
	}
	if got := o.EndUse(at); got != 64 {
		t.Errorf("the head from %v: %d, want 64", at, got)
	}
	if got := o.NextUse(36, At{1, 10}); got != Never {
		t.Errorf("a block an input's rows cross during the text: %d, want Never", got)
	}
	if got := o.NextUse(5, At{1, 10}); got != 31 {
		t.Errorf("a text block behind the text's cursor: %d, want 31 (round the text)", got)
	}
}

// TestACallFindsItsPlace: the order's place follows the calls a device
// runs -- a range's later blocks, the next range, a range again (a second
// picture, a decode's next token), the next prompt's first range -- and a
// call off the order says so.
func TestACallFindsItsPlace(t *testing.T) {
	o := Order{{36, 68}, {0, 36}}
	steps := []struct {
		lo   int
		want At
		ok   bool
	}{
		{36, At{0, 35}, true}, // the picture
		{50, At{0, 49}, true}, // its blocks past a seam
		{36, At{0, 35}, true}, // a second picture
		{0, At{1, -1}, true},  // the text
		{20, At{1, 19}, true}, // its blocks past a seam
		{0, At{1, -1}, true},  // the next token
		{36, At{0, 35}, true}, // the next prompt's picture
		{70, At{1, -1}, false},
	}
	at := o.Start()
	if at != (At{1, -1}) {
		t.Fatalf("start %v, want the text before its first block", at)
	}
	for i, s := range steps {
		got, ok := o.Enter(at, s.lo)
		if got != s.want || ok != s.ok {
			t.Fatalf("call %d from block %d at %v: %v %v, want %v %v", i, s.lo, at, got, ok, s.want, s.ok)
		}
		at = got
		if ok {
			at.Cur = s.lo + 3
		}
	}
	if l := o.Locate(40); l != (At{0, 40}) {
		t.Fatalf("Locate(40) = %v", l)
	}
}
