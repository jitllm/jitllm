package cost

import (
	"errors"
	"math"
	"sync"

	"github.com/jitllm/jitllm/composer"
)

// Book is what is known of one model's price, part by part and device by
// device, in three layers, each refining the one before:
//
//   - the statement's price (Stated), known of every part on any device
//     without forming anything;
//   - the formed price, each part's kernels formed alone on a device and
//     priced from their IR (Form), kept per part and device so no placement
//     forms them again;
//   - the observed price: steps the engine ran, timed (Observe), from which
//     each device's prices are scaled to what it was seen to take.
//
// Pricing a placement reads the book and forms nothing: microseconds a
// placement, so a caller can price the first k blocks on a card for every k
// as a session's history grows. A Book is safe for concurrent use.
type Book struct {
	f     composer.Model
	parts []composer.Part
	keys  composer.StorageKeys
	st    []statement

	mu     sync.Mutex
	kept   *Kept
	formed map[bookKey]formedPrice
	obs    []observation
	scale  map[Device]float64
	// steps is the steps observed on each device, prior what earlier runs
	// observed of it (Prior).
	steps map[Device]int
	prior map[Device]Scale
}

// Scale is a device's observed scale and the steps it was observed over.
type Scale struct {
	Scale float64
	Steps int
}

type bookKey struct {
	part int
	d    Device
}

// formedPrice is a part's price on a device from its formed kernels at the
// step they were priced at.
type formedPrice struct {
	s composer.Step
	c Cost
}

// observation is one placement's step seen to take seconds: what the book
// priced each device's parts at then, and its seams'.
type observation struct {
	on      map[Device]float64
	seams   float64
	seconds float64
}

// NewBook is model f's book, holding the statement of each of its parts.
func NewBook(f composer.Model) (*Book, error) {
	parts, err := composer.Front(f, false)
	if err != nil {
		return nil, err
	}
	b := &Book{f: f, parts: parts, keys: composer.NewStorageKeys(parts), formed: map[bookKey]formedPrice{}, scale: map[Device]float64{},
		steps: map[Device]int{}, prior: map[Device]Scale{}}
	for _, p := range parts {
		b.st = append(b.st, stating(f, p))
	}
	return b, nil
}

// Parts is the model's parts, in the order a step runs them.
func (b *Book) Parts() []composer.Part { return b.parts }

// Form prices every part on each of devices at step s from its kernels
// formed alone, as a device forms each block it is given, through a Kept
// the book holds: each part is formed once on each device, and a later
// Form at a step of no more keys prices the kernels kept. It is the
// composer's work, seconds for a model; pricing reads what it leaves.
func (b *Book) Form(r Former, s composer.Step, devices ...Device) error {
	b.mu.Lock()
	if b.kept == nil {
		if k, ok := r.(*Kept); ok {
			b.kept = k
		} else {
			b.kept = Keep(r, b.f)
		}
	}
	kept := b.kept
	b.mu.Unlock()
	var errs []error
	for _, d := range devices {
		for i, p := range b.parts {
			ks, err := kept.Kernels(b.f, []composer.PartPlan{{Part: p, Device: d.Device}}, i, s)
			if err != nil {
				errs = append(errs, err)
				continue
			}
			m := priced(kept, d, s, b.keys)
			var c Cost
			for _, k := range ks {
				c = c.add(m.cost(k))
			}
			b.mu.Lock()
			b.formed[bookKey{i, d}] = formedPrice{s: s, c: c}
			b.mu.Unlock()
		}
	}
	return errors.Join(errs...)
}

// Formed is how many parts the book holds a formed price of on device d.
func (b *Book) Formed(d Device) int {
	b.mu.Lock()
	defer b.mu.Unlock()
	n := 0
	for i := range b.parts {
		if _, ok := b.formed[bookKey{i, d}]; ok {
			n++
		}
	}
	return n
}

// part is part i's price on device d at step s: the formed price where the
// book holds one, moved by what the statement says the step changes; else
// the statement's. Its caller holds mu.
func (b *Book) part(i int, d Device, s composer.Step) Cost {
	c := b.st[i].price(s, d)
	fp, ok := b.formed[bookKey{i, d}]
	if !ok {
		return c
	}
	if fp.s == s {
		return fp.c
	}
	at := b.st[i].price(fp.s, d)
	out := fp.c
	out.Seconds = max(0, fp.c.Seconds+c.Seconds-at.Seconds)
	out.Bytes = max(0, fp.c.Bytes+c.Bytes-at.Bytes)
	return out
}

// Price is a placement's price from a Book.
type Price struct {
	// Cost is the placement's cost from the statement and the formed
	// prices: each part's, and each seam's carry.
	Cost Cost
	// Seconds is the step's time: Cost's, each device's share scaled by
	// what the steps observed on it took against their price.
	Seconds float64
	// Formed is how many parts were priced from formed kernels, of Parts.
	Formed, Parts int
	// Observed is how many observed steps the scaling read.
	Observed int
}

// Price is placement p's price at step s, from what the book holds; it
// forms nothing.
func (b *Book) Price(p Placement, s composer.Step) Price {
	b.mu.Lock()
	defer b.mu.Unlock()
	on, seams, c, formed := b.split(p, s)
	out := Price{Cost: c, Formed: formed, Parts: len(b.parts), Observed: len(b.obs), Seconds: seams}
	for d, x := range on {
		out.Seconds += b.scaleOf(d) * x
	}
	return out
}

// split is placement p's seconds at step s by device, its seams', its whole
// cost, and how many parts were priced from formed kernels. Its caller
// holds mu.
func (b *Book) split(p Placement, s composer.Step) (map[Device]float64, float64, Cost, int) {
	on := map[Device]float64{}
	var total Cost
	formed := 0
	devs := make([]Device, len(b.parts))
	for i, part := range b.parts {
		devs[i] = p(part)
		if _, ok := b.formed[bookKey{i, devs[i]}]; ok {
			formed++
		}
		c := b.part(i, devs[i], s)
		on[devs[i]] += c.Seconds
		total = total.add(c)
	}
	var seams float64
	for i := 1; i < len(b.parts); i++ {
		c := seam(b.parts[i-1], devs[i-1], devs[i], s)
		seams += c.Seconds
		total = total.add(c)
	}
	return on, seams, total, formed
}

// scaleOf is device d's observed scale: its prior where nothing was
// observed on it in this book, 1 where nothing was ever. Its caller holds
// mu.
func (b *Book) scaleOf(d Device) float64 {
	if x, ok := b.scale[d]; ok {
		return x
	}
	if p, ok := b.prior[d]; ok {
		return p.Scale
	}
	return 1
}

// Scales is each device's observed scale and the steps behind it, its
// prior's among them: what a later run on this machine starts from
// (Prior).
func (b *Book) Scales() map[Device]Scale {
	b.mu.Lock()
	defer b.mu.Unlock()
	out := map[Device]Scale{}
	for d, p := range b.prior {
		out[d] = p
	}
	for d, n := range b.steps {
		out[d] = Scale{Scale: b.scaleOf(d), Steps: n + b.prior[d].Steps}
	}
	return out
}

// priorSteps is the most steps a prior weighs as, so this run's steps still
// move a scale earlier runs settled.
const priorSteps = 32

// Prior is what earlier runs observed of device d, p: d's scale starts at
// it, and the fit holds it there as p.Steps observed steps would (at most
// priorSteps), in place of holding it toward one. A scale that is not
// finite and positive, or no steps, is no prior.
func (b *Book) Prior(d Device, p Scale) {
	if !(p.Scale > 0) || math.IsInf(p.Scale, 0) || p.Steps < 1 {
		return
	}
	b.mu.Lock()
	defer b.mu.Unlock()
	b.prior[d] = Scale{Scale: min(max(p.Scale, 0.1), 10), Steps: p.Steps}
}

// Observe notes that placement p's step s was seen to take seconds, and
// scales each device's prices to fit every step observed: least squares of
// each step's error relative to its time, each scale held toward one so a
// device seen in few steps moves little.
func (b *Book) Observe(p Placement, s composer.Step, seconds float64) {
	if !(seconds > 0) || math.IsInf(seconds, 0) {
		return
	}
	b.mu.Lock()
	defer b.mu.Unlock()
	on, seams, _, _ := b.split(p, s)
	b.obs = append(b.obs, observation{on: on, seams: seams, seconds: seconds})
	for d := range on {
		b.steps[d]++
	}
	b.fit()
}

// Observed is how many steps the book has seen.
func (b *Book) Observed() int {
	b.mu.Lock()
	defer b.mu.Unlock()
	return len(b.obs)
}

// observedHold is how strongly a device's scale is held toward one: the
// weight of one step's relative error that a scale of two costs.
const observedHold = 0.05

// fit is the devices' scales fitting the observations. Its caller holds mu.
func (b *Book) fit() {
	var devs []Device
	at := map[Device]int{}
	for _, o := range b.obs {
		for d := range o.on {
			if _, ok := at[d]; !ok {
				at[d] = len(devs)
				devs = append(devs, d)
			}
		}
	}
	n := len(devs)
	a := make([][]float64, n)
	for i, d := range devs {
		a[i] = make([]float64, n+1)
		// A step weighs (x/seconds)^2, about one over the scale squared: a
		// prior of k steps holds its scale as k such steps would.
		hold, toward := observedHold, 1.0
		if p, ok := b.prior[d]; ok {
			hold += float64(min(p.Steps, priorSteps)) / (p.Scale * p.Scale)
			toward = p.Scale
		}
		a[i][i] = hold
		a[i][n] = hold * toward
	}
	for _, o := range b.obs {
		w := 1 / (o.seconds * o.seconds)
		for d, x := range o.on {
			i := at[d]
			for e, y := range o.on {
				a[i][at[e]] += w * x * y
			}
			a[i][n] += w * x * (o.seconds - o.seams)
		}
	}
	x, ok := solve(a)
	if !ok {
		return
	}
	for i, d := range devs {
		b.scale[d] = min(max(x[i], 0.1), 10)
	}
}

// solve is the solution of the augmented system a, by elimination with
// partial pivoting; false where it is singular.
func solve(a [][]float64) ([]float64, bool) {
	n := len(a)
	for c := range n {
		p := c
		for r := c + 1; r < n; r++ {
			if math.Abs(a[r][c]) > math.Abs(a[p][c]) {
				p = r
			}
		}
		if math.Abs(a[p][c]) < 1e-300 {
			return nil, false
		}
		a[c], a[p] = a[p], a[c]
		for r := range n {
			if r == c {
				continue
			}
			f := a[r][c] / a[c][c]
			for k := c; k <= n; k++ {
				a[r][k] -= f * a[c][k]
			}
		}
	}
	x := make([]float64, n)
	for i := range n {
		x[i] = a[i][n] / a[i][i]
	}
	return x, true
}

// FirstOn is the placement of the model's first k blocks on card and the
// rest on host: the table and the embedding with the first block, a seam
// with the block after it, and the head, its seam and its sample on card
// where head is set, else on host.
func (b *Book) FirstOn(k int, head bool, host, card Device) Placement {
	n := b.Blocks()
	on := make(map[[3]int]Device, len(b.parts))
	for _, p := range b.parts {
		d := host
		switch p.Kind {
		case composer.PartBlock:
			if p.Block < k {
				d = card
			}
		case composer.PartTable, composer.PartEmbed:
			if k > 0 {
				d = card
			}
		case composer.PartSeam:
			if li := p.Graph.Block; li < n && li < k || li >= n && head {
				d = card
			}
		default:
			if head {
				d = card
			}
		}
		on[partKey(p)] = d
	}
	return func(p composer.Part) Device { return on[partKey(p)] }
}

// partKey tells a model's parts apart: a seam by the block it runs before.
func partKey(p composer.Part) [3]int {
	return [3]int{int(p.Kind), p.Block, p.Graph.Block}
}

// Blocks is how many blocks the model runs.
func (b *Book) Blocks() int {
	n := 0
	for _, p := range b.parts {
		if p.Kind == composer.PartBlock {
			n++
		}
	}
	return n
}

// EveryK is the price at step s of each placement of the first k blocks on
// card and the rest on host, k from 0 to every block: the head on card
// with every block, else on host.
func (b *Book) EveryK(host, card Device, s composer.Step) []Price {
	n := b.Blocks()
	out := make([]Price, n+1)
	for k := range n + 1 {
		out[k] = b.Price(b.FirstOn(k, k == n, host, card), s)
	}
	return out
}
