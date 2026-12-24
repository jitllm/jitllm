package engine

import (
	"slices"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/jitllm/jitllm/engine/device/gpu"
	"github.com/jitllm/jitllm/internal/testdevices"
	"github.com/jitllm/jitllm/internal/testmodels"
	"github.com/jitllm/jitllm/model"
)

// TestPagesComeFromTheFastestSource: a page a card takes in comes from the
// fastest of its holders -- the host's frame, or another card of the tier
// holding it resident, copied card to card -- priced by each link's rate,
// measured once a pair or stated (gpu.WithLinkRates). Only a pair joined
// card to card (peer access, which a CUDA pair is granted only over a link)
// is a source: a pair whose copies the driver stages through the host is
// held at zero and never chosen, whatever is stated.
//
// move: every block of an instance moved from card a to card b. Over a link
// faster than the host's, b takes every weight tensor a uploaded from the
// host by a copy from a (PeerPageBytes the bytes a took from the host,
// HostPageBytes 0); over a slower one, from the host. The arms state the
// rates both ways: peers faster, b's pages all copied from a; the host
// faster, all from the host. Every arm decodes the same tokens, teacher
// forced, and its logits are the other arms' bit for bit: the copy is the
// bytes the upload writes.
//
// expert: two instances of a mixture on card a, every expert streamed into
// a page space that holds every page, the first decoding; the second moves
// to b and decodes the first's tokens at the first's positions, so each of
// its misses is a page a's space holds. Each miss on a, where b held
// nothing, came from the host; each on b came from a where a's link beats
// the host's, and from the host where the host is stated faster. The split
// selection is off: a miss a ran on the host (WithSplitSelection) is a page
// a never held, and a step split by the measured rates runs on the CPU in
// one arm and not the next.
//
// vulkan: a move onto a card of a backend with no card-to-card copy takes
// every page from the host.
//
// VIOLATION SIGNATURE. A tier that uploads from the host whatever holds the
// page reads PeerPageBytes 0 and HostPageBytes the block bytes on b in the
// peer arms; one that copies whatever the rates say reads PeerPageBytes in
// the host arm; an expert miss faulted from the host only reads
// PeerExpertPages 0 on b.
func TestPagesComeFromTheFastestSource(t *testing.T) {
	t.Run("move", func(t *testing.T) {
		a, b := peerPair(t)
		blockPagesFromTheFastest(t, jlmOf(t, testmodels.Path("Llama-3.2-1B-Instruct-Q4_K_M.gguf")), a, b)
	})
	t.Run("expert", func(t *testing.T) {
		a, b := peerPair(t)
		expertPagesFromTheFastest(t, jlmOf(t, testmodels.Path("synth-hf-ergo")), a, b)
	})
	t.Run("concurrent", func(t *testing.T) {
		a, b := peerPair(t)
		expertPagesConcurrently(t, jlmOf(t, testmodels.Path("synth-hf-ergo")), a, b)
	})
	t.Run("vulkan", func(t *testing.T) {
		from, to := vulkanPair(t)
		blockPagesThroughTheHost(t, jlmOf(t, testmodels.Path("Llama-3.2-1B-Instruct-Q4_K_M.gguf")), from, to)
	})
}

// statedPeers and statedHost are the rates the arms state: the cards'
// links faster than the host's, and the host's faster.
func statedPeers(from, to int) float64 {
	if from == gpu.FromHost {
		return 1e9
	}
	return 1e12
}

func statedHost(from, to int) float64 {
	if from == gpu.FromHost {
		return 1e12
	}
	return 1e9
}

// sourceRun is one arm: the logits of every token, the source card's
// counters once placed, the target's change over the move, and the links'
// rates into the target the choice was priced at.
type sourceRun struct {
	logits         [][]float32
	ids            []int32
	src, dst       gpu.Stats
	hostIn, peerIn float64
}

// pageDelta is the page counters of after less before's.
func pageDelta(after, before gpu.Stats) gpu.Stats {
	return gpu.Stats{
		HostPages: after.HostPages - before.HostPages, PeerPages: after.PeerPages - before.PeerPages,
		HostPageBytes: after.HostPageBytes - before.HostPageBytes, PeerPageBytes: after.PeerPageBytes - before.PeerPageBytes,
		HostExpertPages: after.HostExpertPages - before.HostExpertPages, PeerExpertPages: after.PeerExpertPages - before.PeerExpertPages,
		PeerExpertBytes:   after.PeerExpertBytes - before.PeerExpertBytes,
		StreamCacheMisses: after.StreamCacheMisses - before.StreamCacheMisses,
		PeerBusy:          after.PeerBusy - before.PeerBusy,
		TPeerLock:         after.TPeerLock - before.TPeerLock,
	}
}

func logPages(t *testing.T, arm string, r sourceRun) {
	t.Helper()
	t.Logf("%s: links into the target host %.2f GB/s, card %.2f GB/s; source took %d tensors (%d B) from the host; "+
		"target took %d (%d B) from the host and %d (%d B) from the card, experts %d from the host and %d (%d B) from the card of %d misses, %d busy",
		arm, r.hostIn/1e9, r.peerIn/1e9, r.src.HostPages, r.src.HostPageBytes, r.dst.HostPages, r.dst.HostPageBytes,
		r.dst.PeerPages, r.dst.PeerPageBytes, r.dst.HostExpertPages, r.dst.PeerExpertPages, r.dst.PeerExpertBytes,
		r.dst.StreamCacheMisses, r.dst.PeerBusy)
}

// moveRun places every block of an instance on a, decodes, moves them all
// to b at moveAt and decodes on, teacher-forced on ids when given.
func moveRun(t *testing.T, path, a, b string, stated gpu.LinkRates, ids []int32) sourceRun {
	t.Helper()
	const ntok, moveAt = 8, 3
	opts := []gpu.Option{gpu.WithDevices(a + "," + b), gpu.WithDeviceTune(gpu.TuneOff)}
	if stated != nil {
		opts = append(opts, gpu.WithLinkRates(stated))
	}
	g, err := openGPU(t, opts...)
	if err != nil || g == nil {
		noDevice(t, a+","+b, err)
	}
	defer g.Close()
	distinctCards(t, g)
	m, err := model.Open(path)
	if err != nil {
		t.Fatal(err)
	}
	defer m.Close()
	in := m.Vocab.Encode("The capital of France is a city that", true)
	st := testInstance(t, m, len(in)+ntok+1, WithPlacement(Placement{Rest: &Place{On: a}, Head: &Place{On: a}}))
	defer st.Close()
	if err := st.SetDevice(g); err != nil {
		t.Fatal(err)
	}
	if n := len(st.placedOn(a)); n != m.Cfg.NLayer {
		t.Fatalf("%s took %d of %d blocks: %s", a, n, m.Cfg.NLayer, g.Err())
	}
	lg, err := st.Prefill(in)
	if err != nil {
		t.Fatal(err)
	}
	var r sourceRun
	before := g.DevStats()
	for j := range ntok {
		r.logits = append(r.logits, slices.Clone(lg))
		next := Greedy(lg)
		if ids != nil {
			next = ids[j]
		}
		r.ids = append(r.ids, next)
		if j == moveAt {
			mv, err := st.MoveBlocks(0, m.Cfg.NLayer, b)
			if err != nil {
				t.Fatalf("every block to %s: %v", b, err)
			}
			if len(mv.Moved) != m.Cfg.NLayer {
				t.Fatalf("%d of %d blocks moved to %s: %s", len(mv.Moved), m.Cfg.NLayer, b, g.Err())
			}
		}
		if lg, err = st.Forward(next); err != nil {
			t.Fatal(err)
		}
	}
	after := g.DevStats()
	r.src, r.dst = before[0], pageDelta(after[1], before[1])
	r.hostIn, r.peerIn = g.LinkRate(gpu.FromHost, 1), g.LinkRate(0, 1)
	return r
}

// samePages fails unless the target took every tensor the source took from
// the host, all from the one source named.
func samePages(t *testing.T, arm string, r sourceRun, peer bool) {
	t.Helper()
	got, other := r.dst.HostPageBytes, r.dst.PeerPageBytes
	n, on := r.dst.HostPages, r.dst.PeerPages
	from := "the host"
	if peer {
		got, other, n, on, from = r.dst.PeerPageBytes, r.dst.HostPageBytes, r.dst.PeerPages, r.dst.HostPages, "the card"
	}
	if r.src.HostPageBytes == 0 || got != r.src.HostPageBytes || n != r.src.HostPages || other != 0 || on != 0 {
		t.Fatalf("%s: the target took %d tensors (%d B) from %s and %d (%d B) from the other source; "+
			"the source took %d (%d B) from the host", arm, n, got, from, on, other, r.src.HostPages, r.src.HostPageBytes)
	}
}

// sameSource fails unless two arms decoded the same tokens to the same logits.
func sameSource(t *testing.T, arm string, got, want sourceRun) {
	t.Helper()
	if !slices.Equal(got.ids, want.ids) {
		t.Fatalf("%s decoded %v, the measured arm %v", arm, got.ids, want.ids)
	}
	for p := range want.logits {
		for i := range want.logits[p] {
			if got.logits[p][i] != want.logits[p][i] {
				t.Fatalf("%s: token %d logit %d is %v, the measured arm's %v", arm, p, i, got.logits[p][i], want.logits[p][i])
			}
		}
	}
}

func blockPagesFromTheFastest(t *testing.T, path, a, b string) {
	measured := moveRun(t, path, a, b, nil, nil)
	logPages(t, "measured", measured)
	if measured.hostIn == 0 {
		t.Fatalf("the host's link into %s was not measured", b)
	}
	// A pair with no link is held at zero: its copies go through the host.
	linked := measured.peerIn > 0
	t.Logf("%s and %s joined by a link: %v", a, b, linked)
	samePages(t, "measured", measured, measured.peerIn > measured.hostIn)
	peers := moveRun(t, path, a, b, statedPeers, measured.ids)
	logPages(t, "peers stated faster", peers)
	samePages(t, "peers stated faster", peers, linked)
	sameSource(t, "peers stated faster", peers, measured)
	host := moveRun(t, path, a, b, statedHost, measured.ids)
	logPages(t, "host stated faster", host)
	samePages(t, "host stated faster", host, false)
	sameSource(t, "host stated faster", host, measured)
}

// blockPagesThroughTheHost is a move onto a device that copies nothing card
// to card: every page from the host, the cards' links stated faster.
func blockPagesThroughTheHost(t *testing.T, path, a, b string) {
	r := moveRun(t, path, a, b, statedPeers, nil)
	logPages(t, "onto "+b, r)
	samePages(t, "onto "+b, r, false)
}

// peerPair is two cards of the one backend that copies card to card, the
// first two CUDA devices selected: the links the move and expert arms price
// are measured only between such a pair, and a Vulkan device beside a CUDA
// card is the vulkan arm's.
func peerPair(t *testing.T) (string, string) {
	t.Helper()
	sel := testdevices.Selection()
	if sel == nil {
		sel = []string{"cuda:0", "cuda:1"}
	}
	var cu []string
	for _, s := range sel {
		if strings.HasPrefix(s, "cuda:") {
			cu = append(cu, s)
		}
	}
	if len(cu) < 2 {
		t.Skipf("needs two CUDA cards: %s selects %v", testdevices.Var, sel)
	}
	return cu[0], cu[1]
}

// vulkanPair is a CUDA card and a Vulkan device on another card: the
// second selected CUDA device and the first Vulkan one, as a lane selects
// cuda:0,cuda:1,vulkan:N with vulkan:N cuda:0's card; two Vulkan devices
// where two are selected.
func vulkanPair(t *testing.T) (string, string) {
	t.Helper()
	sel := testdevices.Selection()
	if sel == nil {
		sel = []string{"cuda:0", "cuda:1", "vulkan:0"}
	}
	var cu, vk []string
	for _, s := range sel {
		switch {
		case strings.HasPrefix(s, "cuda:"):
			cu = append(cu, s)
		case strings.HasPrefix(s, "vulkan:"):
			vk = append(vk, s)
		}
	}
	switch {
	case len(vk) >= 2:
		return vk[0], vk[1]
	case len(vk) == 1 && len(cu) >= 2:
		return cu[1], vk[0]
	}
	t.Skipf("needs a Vulkan device beside a CUDA card it is not: %s selects %v", testdevices.Var, sel)
	return "", ""
}

// expertRun is the expert arm: x and y on a, x decoding, y moved to b and
// decoding x's tokens.
func expertRun(t *testing.T, path, a, b string, stated gpu.LinkRates) sourceRun {
	t.Helper()
	m, err := model.Open(path)
	if err != nil {
		t.Fatal(err)
	}
	defer m.Close()
	opts := append([]gpu.Option{gpu.WithDevices(a + "," + b)}, streamedSpace(m.Cfg.NExpert*m.Cfg.NLayer)...)
	if stated != nil {
		opts = append(opts, gpu.WithLinkRates(stated))
	}
	g, err := openGPU(t, opts...)
	if err != nil || g == nil {
		noDevice(t, a+","+b, err)
	}
	defer g.Close()
	distinctCards(t, g)
	const ntok = 12
	prompt := []int32{1, 5, 9, 13, 17, 21}
	io := []Option{WithKVF16(false), WithSplitSelection(false), WithPlacement(Placement{Rest: &Place{On: a}, Head: &Place{On: a}})}
	open := func() *Instance {
		s := testInstance(t, m, len(prompt)+ntok+1, io...)
		if err := s.SetDevice(g); err != nil {
			s.Close()
			t.Fatal(err)
		}
		if n := len(s.placedOn(a)); n != m.Cfg.NLayer {
			s.Close()
			t.Fatalf("%s took %d of %d blocks: %s", a, n, m.Cfg.NLayer, g.Err())
		}
		return s
	}
	x, y := open(), open()
	defer x.Close()
	defer y.Close()
	var r sourceRun
	lg, err := x.Prefill(prompt)
	for j := 0; err == nil && j < ntok; j++ {
		r.ids = append(r.ids, Greedy(lg))
		lg, err = x.Forward(r.ids[j])
	}
	if err != nil {
		t.Fatal(err)
	}
	if lg, err = y.Prefill(prompt); err != nil {
		t.Fatal(err)
	}
	before := g.DevStats()
	mv, err := y.MoveBlocks(0, m.Cfg.NLayer, b)
	if err != nil {
		t.Fatalf("the second instance's blocks to %s: %v", b, err)
	}
	if len(mv.Moved) != m.Cfg.NLayer {
		t.Fatalf("%d of %d blocks moved to %s: %s", len(mv.Moved), m.Cfg.NLayer, b, g.Err())
	}
	// A card's page space is sized at a placement's end, and a move is not
	// one: a third instance's placement gives b the space y's blocks join.
	z := open()
	defer z.Close()
	for _, id := range r.ids {
		r.logits = append(r.logits, slices.Clone(lg))
		if lg, err = y.Forward(id); err != nil {
			t.Fatal(err)
		}
	}
	after := g.DevStats()
	r.src, r.dst = before[0], pageDelta(after[1], before[1])
	if after[1].Streaming == 0 || after[1].SpaceBlocks == 0 {
		t.Fatalf("%s streams %d blocks, %d of them in a space: the gate needs b's misses in a page space", b, after[1].Streaming, after[1].SpaceBlocks)
	}
	r.hostIn, r.peerIn = g.LinkRate(gpu.FromHost, 1), g.LinkRate(0, 1)
	return r
}

func expertPagesFromTheFastest(t *testing.T, path, a, b string) {
	check := func(arm string, r sourceRun, peer bool) {
		t.Helper()
		logPages(t, arm, r)
		switch {
		case r.src.HostExpertPages == 0 || r.src.PeerExpertPages != 0:
			t.Fatalf("%s: a's misses took %d pages from the host and %d from b, which held none", arm, r.src.HostExpertPages, r.src.PeerExpertPages)
		case r.dst.StreamCacheMisses == 0:
			t.Fatalf("%s: no miss on b", arm)
		case peer && (r.dst.PeerExpertPages != r.dst.StreamCacheMisses || r.dst.HostExpertPages != 0):
			t.Fatalf("%s: of b's %d misses, every one a page a holds, %d came from a and %d from the host",
				arm, r.dst.StreamCacheMisses, r.dst.PeerExpertPages, r.dst.HostExpertPages)
		case !peer && (r.dst.HostExpertPages != r.dst.StreamCacheMisses || r.dst.PeerExpertPages != 0):
			t.Fatalf("%s: of b's %d misses, %d came from the host and %d from a, the host stated faster",
				arm, r.dst.StreamCacheMisses, r.dst.HostExpertPages, r.dst.PeerExpertPages)
		}
	}
	measured := expertRun(t, path, a, b, nil)
	check("measured", measured, measured.peerIn > measured.hostIn)
	peers := expertRun(t, path, a, b, statedPeers)
	check("peers stated faster", peers, measured.peerIn > 0)
	sameSource(t, "peers stated faster", peers, measured)
	host := expertRun(t, path, a, b, statedHost)
	check("host stated faster", host, false)
	sameSource(t, "host stated faster", host, measured)
}

// crossRun is the concurrent arm: the logits each card's second instance
// decoded, and each card's page counters over the whole arm and over the
// two decoding at once.
type crossRun struct {
	logits    [2][][]float32
	all, both [2]gpu.Stats
}

// crossExpertRun: x decodes one prompt on a, then y another on b, each
// card's space holding every page it takes in. Then x2 on a decodes y's
// tokens and y2 on b x's, teacher-forced and at once: each card's misses
// are the pages the other card holds, asked for while that card runs its
// own step under its lock.
func crossExpertRun(t *testing.T, path, a, b string, stated gpu.LinkRates) crossRun {
	t.Helper()
	m, err := model.Open(path)
	if err != nil {
		t.Fatal(err)
	}
	defer m.Close()
	opts := append([]gpu.Option{gpu.WithDevices(a + "," + b), gpu.WithLinkRates(stated)}, streamedSpace(m.Cfg.NExpert*m.Cfg.NLayer)...)
	g, err := openGPU(t, opts...)
	if err != nil || g == nil {
		noDevice(t, a+","+b, err)
	}
	defer g.Close()
	distinctCards(t, g)
	const ntok = 16
	prompts := [2][]int32{{1, 5, 9, 13, 17, 21}, {2, 40, 77, 3, 120, 64}}
	open := func(on string) *Instance {
		s := testInstance(t, m, len(prompts[0])+ntok+1, WithKVF16(false), WithSplitSelection(false),
			WithPlacement(Placement{Rest: &Place{On: on}, Head: &Place{On: on}}))
		if err := s.SetDevice(g); err != nil {
			s.Close()
			t.Fatal(err)
		}
		if n := len(s.placedOn(on)); n != m.Cfg.NLayer {
			s.Close()
			t.Fatalf("%s took %d of %d blocks: %s", on, n, m.Cfg.NLayer, g.Err())
		}
		return s
	}
	cards := [2]string{a, b}
	var ids [2][]int32
	start := g.DevStats()
	for c, on := range cards {
		s := open(on)
		defer s.Close()
		lg, err := s.Prefill(prompts[c])
		for j := 0; err == nil && j < ntok; j++ {
			ids[c] = append(ids[c], Greedy(lg))
			lg, err = s.Forward(ids[c][j])
		}
		if err != nil {
			t.Fatal(err)
		}
	}
	var second [2]*Instance
	for c, on := range cards {
		second[c] = open(on)
		defer second[c].Close()
	}
	var r crossRun
	var errs [2]error
	var wg, ready sync.WaitGroup
	ready.Add(2)
	before := g.DevStats()
	for c := range cards {
		wg.Add(1)
		go func() {
			defer wg.Done()
			s, other := second[c], 1-c
			ready.Done()
			ready.Wait()
			lg, err := s.Prefill(prompts[other])
			for j := 0; err == nil && j < ntok; j++ {
				r.logits[c] = append(r.logits[c], slices.Clone(lg))
				lg, err = s.Forward(ids[other][j])
			}
			errs[c] = err
		}()
	}
	wg.Wait()
	for _, err := range errs {
		if err != nil {
			t.Fatal(err)
		}
	}
	after := g.DevStats()
	for c := range cards {
		r.all[c], r.both[c] = pageDelta(after[c], start[c]), pageDelta(after[c], before[c])
		if after[c].Streaming == 0 || after[c].SpaceBlocks == 0 {
			t.Fatalf("%s streams %d blocks, %d of them in a space: the gate needs its misses in a page space", cards[c], after[c].Streaming, after[c].SpaceBlocks)
		}
	}
	return r
}

// expertPagesConcurrently: two cards missing on each other's pages at once
// finish without waiting on each other. Each card's misses are accounted
// for, from the host or the other card; pages came card to card; a holder
// busy with its own step was passed over (PeerBusy), and asking for its lock
// cost no wait; and each card decoded the logits it decodes with every page
// from the host, bit for bit.
//
// VIOLATION SIGNATURE. A holder's lock waited for reads TPeerLock of 2 ms and
// more a holder passed over busy, against a TryLock's nanoseconds.
func expertPagesConcurrently(t *testing.T, path, a, b string) {
	peers := crossExpertRun(t, path, a, b, statedPeers)
	host := crossExpertRun(t, path, a, b, statedHost)
	var copied, busy, misses int
	var asking time.Duration
	for c, d := range peers.both {
		all := peers.all[c]
		t.Logf("card %d: of %d misses at once, %d from the host and %d from the other card, %d holder(s) busy, %v asking; "+
			"over the arm %d misses, %d from the other card",
			c, d.StreamCacheMisses, d.HostExpertPages, d.PeerExpertPages, d.PeerBusy, d.TPeerLock, all.StreamCacheMisses, all.PeerExpertPages)
		if d.HostExpertPages+d.PeerExpertPages != d.StreamCacheMisses || all.HostExpertPages+all.PeerExpertPages != all.StreamCacheMisses {
			t.Fatalf("card %d: misses not accounted for: at once %d host + %d card of %d, over the arm %d + %d of %d",
				c, d.HostExpertPages, d.PeerExpertPages, d.StreamCacheMisses, all.HostExpertPages, all.PeerExpertPages, all.StreamCacheMisses)
		}
		if h := host.all[c]; h.PeerExpertPages != 0 {
			t.Fatalf("card %d took %d pages from the other card with the host stated faster", c, h.PeerExpertPages)
		}
		copied += all.PeerExpertPages
		busy += d.PeerBusy
		misses += d.StreamCacheMisses
		asking += d.TPeerLock
	}
	switch {
	case misses == 0:
		t.Fatal("no card missed while the two decoded at once")
	case copied == 0:
		t.Fatal("no page came from the other card: the arm reads nothing about a peer read")
	case busy == 0:
		t.Fatal("no holder was busy while the two decoded at once: the cards never asked each other's locks mid-step")
	case asking > time.Duration(misses)*20*time.Microsecond:
		t.Fatalf("%v asking holders for their locks over %d misses, %d of them passed over busy: a holder's lock was waited for", asking, misses, busy)
	}
	for c := range peers.logits {
		if len(peers.logits[c]) != len(host.logits[c]) {
			t.Fatalf("card %d decoded %d tokens, the host arm %d", c, len(peers.logits[c]), len(host.logits[c]))
		}
		for p := range peers.logits[c] {
			for i := range peers.logits[c][p] {
				if peers.logits[c][p][i] != host.logits[c][p][i] {
					t.Fatalf("card %d token %d logit %d is %v with pages from the other card, %v with every page from the host",
						c, p, i, peers.logits[c][p][i], host.logits[c][p][i])
				}
			}
		}
	}
}
