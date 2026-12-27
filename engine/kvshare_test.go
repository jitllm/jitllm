package engine

import (
	"math"
	"testing"

	"github.com/jitllm/jitllm/graph"
	"github.com/jitllm/jitllm/model"

	"github.com/jitllm/jitllm/internal/testmodels"
)

// shareModels are the prefix-sharing gate's models: the smallest real llama
// and a real Llama 3 (GQA), each on an f32 and a binary16 cache.
func shareModels() []string {
	return []string{"stories15M-q8_0.gguf", "Llama-3.2-1B-Instruct-Q4_K_M.gguf"}
}

// shareRun is one session of the sharing gate: its prompt's generation and
// every logit row it produced.
type shareRun struct {
	toks   []int32
	logits [][]float32
	s      *Instance
}

// shareScript is the sharing gate's workload: a system prompt of three pages
// and a suffix per session, then gen greedy tokens.
const (
	sharePage   = 16
	sharePrefix = 3 * sharePage
	shareSuffix = 20
	shareGen    = 8
	shareN      = 3
)

func sharePrompt(m *model.Model, i int) []int32 {
	p := make([]int32, 0, sharePrefix+shareSuffix)
	for j := 0; j < sharePrefix; j++ {
		p = append(p, int32((300+j*7)%m.Cfg.NVocab))
	}
	for j := 0; j < shareSuffix; j++ {
		p = append(p, int32((1000+i*97+j*13)%m.Cfg.NVocab))
	}
	return p
}

// shareSession runs session i: Prefill (store nil) or PrefillCached through
// store, sharing when share is set, then gen greedy tokens. The instance stays
// open for the caller.
func shareSession(t *testing.T, m *model.Model, i int, store KVStore, share bool, io ...Option) shareRun {
	t.Helper()
	s := testInstance(t, m, sharePrefix+shareSuffix+shareGen+16, io...)
	prompt := sharePrompt(m, i)
	var lg []float32
	var err error
	if store == nil {
		lg, err = s.Prefill(prompt)
	} else {
		mustKey(t, s, "share-gate")
		if share {
			if err := s.ShareKV(store.(*SharedStore)); err != nil {
				t.Fatal(err)
			}
		} else {
			s.SetKVStore(store)
		}
		lg, err = s.PrefillCached(prompt)
	}
	if err != nil {
		t.Fatal(err)
	}
	r := shareRun{s: s}
	for k := 0; k < shareGen; k++ {
		r.logits = append(r.logits, append([]float32(nil), lg...))
		id := int32(argmax(lg))
		r.toks = append(r.toks, id)
		if lg, err = s.Forward(id); err != nil {
			t.Fatal(err)
		}
	}
	r.logits = append(r.logits, append([]float32(nil), lg...))
	return r
}

// TestSharedPrefixIsHeldOnce: sessions whose prompts share a system prompt
// hold its KV pages once, and each answers exactly as it would alone.
//
//   - N sessions on a SharedStore, all open at once, against the same N on a
//     copying MemStore: the pages they read are the same bytes, aliased in one
//     arm and copied in the other, so every logit is BIT-IDENTICAL; and each
//     against its solo run (no store), token for token.
//   - Every session after the first restored the prefix (KVRestored), so the
//     gate is not N independent prefills.
//   - Resident bytes: what the store holds plus every session's own pages is
//     one prefix and each session's suffix pages; with sharing off (MemStore)
//     each session holds its own prefix. The prefix page's reference count is
//     N.
//   - A session that restores under another session's prompt (the violation)
//     parts from itself alone.
//   - Closing every session and pruning the store returns it to zero bytes.
func TestSharedPrefixIsHeldOnce(t *testing.T) {
	for _, name := range shareModels() {
		for _, kt := range []graph.KVType{graph.KVF32, graph.KVF16} {
			t.Run(name+"/"+kt.String(), func(t *testing.T) {
				// One CPU device for every session: a shared page is a slot of
				// its arena.
				instOpts := []Option{WithKVType(kt), sharedCPU(t)}
				m, err := model.Open(jlmOf(t, testmodels.Path(name)))
				if err != nil {
					t.Fatal(err)
				}
				defer m.Close()

				solo := make([]shareRun, shareN)
				for i := range solo {
					solo[i] = shareSession(t, m, i, nil, false, append(append([]Option(nil), instOpts...), withKVPage(sharePage))...)
					solo[i].s.Close()
				}
				mem := NewMemStore()
				copied := make([]shareRun, shareN)
				for i := range copied {
					copied[i] = shareSession(t, m, i, mem, false, append(append([]Option(nil), instOpts...), withKVPage(sharePage))...)
				}
				st := NewSharedStore()
				shared := make([]shareRun, shareN)
				for i := range shared {
					shared[i] = shareSession(t, m, i, st, true, append(append([]Option(nil), instOpts...), withKVPage(sharePage))...)
					if got := shared[i].s.KVType(); got != kt {
						t.Fatalf("session %d holds a %v cache, asked for %v", i, got, kt)
					}
				}
				for i := range shared {
					if i > 0 && shared[i].s.KVRestored() < sharePrefix {
						t.Fatalf("session %d restored %d positions: the prefix of %d was not shared",
							i, shared[i].s.KVRestored(), sharePrefix)
					}
					sameTokens(t, "shared against solo", solo[i].toks, shared[i].toks)
					for p := range shared[i].logits {
						for j := range shared[i].logits[p] {
							if math.Float32bits(shared[i].logits[p][j]) != math.Float32bits(copied[i].logits[p][j]) {
								t.Fatalf("session %d step %d logit %d: %v shared, %v copied", i, p, j,
									shared[i].logits[p][j], copied[i].logits[p][j])
							}
						}
					}
				}

				// The bytes, per attention layer and page: the prefix's pages
				// once, then each session's own.
				s0 := shared[0].s
				var pageBytes, pages uint64
				written := sharePrefix + shareSuffix + shareGen
				for li := 0; li < m.Cfg.NLayer; li++ {
					pg := &s0.kv.layers[li]
					if pg.p == 0 {
						continue
					}
					per := uint64(pg.pp) * 4 * 2
					pageBytes += per
					all := uint64((written + pg.p - 1) / pg.p)
					pre := uint64(sharePrefix / pg.p)
					pages += per * (pre + shareN*(all-pre))
				}
				// Beside its pages the store holds each prompt's final logits
				// (sealLogits), one row of NVocab a session.
				pages += shareN * 4 * uint64(m.Cfg.NVocab)
				var own, alias, copyOwn uint64
				for i := range shared {
					own += shared[i].s.KVBytes()
					alias += shared[i].s.KVSharedBytes()
					copyOwn += copied[i].s.KVBytes()
				}
				if got := st.Bytes() + own; got != pages {
					t.Errorf("store %d + sessions' own %d = %d bytes, want one prefix and each suffix: %d",
						st.Bytes(), own, got, pages)
				}
				if copyOwn <= pages {
					t.Errorf("the copying arm holds %d bytes, not more than the shared arm's %d: "+
						"the gate cannot tell sharing from not", copyOwn, pages)
				}
				key := s0.kv.pageKey(firstAttn(s0), 0)
				if r := st.Refs(key, firstAttn(s0)*2, 0); r != shareN {
					t.Errorf("the prefix's first page has %d references, want %d", r, shareN)
				}
				t.Logf("%d sessions: shared store %d + own %d bytes (sessions read %d through aliases); "+
					"copying store: sessions hold %d; one page of every layer is %d bytes",
					shareN, st.Bytes(), own, alias, copyOwn, pageBytes)

				// The violation: session 1 names its restore by session 0's
				// prompt, so it takes pages it never computed; the gate must see
				// it part from session 1 alone.
				bad := shareSession(t, m, 1, st, true, append(append([]Option(nil), instOpts...), withKVPage(sharePage),
					withStaleKeyFault(func([]int32) []int32 { return sharePrompt(m, 0) }))...)
				if sameShareRun(bad, solo[1]) {
					t.Errorf("a restore named by another session's prompt answered as session 1 alone: " +
						"the gate cannot see a stale restore")
				}
				bad.s.Close()

				for i := range shared {
					shared[i].s.Close()
					copied[i].s.Close()
				}
				st.Prune()
				if b := st.Bytes(); b != 0 {
					t.Fatalf("every session closed and the store pruned, and it still holds %d bytes", b)
				}
			})
		}
	}
}

// sameShareRun is whether two runs generated the same tokens through bit-identical
// logits.
func sameShareRun(a, b shareRun) bool {
	if len(a.toks) != len(b.toks) || len(a.logits) != len(b.logits) {
		return false
	}
	for i := range a.toks {
		if a.toks[i] != b.toks[i] {
			return false
		}
	}
	for p := range a.logits {
		for j := range a.logits[p] {
			if math.Float32bits(a.logits[p][j]) != math.Float32bits(b.logits[p][j]) {
				return false
			}
		}
	}
	return true
}

// firstAttn is the first layer of s that keeps pages.
func firstAttn(s *Instance) int {
	for li := s.kv.lo; li < len(s.kv.layers); li++ {
		if s.kv.layers[li].p > 0 {
			return li
		}
	}
	return -1
}

// TestSharedPageIsNeverWrittenInPlace: a write into a page a session shares
// lands in a private copy (copy-on-write), and every other holder reads what
// it read before. Two sessions share the system prompt; session 1 has a row
// of junk written over a position inside the first shared page (the write
// path a rollback would take), and session 2 then generates. The control arm
// writes nothing; the shipping arm must give session 2 the control's logits
// bit for bit and leave session 1's page private; the violation arm
// (kvPages.cowFault: the write lands in place) must move session 2's logits,
// or this gate cannot see the write it is about.
func TestSharedPageIsNeverWrittenInPlace(t *testing.T) {
	m, err := model.Open(jlmOf(t, testmodels.Path("stories15M-q8_0.gguf")))
	if err != nil {
		t.Fatal(err)
	}
	defer m.Close()

	arm := func(write, inPlace bool) [][]float32 {
		st := NewSharedStore()
		cpu := sharedCPU(t)
		a := shareSession(t, m, 0, st, true, withKVPage(sharePage), cpu)
		defer a.s.Close()
		b := shareSession(t, m, 1, st, true, withKVPage(sharePage), cpu)
		defer b.s.Close()
		c := shareSession(t, m, 2, st, true, withKVPage(sharePage), cpu)
		defer c.s.Close()
		li := firstAttn(b.s)
		pg := &b.s.kv.layers[li]
		if !pg.isShared(0) {
			t.Fatal("session 1's first page is not shared: the gate has nothing to write into")
		}
		key := b.s.kv.pageKey(li, 0)
		before := st.Refs(key, li*2, 0)
		if write {
			// As a composed block writes its row: the page made its own
			// (cpuWritable), then the row stored in place.
			pg.cowFault = inPlace
			b.s.kv.owned(li, 3)
			l := pg.layout(b.s.kvlAt(li))
			n, off := pg.page(3)
			at := l.slots(off * l.kvDim())
			for i := range l.slots(l.kvDim()) {
				pg.mem.K(n)[at+i], pg.mem.V(n)[at+i] = 9, 9
			}
			pg.cowFault = false
			if !inPlace {
				if pg.isShared(0) {
					t.Fatal("a write into a shared page left it shared")
				}
				if got := st.Refs(key, li*2, 0); got != before-1 {
					t.Fatalf("the written page's references went %d -> %d, want one fewer", before, got)
				}
			}
		}
		var out [][]float32
		lg := c.logits[len(c.logits)-1]
		for k := 0; k < 4; k++ {
			id := int32(argmax(lg))
			var err error
			if lg, err = c.s.Forward(id); err != nil {
				t.Fatal(err)
			}
			out = append(out, append([]float32(nil), lg...))
		}
		return out
	}
	same := func(a, b [][]float32) bool {
		for p := range a {
			for i := range a[p] {
				if math.Float32bits(a[p][i]) != math.Float32bits(b[p][i]) {
					return false
				}
			}
		}
		return true
	}
	want := arm(false, false)
	if got := arm(true, false); !same(want, got) {
		t.Fatal("a write by another session moved this session's logits: the shared page was written in place")
	}
	if bad := arm(true, true); same(want, bad) {
		t.Fatal("a write in place into the shared page left the other session's logits unchanged: " +
			"this gate cannot see the write it guards against")
	}
}

// TestAFailedRestoreSealsItsPages: a restore that finds a shared prefix's
// pages and then gives them up (a miss where its windowed layers' pages
// would be, the fault) runs the prompt from its start, and every page the
// prompt writes is offered to the store again: the session holds the prefix
// as the store's copy, once, as a session whose restore held does, and
// answers as it would alone. Red where the miss left each layer's
// lastSealed past the pages the prompt rewrote.
func TestAFailedRestoreSealsItsPages(t *testing.T) {
	name := shareModels()[0]
	m, err := model.Open(jlmOf(t, testmodels.Path(name)))
	if err != nil {
		t.Fatal(err)
	}
	defer m.Close()
	instOpts := []Option{sharedCPU(t), withKVPage(sharePage)}
	solo := shareSession(t, m, 1, nil, false, instOpts...)
	solo.s.Close()
	st := NewSharedStore()
	first := shareSession(t, m, 0, st, true, instOpts...)
	defer first.s.Close()
	found := 0
	second := shareSession(t, m, 1, st, true, append(append([]Option(nil), instOpts...), withRestoreMissFault(&found))...)
	defer second.s.Close()
	if found < sharePrefix {
		t.Fatalf("the restore found %d positions of the %d-position prefix before it missed: the fault failed no restore", found, sharePrefix)
	}
	if n := second.s.KVRestored(); n != 0 {
		t.Fatalf("the failed restore kept %d positions", n)
	}
	sameTokens(t, "after a failed restore against solo", solo.toks, second.toks)
	pages := 0
	for li := range second.s.kv.layers {
		pg := &second.s.kv.layers[li]
		if pg.p == 0 {
			continue
		}
		for j := 0; j < sharePrefix/pg.p; j++ {
			if !pg.isShared(j) {
				t.Fatalf("block %d's page %d of the prefix is the session's own (lastSealed %d): the pages the failed restore gave up were never sealed again",
					li, j, pg.lastSealed)
			}
			pages++
		}
	}
	if pages == 0 {
		t.Fatal("no layer holds a page of the prefix: the gate checked nothing")
	}
	t.Logf("the restore found %d positions and missed; %d pages of the prefix sealed again, each the store's copy", found, pages)
}
