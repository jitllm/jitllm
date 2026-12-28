package server

import (
	"bytes"
	"context"
	"errors"
	"fmt"
	"io"
	"net/http"
	"strconv"
	"sync/atomic"
	"time"

	"github.com/jitllm/jitllm/engine"
	"github.com/jitllm/jitllm/model"
)

// What a request pays before its first token, and the four things here that
// cut it:
//
//   - The memory cache. Every loaded model keeps one bounded engine.MemStore,
//     and every generate that starts its sequence prefills through it
//     (Instance.PrefillCached), so a chat's second turn or a system prompt
//     another request already ran restores its prefix instead of computing
//     it. The store is a share of the model's host budget, taken out of
//     what the pager may hold (applyPageBudget).
//   - The instance pool. A model_id request ran on an instance built for it and
//     closed after it; Close quiesces the device and retires its recordings,
//     and a fresh instance grows its batch scratch again. A finished request's
//     instance is reset and kept for the next, up to a bound.
//   - Warm-up at load (LoadOptions.Warm): a short prefill and a decode step
//     on a pooled instance, so the first request does not pay the JIT's
//     emission and the device's first recordings.
//   - Admission: a bounded count of requests per model, past which a request
//     is refused with ErrOverloaded (429 and Retry-After over HTTP) rather
//     than queued without end; a solo prefill stops between chunks when its
//     client goes.

// ErrOverloaded is a request refused because its model already holds as many
// as Config.MaxQueue allows. Nothing was run; retrying later is correct. The
// error returned wraps it in an *OverloadedError carrying how long to wait.
const ErrOverloaded serverError = "server: the model's request queue is full"

// OverloadedError is ErrOverloaded with the wait an HTTP refusal names in
// Retry-After.
type OverloadedError struct {
	Model      string
	Held       int
	RetryAfter time.Duration
}

func (o *OverloadedError) Error() string {
	return fmt.Sprintf("%v: model %q holds %d request(s)", ErrOverloaded, o.Model, o.Held)
}

// Unwrap makes errors.Is(err, ErrOverloaded) hold.
func (o *OverloadedError) Unwrap() error { return ErrOverloaded }

// retryAfter sets Retry-After from an *OverloadedError, in whole seconds,
// at least one.
func retryAfter(w http.ResponseWriter, err error) {
	var o *OverloadedError
	if !errors.As(err, &o) {
		return
	}
	w.Header().Set("Retry-After", strconv.Itoa(max(1, int((o.RetryAfter+time.Second-1)/time.Second))))
}

// admissionChecker is a Backend that can say, before a stream opens, that a
// generate would be refused -- once the stream's 200 is written a refusal can
// only be an error frame. It reserves nothing: Generate decides again, and a
// request that loses the race in between gets the frame.
type admissionChecker interface {
	CheckAdmission(o GenerateOptions) error
}

// admits asks b whether o would be admitted, when b can say.
func admits(b Backend, o GenerateOptions) error {
	if a, ok := b.(admissionChecker); ok {
		return a.CheckAdmission(o)
	}
	return nil
}

// modelOf is the model a generate of o runs on, or nil when o names none
// that is loaded (Generate reports that).
func (e *Engine) modelOf(o GenerateOptions) *LoadedModel {
	if o.SessionID != "" {
		s, err := e.Session(o.SessionID)
		if err != nil {
			return nil
		}
		return s.lm
	}
	lm, err := e.Model(o.ModelID)
	if err != nil {
		return nil
	}
	return lm
}

// CheckAdmission reports the ErrOverloaded a generate of o would get now,
// the refusal of a picture for a model with no tower, and of a system prompt
// for a chat template with no system role.
func (e *Engine) CheckAdmission(o GenerateOptions) error {
	lm := e.modelOf(o)
	if lm == nil {
		return nil
	}
	ch := o.Prompt.Chat
	if ch.carriesMedia() && !lm.m.SeesPictures() {
		return fmt.Errorf("%w: model %q does not accept images: it carries no vision tower", ErrInvalid, lm.id)
	}
	if o.Prompt.Kind == PromptChat && ch.carriesSystem() {
		_, err := lm.m.ChatPrompt(ch.messages(), ch.options())
		if errors.As(err, new(*model.SystemRoleError)) {
			return chatErr(ch.named(err))
		}
	}
	if t := &lm.ttft; t.queueCap > 0 && int(t.inflight.Load()) >= t.queueCap {
		t.refused.Add(1)
		return e.overloaded(lm)
	}
	return nil
}

func (e *Engine) overloaded(lm *LoadedModel) error {
	ra := e.cfg.RetryAfter
	if ra <= 0 {
		ra = time.Second
	}
	return &OverloadedError{Model: lm.id, Held: lm.ttft.queueCap, RetryAfter: ra}
}

// defaultMaxQueue is Config.MaxQueue when it is zero.
const defaultMaxQueue = 64

// storeShare is the fraction of a model's host share its memory cache may
// hold, when Config.MemCacheBytes does not say: an eighth, the same slice
// a backgrounded model keeps (backgroundShare).
const storeShare = 8

// MemCacheStats is a model's memory cache and its sessions, as counted.
type MemCacheStats struct {
	// Store is the memory cache: the pages held once that generates share
	// (engine.SharedStore, its lookups counting a card's mapped names) with
	// the copying cache a layered server and a session on a device that
	// names no pages use, and what parked sessions hold in either.
	Store engine.MemStoreStats
	// Restored and Computed are prompt positions taken from the store and
	// prefilled, over every generate that started its sequence.
	Restored, Computed int64
	// SessionsOpened and SessionsClosed count the model.Sessions opened on
	// the model's instance and closed.
	SessionsOpened, SessionsClosed int64
	// Warmed says a warm-up ran at load.
	Warmed bool
	// Refused counts requests turned away with ErrOverloaded.
	Refused int64
}

// ttft is a LoadedModel's share of the above.
type ttft struct {
	store *engine.MemStore // nil with Config.NoMemCache
	// shared is the model's pages held once (engine.SharedStore), which its
	// Deciders share through: nil with Config.NoMemCache.
	shared *engine.SharedStore
	// layered says kv writes through to a prompt store on disk, which the
	// shared store does not: a generate then keeps the copying cache.
	layered bool
	// kv is what an instance is pointed at: the memory cache, or the memory cache
	// over Config.PromptStore (layered) when the server has one.
	kv engine.KVStore
	ns string

	// limit is the bound the two stores were last held to between them.
	limit atomic.Uint64

	inflight atomic.Int32
	queueCap int

	restored, computed             atomic.Int64
	sessionsOpened, sessionsClosed atomic.Int64
	refused                        atomic.Int64
	warmed                         atomic.Bool
}

// initTTFT sets lm's memory cache and queue bound from the config.
func (e *Engine) initTTFT(lm *LoadedModel, o LoadOptions) {
	t := &lm.ttft
	if !e.cfg.NoMemCache {
		t.store = engine.NewBoundedMemStore(1)
		t.shared = engine.NewSharedStore()
		// The namespace names this load: the store is the model's own, and
		// the KV width and page geometry are fixed for its life.
		t.ns = fmt.Sprintf("jitllmd/%s/%d", lm.id, lm.loadedAt.UnixNano())
		t.kv = t.store
		if e.cfg.PromptStore != nil {
			t.kv = &layered{mem: t.store, disk: e.cfg.PromptStore}
			t.layered = true
		}
	}
	switch {
	case e.cfg.MaxQueue < 0:
		t.queueCap = 0
	case e.cfg.MaxQueue > 0:
		t.queueCap = e.cfg.MaxQueue
	default:
		t.queueCap = defaultMaxQueue
	}
}

// storeLimit is the memory cache's bound under a host share: what the config
// names, else an eighth of the share -- and never more than an eighth of what
// the cache holds plus what the host has available now.
//
// The share is divided from what the host offered at load, and a cache grows
// for as long as distinct prompts arrive: an eighth of a 190 GB share is
// 24 GB for a 0.8 GB model, and four such servers bound to one 128 GB NUMA
// node may each grow to it. Re-read after every generate, the second bound
// follows the host: as other processes (or other servers) fill it, each cache
// stops growing: each settles where it holds an eighth of what it holds plus
// what is free, so n caches on one host hold at most n/(n+7) of the memory
// that was free (four: 36%). now is the host's available memory, read once
// per re-division (applyPageBudget): a read is several files and a system
// call.
func (e *Engine) storeLimit(share, held, now uint64) uint64 {
	if e.cfg.MemCacheBytes > 0 {
		return e.cfg.MemCacheBytes
	}
	lim := share / storeShare
	if now > 0 {
		lim = min(lim, (held+now)/storeShare)
	}
	return max(lim, 1)
}

// admitQueue counts a request against its model's bound, or refuses it. The
// returned func gives the slot back.
func (e *Engine) admitQueue(lm *LoadedModel) (func(), error) {
	t := &lm.ttft
	n := t.inflight.Add(1)
	if t.queueCap > 0 && int(n) > t.queueCap {
		t.inflight.Add(-1)
		t.refused.Add(1)
		return nil, e.overloaded(lm)
	}
	return func() { t.inflight.Add(-1) }, nil
}

// PromptCache reports the model's memory cache, pool and admission counters.
func (e *Engine) MemCacheStats(lm *LoadedModel) MemCacheStats {
	t := &lm.ttft
	var st engine.MemStoreStats
	if t.store != nil {
		st = t.store.Stats()
	}
	if t.shared != nil {
		sh := t.shared.Stats()
		st.Hits, st.Misses, st.Sets, st.Evicted = st.Hits+sh.Hits, st.Misses+sh.Misses, st.Sets+sh.Sets, st.Evicted+sh.Evicted
		st.Pages, st.Bytes, st.Pinned = st.Pages+sh.Pages, st.Bytes+sh.Bytes, st.Pinned+sh.Pinned
		// The two are held to one bound between them (applyPageBudget).
		st.Limit = t.limit.Load()
	}
	return MemCacheStats{
		Store:          st,
		Restored:       t.restored.Load(),
		Computed:       t.computed.Load(),
		SessionsOpened: t.sessionsOpened.Load(),
		SessionsClosed: t.sessionsClosed.Load(),
		Warmed:         t.warmed.Load(),
		Refused:        t.refused.Load(),
	}
}

// releaseEphemeral ends a model_id request's session: unregistered as
// CloseSession does, and kept for the next request when there is room and
// the model is still loaded (spareSession), closed otherwise.
func (e *Engine) releaseEphemeral(s *Session) {
	e.mu.Lock()
	delete(e.sessions, s.id)
	delete(s.lm.sessions, s.id)
	e.mu.Unlock()
	if e.spareSession(s) {
		// Its history went with the reset: the pager takes the room back.
		e.applyPageBudget(s.lm, nil)
		e.noteGiveBack(s.lm)
		return
	}
	if s.closed.Swap(true) {
		return
	}
	s.cancelGeneration()
	s.mu.Lock()
	if s.parkView != nil {
		s.parkView.Release()
		s.parkView = nil
	}
	s.ms.Close()
	s.mu.Unlock()
	s.lm.ttft.sessionsClosed.Add(1)
	e.applyPageBudget(s.lm, nil)
	e.noteGiveBack(s.lm)
}

// spareSession keeps a model_id request's session for the next one
// (takeSpare), its history reset where it is. Its device view, its arenas and
// the graphs the card recorded for it come with it, and a session opened anew
// pays for each again (Llama-3.1-8B on a V100, a repeated 512-token
// /v1/completions: 26 ms on a session kept, 33 on one opened). The model holds
// at most as many sessions, open and spare, as it was loaded for
// (LoadOptions.Sessions), so a spare holds room the load planned. A closed or
// parked session, or one whose model is gone, is not kept.
func (e *Engine) spareSession(s *Session) bool {
	lm := s.lm
	room := func() bool {
		return e.models[lm.id] == lm && len(lm.sessions)+len(lm.spare) < max(lm.open.Sessions, 1)
	}
	e.mu.RLock()
	ok := room()
	e.mu.RUnlock()
	if !ok || s.closed.Load() || s.parked.Load() {
		return false
	}
	ctx := context.Background()
	s.mu.Lock()
	err := s.attachStore(ctx, false)
	if err == nil {
		err = s.reset(ctx)
	}
	clear(s.rows)
	s.ms.Release()
	s.refresh()
	s.mu.Unlock()
	if err != nil {
		return false
	}
	e.mu.Lock()
	defer e.mu.Unlock()
	if !room() {
		return false
	}
	lm.spare = append(lm.spare, s)
	return true
}

// trimSpares gives the card the history pages lm's spare sessions keep from
// their last request (engine.Instance.TrimDeviceHistory), for blocks to come
// back into while none of lm's requests runs (reclaimOwed). Each spare is
// off the list while it is trimmed, so no request is handed one mid-trim,
// and goes back where the list still has room for it.
func (e *Engine) trimSpares(lm *LoadedModel) {
	e.mu.Lock()
	spares := lm.spare
	lm.spare = nil
	e.mu.Unlock()
	ctx := context.Background()
	for _, s := range spares {
		s.mu.Lock()
		if in, err := s.ms.Hold(ctx, engine.PhasePrefill); err == nil {
			in.TrimDeviceHistory()
			s.ms.Unhold(in)
		}
		s.ms.Release()
		s.mu.Unlock()
	}
	var drop []*Session
	e.mu.Lock()
	for _, s := range spares {
		if e.models[lm.id] == lm && len(lm.sessions)+len(lm.spare) < max(lm.open.Sessions, 1) {
			lm.spare = append(lm.spare, s)
		} else {
			drop = append(drop, s)
		}
	}
	e.mu.Unlock()
	for _, s := range drop {
		s.close()
	}
}

// takeSpare is a spare session of the model o names (spareSession),
// registered under an id of its own with what a session opened for o starts
// with: its own sampler seed, unpinned, at the default priority. A spare left
// on a tier the model has since left, or at another default length, is
// closed.
func (e *Engine) takeSpare(o GenerateOptions) *Session {
	lm := e.loadedNamed(o.ModelID)
	if lm == nil {
		return nil
	}
	dev, maxSeq := lm.device(), e.defaultMaxSeq(lm)
	e.mu.Lock()
	var s *Session
	for len(lm.spare) > 0 && s == nil {
		s = lm.spare[len(lm.spare)-1]
		lm.spare = lm.spare[:len(lm.spare)-1]
		if b := s.tier.Load(); b == nil || b.d != dev || s.maxSeq != maxSeq {
			e.mu.Unlock()
			s.close()
			e.mu.Lock()
			s = nil
		}
	}
	if s == nil {
		e.mu.Unlock()
		return nil
	}
	s.id, s.created = e.nextID("s"), time.Now()
	s.sampling, s.undrawn = sessionSampler(nil, lm, s.maxSeq, o.ModelName)
	s.generated.Store(0)
	s.prefilled.Store(0)
	s.priority.Store(0)
	s.pinned.Store(false)
	s.lastUsed.Store(time.Now().UnixMilli())
	e.sessions[s.id] = s
	lm.sessions[s.id] = s
	e.mu.Unlock()
	return s
}

// closeIdle closes the memory cache. The model is already unpublished.
func (e *Engine) closeIdle(lm *LoadedModel) {
	if lm.ttft.store != nil {
		lm.ttft.store.Close()
	}
}

// useStore says whether this generate prefills through the model's prompt
// store: every generate that starts its sequence, unless the session carries
// a store of its own. A row of the step loop restores first and runs the rest
// of its prompt as a row (generateBatched), so the store costs the batch
// nothing.
func (e *Engine) useStore(s *Session, o GenerateOptions) bool {
	return s.lm.ttft.store != nil && !o.Continue && !s.cached
}

// attachDecider points a decider's fresh session at the model's store for
// its life, as attachStore does a generate's: its questions' prompts share
// the template's preamble and the state, and requests the preamble. A
// decider whose prompts no prefix stands for (engine.Decider.Caches) is left
// without one.
func (t *ttft) attachDecider(in *engine.Instance, d *engine.Decider) error {
	if t.kv == nil || !d.Caches() {
		return nil
	}
	if err := in.SetCacheKey(t.ns); err != nil {
		return err
	}
	if t.shared != nil && !t.layered && in.ShareKV(t.shared) == nil {
		return nil
	}
	in.SetKVStore(t.kv)
	return nil
}

// attachStore points s's instance at the model's store for one generate, or
// takes it away. The instance is at position 0 (the caller reset it).
//
// The prefix a generate restores is the shared store's pages, held once
// (engine.SharedStore): on a card the session maps the card's named pages
// into its table, on the host it aliases the store's, and what it seals
// becomes the store's -- no history copied home and back up. A server with a
// prompt store on disk keeps the copying cache, which is what writes through
// to that disk, and so does a session placed on a device that names no pages.
func (s *Session) attachStore(ctx context.Context, on bool) error {
	if !on {
		if s.storeOn {
			if err := s.unshare(ctx); err != nil {
				return err
			}
			s.ms.SetKVStore(nil)
			if err := s.ms.SetCacheKey(""); err != nil {
				return err
			}
			s.storeOn = false
		}
		return nil
	}
	if err := s.ms.SetCacheKey(s.lm.ttft.ns); err != nil {
		return err
	}
	if t := &s.lm.ttft; t.shared != nil && !t.layered {
		in, err := s.ms.Hold(ctx, engine.PhasePrefill)
		if err != nil {
			return err
		}
		err = in.ShareKV(t.shared)
		s.ms.Unhold(in)
		if err == nil {
			s.shares, s.storeOn = true, true
			return nil
		}
	}
	s.ms.SetKVStore(s.lm.ttft.kv)
	s.storeOn = true
	return nil
}

// unshare ends the session's sharing, if it shares: its references to the
// store's pages go and the sequence starts over.
func (s *Session) unshare(ctx context.Context) error {
	if !s.shares {
		return nil
	}
	in, err := s.ms.Hold(ctx, engine.PhasePrefill)
	if err != nil {
		return err
	}
	in.UnshareKV()
	s.ms.Unhold(in)
	s.shares = false
	return nil
}

// warm runs what a first request would on a pooled instance: a short prefill and
// one decode step, so the JIT's kernels for those shapes are emitted and the
// device's first recordings made before a request waits on them. Nothing is
// counted as served and nothing goes into the memory cache.
func (e *Engine) warm(lm *LoadedModel) error {
	if lm.m.Vocab == nil {
		return nil
	}
	if len(lm.m.Cfg.Labels) != 0 {
		start := time.Now()
		if _, err := e.Tag(context.Background(), TagOptions{Model: lm.id, Inputs: []string{"Hello"}}); err != nil {
			return fmt.Errorf("server: warming %q: %w", lm.id, err)
		}
		lm.ttft.warmed.Store(true)
		lm.warmTook = time.Since(start)
		return nil
	}
	if lm.m.IsEmbedding() {
		start := time.Now()
		if _, err := e.Embed(context.Background(), EmbedOptions{Model: lm.id, Inputs: []Prompt{{Kind: PromptText, Text: "Hello"}}}); err != nil {
			return fmt.Errorf("server: warming %q: %w", lm.id, err)
		}
		lm.ttft.warmed.Store(true)
		lm.warmTook = time.Since(start)
		return nil
	}
	s, err := e.CreateSession(SessionOptions{ModelID: lm.id})
	if err != nil {
		return err
	}
	defer e.releaseEphemeral(s)
	s.mu.Lock()
	defer s.mu.Unlock()
	ids := lm.m.Vocab.Encode("Hello", true)
	if len(ids) == 0 {
		return nil
	}
	start := time.Now()
	ctx := context.Background()
	var next int32
	if err := s.ms.Run(ctx, engine.PhasePrefill, func(in *engine.Instance) error {
		lg, err := in.Prefill(ids)
		if err != nil {
			return err
		}
		next, err = in.Sample(nil, lg)
		return err
	}); err != nil {
		return fmt.Errorf("server: warming %q: %w", lm.id, err)
	}
	if err := s.ms.Run(ctx, engine.PhaseGenerate, func(in *engine.Instance) error {
		_, err := in.Forward(next)
		return err
	}); err != nil {
		return fmt.Errorf("server: warming %q: %w", lm.id, err)
	}
	lm.ttft.warmed.Store(true)
	lm.warmTook = time.Since(start)
	return nil
}

// layered is the memory cache over the server's prompt store
// (Config.PromptStore, jitllmd's -kv-cache directory): a page is looked for in
// memory first and on disk second, and a disk hit is copied up so the next
// restore of it is a memory one; a page offered is kept in both, so the disk
// keeps what the memory cache evicts. Drop forgets both.
//
// A model_id request's namespace names its load (initTTFT), so what it leaves
// on disk serves this process only; a session created with prompt_cache names
// its own, and its pages outlive the process as the disk store's always did.
type layered struct {
	mem  *engine.MemStore
	disk engine.KVStore
}

func (l *layered) Get(cacheId string, layer, index int, page io.Writer) error {
	err := l.mem.Get(cacheId, layer, index, page)
	if !errors.Is(err, engine.ErrNoPage) {
		return err
	}
	var b bytes.Buffer
	if err := l.disk.Get(cacheId, layer, index, &b); err != nil {
		return err
	}
	if err := l.mem.Set(cacheId, layer, index, bytes.NewReader(b.Bytes())); err != nil {
		return err
	}
	_, err = page.Write(b.Bytes())
	return err
}

func (l *layered) Set(cacheId string, layer, index int, page io.Reader) error {
	b, err := io.ReadAll(page)
	if err != nil {
		return err
	}
	if err := l.mem.Set(cacheId, layer, index, bytes.NewReader(b)); err != nil {
		return err
	}
	return l.disk.Set(cacheId, layer, index, bytes.NewReader(b))
}

func (l *layered) Drop(cacheId string) error {
	if err := l.mem.Drop(cacheId); err != nil {
		return err
	}
	return l.disk.Drop(cacheId)
}
