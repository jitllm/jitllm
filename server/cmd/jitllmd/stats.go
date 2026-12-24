package main

import (
	"context"
	"flag"
	"fmt"
	"io"
	"strings"
	"time"

	"connectrpc.com/connect"

	v1 "github.com/jitllm/jitllm/server/gen/jitllm/v1"
)

// cmdStats is TelemetryService: what the engine is doing right now. Every
// number is a counter the engine keeps (pool regions, expert dispatch,
// page-ins, bytes read), never a timing either side took.
func cmdStats(ctx context.Context, c cli, args []string) error {
	fs := flag.NewFlagSet("jitllmd stats", flag.ContinueOnError)
	addr := addrFlag(fs)
	modelID := fs.String("model", "", "only this model")
	sessionID := fs.String("session", "", "only this session")
	watch := fs.Bool("watch", false, "stream a snapshot on an interval instead of taking one")
	interval := fs.Int("interval", 1000, "milliseconds between snapshots, with -watch")
	if err := parse(c, fs, args); err != nil {
		return err
	}
	cn, err := target(ctx, c, fs, *addr)
	if err != nil {
		return err
	}

	info, err := cn.Telemetry.GetServerInfo(ctx, connect.NewRequest(&v1.GetServerInfoRequest{}))
	if err != nil {
		return clientError("reading server info", cn.base, err)
	}
	printServerInfo(c.out, info.Msg.GetInfo())

	if !*watch {
		resp, err := cn.Telemetry.GetStats(ctx, connect.NewRequest(&v1.GetStatsRequest{
			ModelId: *modelID, SessionId: *sessionID,
		}))
		if err != nil {
			return clientError("reading stats", cn.base, err)
		}
		printStats(c.out, resp.Msg)
		return nil
	}

	// -watch is a server-pushed stream, printed as it arrives. The server
	// clamps the interval to a floor.
	st, err := cn.Telemetry.WatchStats(ctx, connect.NewRequest(&v1.WatchStatsRequest{
		ModelId: *modelID, SessionId: *sessionID, IntervalMillis: int32(*interval),
	}))
	if err != nil {
		// A cancel that lands while the stream is opening is still the caller's
		// ^C, not a failure to open.
		if ctx.Err() != nil {
			return nil
		}
		return clientError("watching stats", cn.base, err)
	}
	defer st.Close()
	for st.Receive() {
		var b strings.Builder
		// Milliseconds, because the interval floor is 250 ms: at second
		// resolution a stalled watch would look like a working one.
		fmt.Fprintf(&b, "\n---- %s\n", time.UnixMilli(st.Msg().GetUnixMillis()).Format("15:04:05.000"))
		printStats(&b, st.Msg())
		if err := emit(c.out, b.String()); err != nil {
			return err
		}
	}
	// WatchStats streams until cancelled, so ^C is the normal way out and
	// exits 0.
	if err := st.Err(); err != nil && ctx.Err() == nil {
		return clientError("watching stats", cn.base, err)
	}
	return nil
}

func printServerInfo(w io.Writer, i *v1.ServerInfo) {
	if i == nil {
		return
	}
	backends := strings.Join(i.GetAvailableBackends(), ", ")
	if backends == "" {
		backends = "none"
	}
	fmt.Fprintf(w, "jitllmd %s   up %s   %d model(s), %d session(s)   backends %s\n",
		i.GetVersion(), (time.Duration(i.GetUptimeMillis()) * time.Millisecond).Round(time.Second),
		i.GetLoadedModels(), i.GetOpenSessions(), backends)
	fmt.Fprintf(w, "build    %s %s/%s   api %d\n", i.GetRevision(), i.GetOs(), i.GetArch(), i.GetApiVersion())
	fmt.Fprintf(w, "models   %s\n", i.GetModelDirectory())
}

func printStats(w io.Writer, s *v1.GetStatsResponse) {
	printHostPageCache(w, s.GetHostPageCache())
	for _, m := range s.GetModels() {
		fmt.Fprintf(w, "\nmodel %s   %d session(s)   %d tok generated, %d prefilled\n",
			m.GetModelId(), m.GetSessions(), m.GetTokensGenerated(), m.GetTokensPrefilled())
		printResidency(w, "  ", m.GetResidency())
		printBatch(w, "  ", m.GetBatch())
		printPageSources(w, "  ", m.GetPageSources())
		printStreamedHistory(w, "  ", m.GetStreamedHistory())
	}
	for _, ss := range s.GetSessions() {
		state := "idle"
		if ss.GetGenerating() {
			state = "generating"
		}
		if q := ss.GetQueuePosition(); q > 0 {
			state = fmt.Sprintf("waiting, %d ahead", q)
		}
		fmt.Fprintf(w, "\nsession %s   model %s   pos %d   %s\n",
			ss.GetSessionId(), ss.GetModelId(), ss.GetPosition(), state)
		fmt.Fprintf(w, "  tokens   %d generated, %d prefilled\n",
			ss.GetTokensGenerated(), ss.GetTokensPrefilled())
		if p := ss.GetPool(); p != nil {
			// The parallel/inline split matters more than the total: a
			// parallel region ends at a barrier the other cores wait through.
			fmt.Fprintf(w, "  pool     %d parallel / %d inline region(s) over %d worker(s)\n",
				p.GetParallelRegions(), p.GetInlineRegions(), p.GetWorkers())
		}
	}
}

// printBatch is the model's step loop. Joint rows and solo rows are both
// printed: a row stepped alone is a lone request or a session the device could
// not take with the others, which is a fact about the placement, not a fault.
func printBatch(w io.Writer, pad string, b *v1.BatchStats) {
	if b == nil {
		return
	}
	fmt.Fprintf(w, "%sbatch    %d live / %d waiting (width %d)   %d step(s), %d joint\n",
		pad, b.GetLiveRows(), b.GetWaiting(), b.GetWidth(), b.GetSteps(), b.GetJointSteps())
	fmt.Fprintf(w, "%s         rows %d joint / %d solo, at most %d row(s) of %d session(s) a step\n",
		pad, b.GetJointRows(), b.GetSoloRows(), b.GetMaxRowsPerStep(), b.GetMaxSessionsPerStep())
	fmt.Fprintf(w, "%s         prompt %d chunk(s), %d step(s) beside sessions decoding\n",
		pad, b.GetPromptChunks(), b.GetPromptSteps())
	fmt.Fprintf(w, "%s         %d admitted, %d ms waiting in all\n",
		pad, b.GetAdmissions(), b.GetAdmissionWaitMillis())
	fmt.Fprintf(w, "%s         %d prompt(s) sealed into the memory cache, %d ms in all\n",
		pad, b.GetSeals(), b.GetSealMillis())
	if n := b.GetJointRefusals(); n > 0 {
		fmt.Fprintf(w, "%s         %d joint step(s) refused, last: %s\n", pad, n, b.GetLastRefusal())
	}
	fmt.Fprintf(w, "%s         %d step(s) one session after another by choice\n", pad, b.GetSeparateSteps())
	for _, c := range b.GetChoices() {
		how := "joint"
		if !c.GetJoint() {
			how = "one after another"
		}
		if !c.GetSettled() {
			how = "probing"
		}
		fmt.Fprintf(w, "%s         %d row(s): %s (joint %.2f ms, separate %.2f ms a step, %d probe(s))\n",
			pad, c.GetRows(), how, c.GetJointStepMillis(), c.GetSeparateStepMillis(), c.GetProbes())
	}
}

// printPageSources is where the cards' pages came from: a card holding a page
// another misses is a source only while its lock is free, and the busy line
// is what was passed over for it.
func printPageSources(w io.Writer, pad string, p *v1.PageSources) {
	if p == nil {
		return
	}
	fmt.Fprintf(w, "%spages    tensors %d from the host (%s), %d from a card (%s)\n",
		pad, p.GetHostTensors(), p.GetHostTensorBytes().GetHuman(), p.GetPeerTensors(), p.GetPeerTensorBytes().GetHuman())
	fmt.Fprintf(w, "%s         experts %d hit(s), %d miss(es): %d from the host, %d from a card (%s)\n",
		pad, p.GetExpertHits(), p.GetExpertMisses(), p.GetHostExpertPages(), p.GetPeerExpertPages(), p.GetPeerExpertBytes().GetHuman())
	fmt.Fprintf(w, "%s         %d holder(s) passed over busy, %d ms asking holders for their locks\n",
		pad, p.GetPeerBusy(), p.GetPeerLockMicros()/1000)
}

// printStreamedHistory is the history the cards no longer hold. Nothing is
// printed where nothing left: a model whose history fits is the normal case,
// and a zero line would read as a fault.
func printStreamedHistory(w io.Writer, pad string, h *v1.StreamedHistory) {
	if h == nil || h.GetEvictions() == 0 && h.GetPasses() == 0 {
		return
	}
	fmt.Fprintf(w, "%shistory  %d page(s) sent home, %d brought back, %d at home now\n",
		pad, h.GetEvictions(), h.GetPagesBack(), h.GetPagesAtHome())
	// The width is the cost: a pass a page wide re-uploads the evicted prefix
	// a page at a time, and attention over it is the staged form, not flash.
	fmt.Fprintf(w, "%s         %d streamed pass(es), narrowest %d page(s) a pass, deepest prefix %d pass(es) of %d reserved for\n",
		pad, h.GetPasses(), h.GetNarrowestPassPages(), h.GetDeepestPrefixPasses(), h.GetPassReserve())
}

func printResidency(w io.Writer, pad string, r *v1.Residency) {
	if r == nil {
		return
	}
	// fits is printed as a boolean because one page short of fitting is a
	// cliff: one eviction and one page read every token. It is the host's
	// budget: what a device reads into its own frames is the read line's.
	verdict := "PAGES -- the host's budget evicts"
	if r.GetFits() {
		verdict = "FITS -- the host's budget evicts nothing"
	}
	fmt.Fprintf(w, "%sresident %s of %s budget   %d of %d block(s) in %d frame(s)   %s\n",
		pad, bytesOf(r.GetResident()), bytesOf(r.GetBudget()),
		r.GetResidentBlocks(), r.GetBlocks(), r.GetFrames(), verdict)
	fmt.Fprintf(w, "%spager    %d page-in(s), %d eviction(s), %d dropped with room to keep them\n",
		pad, r.GetPageIns(), r.GetEvictions(), r.GetDropped())
	fmt.Fprintf(w, "%sread     %s from the file in %d request(s), every device's frames\n",
		pad, bytesOf(r.GetBytesRead()), r.GetReadRequests())
}

// printHostPageCache is the process's host page cache: each pool's bytes, what
// it served and what was read, and the heat ranking its pages.
func printHostPageCache(w io.Writer, c *v1.HostPageCache) {
	if c == nil {
		return
	}
	gib := func(n uint64) float64 { return float64(n) / (1 << 30) }
	fmt.Fprintf(w, "host page cache")
	for _, p := range c.GetPools() {
		fmt.Fprintf(w, "   %s %.2f of %.2f GiB", p.GetLocation(), gib(p.GetHeldBytes()), gib(p.GetEffectiveBytes()))
		if l := p.GetLockedBytes(); l > 0 {
			fmt.Fprintf(w, " (%.2f locked)", gib(l))
		}
	}
	fmt.Fprintf(w, "\n  %d hit(s) %.2f GiB, %d read(s) %.2f GiB, %.2f GiB read again; %d admitted, %d refused, %d evicted\n",
		c.GetHits(), gib(c.GetHitBytes()), c.GetReads(), gib(c.GetReadBytes()), gib(c.GetReadAgainBytes()),
		c.GetAdmitted(), c.GetRefused(), c.GetEvicted())
	fmt.Fprintf(w, "  heat half-life %d s, coldest held %.2f/s, hottest out %.2f/s\n",
		c.GetHalfLifeMillis()/1000, c.GetColdestHeldPerSecond(), c.GetHottestOutPerSecond())
}
