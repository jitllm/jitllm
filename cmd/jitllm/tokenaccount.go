package main

import (
	"fmt"
	"io"
	"time"

	"github.com/jitllm/jitllm/engine/device/gpu"
)

// tokenStep is the tier's cumulative counters after one decoded token and
// what the token took.
type tokenStep struct {
	took                  time.Duration
	misses, subs, replays int
	grows, spaces         int
	drain                 time.Duration
}

// printTokenTrace prints each traced token's own cost: the experts it missed,
// the submissions and replays it made, and whether it grew a history or made
// a page space, from the counters before the first token (the base values).
func printTokenTrace(w io.Writer, misses, subs, replays, grows, spaces int, drain time.Duration, steps []tokenStep) {
	for i, s := range steps {
		fmt.Fprintf(w, "trace token %3d: %6.1f ms, %3d missed, %2d submission(s), %2d replay(s), %d growth(s), %d space(s) made, drain %5.1f ms\n",
			i+1, float64(s.took.Microseconds())/1000, s.misses-misses, s.subs-subs, s.replays-replays, s.grows-grows, s.spaces-spaces,
			float64((s.drain-drain).Microseconds())/1000)
		misses, subs, replays, grows, spaces, drain = s.misses, s.subs, s.replays, s.grows, s.spaces, s.drain
	}
}

// printTokenAccount is where a decoded token's wall time went, from the tier's
// own counters between two readings. The host thread's time is split without
// overlap: staging, the submissions (the closure that issues a token's
// launches, with the mid-block waits of a streamed block inside it -- the
// drain before its selection can be read, the host read and the transfers),
// the read of each submission's answer, and what is outside all of them: the
// wait at the end of a step for the selection log, which is the device
// finishing the step's work, and the Go loop between tokens. A CPU profile of
// the same decode (-tgprofile) says which of these are the host calling into
// the driver and which are the host waiting on the device.
func printTokenAccount(w io.Writer, a, b gpu.Stats, n int, wall time.Duration) {
	us := func(d time.Duration) float64 { return float64(d.Microseconds()) / float64(n) }
	per := func(x int) float64 { return float64(x) / float64(n) }
	stage, submit, read := b.TSubStage-a.TSubStage, b.TSubLaunch-a.TSubLaunch, b.TSubRead-a.TSubRead
	capture := b.TCapture - a.TCapture
	wait, sread, put := b.TStreamWait-a.TStreamWait, b.TStreamRead-a.TStreamRead, b.TStreamPut-a.TStreamPut
	h2d := b.TStreamH2D - a.TStreamH2D
	inside := wait + sread + put
	wallUS := float64(wall.Microseconds()) / float64(n)
	fmt.Fprintf(w, "token account: wall %.1f us/token over %d tokens; %.2f submission(s), %.2f replay(s), %.2f capture(s), %.2f missed-expert upload step(s), %.2f expert(s) missed, %.2f MiB uploaded a token\n",
		wallUS, n, per(b.Submits-a.Submits), per(b.Replays-a.Replays), per(b.Captures-a.Captures),
		per(b.MissUploads[0]-a.MissUploads[0]), per(b.StreamCacheMisses-a.StreamCacheMisses), float64(b.StreamBytes-a.StreamBytes)/(1<<20)/float64(n))
	fmt.Fprintf(w, "token account: stage %.1f, submit %.1f (capture %.1f; the mid-block waits %.1f inside it: drain %.1f, host read %.1f, put %.1f of which host-to-device %.1f), read %.1f us/token\n",
		us(stage), us(submit), us(capture), us(inside), us(wait), us(sread), us(put), us(h2d), us(read))
	if b.Replays == a.Replays {
		fmt.Fprintf(w, "token account: no graph replayed in this decode; %d submissions all issued unrecorded%s; the tier's last error: %q\n",
			b.Submits-a.Submits, graphsOffText(b), b.LastErr)
	}
	fmt.Fprintf(w, "token account: outside the submissions %.1f us/token (the end-of-step selection read waiting on the device, and the Go loop); submit less its waits %.1f us/token\n",
		wallUS-us(stage)-us(submit)-us(read), us(submit)-us(inside))
}

// graphsOffText says that a tier gave up its graphs, and why, or "" for one
// that did not.
func graphsOffText(st gpu.Stats) string {
	if st.GraphsOff == 0 {
		return ""
	}
	return fmt.Sprintf("; GRAPHS DISABLED on %d device(s): %s", st.GraphsOff, st.GraphsOffWhy)
}
