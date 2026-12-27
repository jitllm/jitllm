package engine

import (
	"time"

	"github.com/jitllm/jitllm/engine/device"
	"github.com/jitllm/jitllm/engine/device/cpudev"
	"github.com/jitllm/jitllm/engine/history"
	"github.com/jitllm/jitllm/format/jlm"
	"github.com/jitllm/jitllm/graph"
)

// The instance reaches the CPU device through these faces, as it reaches a
// card through device.View, never through the device's concrete types
// (srcgate.TestTheCPUIsADevice). Each is what the instance asks of one of
// the CPU device's objects; the device implements each once.

// execution is the CPU device running an instance (cpudev.Exec).
type execution interface {
	device.Placer
	AccountOn(dev string) (device.Account, bool)
	ArenaFor(li int, pp int, latent bool, slots func() int) (*history.Arena, error)
	BankViews(li int, n int, ent [3]*jlm.Entry) bool
	BeginPrefill(onE bool) bool
	BindSession(prev device.Runner, h cpudev.HistoryOf, p cpudev.Prompt) *cpudev.SessionLanes
	Decoding()
	DefaultKV() graph.KVType
	Detach()
	EndPrefill()
	FormPartsAhead(p *device.PartsPlan) func()
	FusedRuns() int64
	Keeps(li int, p *device.LayerPlan) bool
	NextSequence() int64
	NotePrep(err error)
	OthersDecoding() bool
	PagePool() *history.PagePool
	PlaceLanes(n int, l device.Lease, planes [device.MaxRopeTables][]float32, nExpert int, prof bool)
	PlaceParts(p *device.PartsPlan) cpudev.Parts
	PlaceStated(p device.PartPlans, dense device.Tensors, taps []device.Tensors) (*cpudev.Statement, error)
	PrepErr() error
	PrepLayers(lis []int, ps []*device.LayerPlan)
	PrepSplit(li int, p *device.LayerPlan) bool
	RowsServed(li int) device.Decline
	SetFusion(on bool)
	SetPageQuota(bytes uint64, held uint64)
	SetSpinning(on bool)
	SpinFor(d time.Duration)
	Workers() int
}

// executions is the CPU device as instances open it (cpudev.Execs).
type executions interface {
	Attach(st cpudev.Setup) *cpudev.Exec
	Attached(model uint64, mk func() any) any
	Close()
	Frames(q *cpudev.Quota, model uint64, mk func(...jlm.FramesOption) (*jlm.Frames, error)) (*jlm.Frames, error)
	HoldModel(model uint64)
	NewQuota(model uint64, bytes uint64) *cpudev.Quota
	ReleaseModel(model uint64)
}

// lanesRunner is a session's runner on the CPU device (cpudev.SessionLanes).
type lanesRunner interface {
	device.Runner
	CloseRun()
	ReadsTables() bool
	RunErr() error
	RunSplit(li int, pos int, sum []float32, row []float32, want []uint32, picks []uint32) (agreed bool, ok bool)
	SetPromptRows(slot int, base int, bidir bool)
}

// headForm is the CPU device's composed head (cpudev.Head).
type headForm interface {
	Adaptive(p []float32, ids []uint32, cand []float32, w [6]float32, logits []float32, q []float32, pd []float32) (sum float32, weight float32, ok bool)
	Decide(vals []float32, keep []float32, params []float32, prior []float32, probs []float32, stats []float32) bool
	Dist(logits []float32, a device.DrawArgs, pall []float32) (dense bool, ids []uint32, vals []float32, ok bool)
	Draw(logits []float32, a device.DrawArgs, u float32) (int32, bool)
	Greedy(logits []float32) (int32, bool)
	Head(x []float32, logits []float32, hidden []float32) device.Decline
	HeadRows(x []float32, logits []float32, hidden []float32, n int, plane int) device.Decline
	Keep(logits []float32, p []float32, ids []uint32, cand []float32, w [2]float32, out []float32) bool
	Logprobs(logits []float32, n int) (row []float32, ids []uint32, ok bool)
	Mask(dst []float32, logits []float32, mask []float32) bool
	OutNorm(dst []float32, x []float32, n int) device.Decline
	Pick(x []float32, ids []int32, vals []float32) device.Decline
	Stage(logits []float32, p []float32, ids []uint32, cand []float32, a device.DrawArgs, w [4]float32, out []float32) bool
}

// poolForm is the CPU device's composed readout (cpudev.Pool).
type poolForm interface {
	Pool(x []float32, n int, req []uint32, out []float32, raw bool, norm float32) bool
	PrepErr() error
}

// entryForm is the CPU device's composed entry (cpudev.Entry).
type entryForm interface {
	Entry(z []float32, x []float32, toks []int32, rows int) device.Decline
}

// tablesForm is the CPU device's composed rotary tables (cpudev.Tables).
type tablesForm interface {
	SetGrid(req []uint32, pos []uint32)
	Tables(desc []uint32, marks []uint32, outs device.RopeTables) error
}

// inputsForm is the CPU device's composed step inputs (cpudev.Inputs).
type inputsForm interface {
	Embed(x []float32, ple []float32, toks []int32, pos []int, plane int) device.Decline
	Given(x []float32, ple []float32, rows []float32, toks []int32, pos []int, plane int) device.Decline
}
