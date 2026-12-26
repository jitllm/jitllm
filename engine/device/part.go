package device

import (
	"time"
)

// A part of a model a device serves an instance from its composed forms: a
// whole block, the head, a step's rotary table, a picture's rows... Every
// device counts what it serves by part, the CPU as each card.

type Part uint8

const (
	PartHead Part = iota + 1
	// PartBlock is a whole block, its graph the model's front end's.
	PartBlock
	// PartPrompt is a whole block at a prompt chunk's rows: one sequence's
	// positions, each row its own descriptor.
	PartPrompt
	// PartTable is a step's rotary table (LayerPlan.Tables), written where
	// every block reads it.
	PartTable
	// PartSample is a step's greedy token over the head's logits
	// (Head.Sample), written where the device's argmax writes it.
	PartSample
	// PartEmbed is a decode step's input row (Head.Embed), gathered from
	// the tables the device holds; PartEmbedRows a prompt chunk's input
	// rows, its rows at the chunk's.
	PartEmbed
	PartEmbedRows
	// PartCopy is a block's output, written apart from x where its form
	// reads x in the kernel writing it, copied over x (graph.Copy).
	PartCopy
	// PartTower is a non-causal call's block whole: a picture's rows, one
	// run (the card's runserve.go).
	PartTower
	// PartRows is a picture's rows apart from its blocks: a tower's entry
	// or projector (the card's picrows.go).
	PartRows
	// PartConv is a convolutional tower's block whole, at its input grid's
	// rows.
	PartConv
	// PartHalves is a binary16 history page's conversion, its floats
	// narrowed or its halves widened, as a migration moves it (the card's
	// kvhalves.go).
	PartHalves
	// PartMTP is a prediction block's entry, PartPool an embedding model's
	// readout.
	PartMTP
	PartPool
	NumParts
)

func (k Part) String() string {
	switch k {
	case PartHead:
		return "head"
	case PartBlock:
		return "block"
	case PartPrompt:
		return "prompt block"
	case PartTable:
		return "table"
	case PartSample:
		return "sample"
	case PartEmbed:
		return "input rows"
	case PartEmbedRows:
		return "prompt input rows"
	case PartCopy:
		return "copy"
	case PartTower:
		return "tower block"
	case PartRows:
		return "picture rows"
	case PartConv:
		return "convolutional block"
	case PartHalves:
		return "history page's halves"
	case PartMTP:
		return "prediction entry"
	case PartPool:
		return "readout"
	}
	return ""
}

// Parts names the parts of a model the composer serves, each counted apart
// (Steps.Of).
type Parts uint32

// Steps is what a device served an instance, part by part: the steps the
// composer's forms ran there, the steps it declined and why
// (DeclineName), and the steps of several rows its recurrent blocks
// ran whole on their rows' form or a row at a time. The CPU counts its input
// rows, streams and prediction entry by the row.
type Steps struct {
	Served   [NumParts]int
	Declined [NumParts][NumDeclines]int
	Whole    int
	Stepped  int
}

// Serve counts a step of part p served.
func (s *Steps) Serve(p Part) { s.Served[p]++ }

// Decline counts a step of part p declined for why.
func (s *Steps) Decline(p Part, why Decline) { s.Declined[p][why]++ }

// Of is how many steps of the parts of k were served, and how many were
// declined, by reason.
func (s Steps) Of(k Parts) (served int, declined [NumDeclines]int) {
	for p := range NumParts {
		if k&(1<<p) == 0 {
			continue
		}
		served += s.Served[p]
		for why, n := range s.Declined[p] {
			declined[why] += n
		}
	}
	return served, declined
}

// Add adds o's counts to s.
func (s *Steps) Add(o *Steps) {
	for p := range NumParts {
		s.Served[p] += o.Served[p]
		for why, n := range o.Declined[p] {
			s.Declined[p][why] += n
		}
	}
	s.Whole += o.Whole
	s.Stepped += o.Stepped
}

// Account is what a device kept of what it served an instance and formed
// for it.
type Account struct {
	Steps Steps
	// Forms is how many times each block was formed there: once at its
	// placement, and once more for each relocation back.
	Forms []int
	// Asks is how many forms were asked of the device's form cache, a cached
	// one among them: what an instance's creation, relocation or tuning
	// moves, and a prefill or a generated token must not.
	Asks int64
	// Composing is the time those asks took: composing each form and
	// lowering, compiling and mapping its code, a cached form's lookup among
	// them.
	Composing time.Duration
	// Passes is where composing went: the time each composer pass took
	// over every form the device made, by the pass's name, and the
	// lowerings' as "lower".
	Passes map[string]time.Duration
	// FormErr is the first part the device did not form, nil for none.
	FormErr error
	// RowsDeclined is each block whose form of several rows the device did
	// not form, so its prompt runs a row at a time (Steps.Stepped), with
	// what declined it; empty where every block formed.
	RowsDeclined []RowsDecline
}

// RowsDecline is block Block's refused form of several rows.
type RowsDecline struct {
	Block int
	Why   Decline
	Err   error
}

// Ledger is a device that keeps an Account, by the name of each device it
// is: false where none of them is named dev.
type Ledger interface {
	AccountOn(dev string) (Account, bool)
}

// WindowLogLen is the changes a WindowLog keeps.
const WindowLogLen = 256

// WindowLog is the ids whose counts in a draw's window changed, in order:
// Seq of them since the window was empty, the last WindowLogLen kept, change
// n's at IDs[n%WindowLogLen]. A device holding the window as it stood at
// change m of the same log writes only the counts at the ids since, where
// the log still keeps them.
type WindowLog struct {
	Seq uint64
	IDs [WindowLogLen]int32
}

// Note logs a change of id's count.
func (l *WindowLog) Note(id int32) {
	l.IDs[l.Seq%WindowLogLen] = id
	l.Seq++
}

// Keeps is whether the log holds every change after change m.
func (l *WindowLog) Keeps(m uint64) bool { return m <= l.Seq && l.Seq-m <= WindowLogLen }

// At is change n's id, n one the log keeps.
func (l *WindowLog) At(n uint64) int32 { return l.IDs[n%WindowLogLen] }
