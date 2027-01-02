package nn

import (
	"unsafe"

	"github.com/jitllm/jitllm/nn/history"
)

// HistoryBinding is a block's history as a call reads and writes it: its
// pages' keys and values, the page table, where the row's keys start and the
// positions a page holds.
type HistoryBinding struct {
	Keys, Values      unsafe.Pointer
	Pages             []uint32
	KeyStart, PagePos int
	// Slots is the pages a sequence's arena holds, at least 1: where a row
	// of sequence s finds its pages in the table.
	Slots int
	// Hists are the block's histories past its rows', history h at
	// Hists[h-1], where it keeps any.
	Hists []HistTable
}

// HistTable is one history of a block past its rows' as a call binds it:
// its entries' keys and values (nil where its values are its keys) and its
// page table.
type HistTable struct {
	Keys, Values unsafe.Pointer
	Pages        []uint32
}

// History is a session's history as the CPU device asks for it: the policy
// that holds its pages (residency, sharing, the store) is the engine's.
type History interface {
	// View is the session's view of the device the history's blocks read
	// their pages and recurrent state through; nil reads as an empty one.
	View() *history.View
	// MigrateKV takes block li's history of pos positions from the floats k
	// and v (in), or gives it into them, its rows converted from or to the
	// history's own format through conv where they are not floats.
	MigrateKV(li int, k, v []float32, pos int, in bool, conv KVConvDevice) bool
	// MigrateKVRange is MigrateKV of positions [from, pos), their rows in k
	// and v from position from.
	MigrateKVRange(li, from, pos int, k, v []float32, in bool, conv KVConvDevice) bool
	// MigrateHistory takes block li's history h past its rows -- an entry
	// each period positions -- from e (in), or gives it into e: the entries
	// pos positions closed, in order, converted from or to the history's own
	// format through conv where it is not floats.
	MigrateHistory(li, h int, e []float32, pos int, in bool, conv KVConvDevice) bool
	// Own makes the page block li writes pos into resident and its own,
	// where its history is paged: a row of a step across sessions writes
	// its own session's page before any session's rows read.
	Own(li, pos int)
	// Prepare makes block li's history ready for a row at pos, its page
	// table nseq sequences wide: the page pos is written into resident and
	// its own, the pages the row reads resident. A decline says why it is not.
	Prepare(li, pos, nseq int) (HistoryBinding, Decline, error)
	// Commit records that block li wrote the row at pos.
	Commit(li, pos int)
	// PrepareRows makes block li's history ready for rows at pos, in any
	// order: every row's page written before any is read, the keys every
	// row reads resident; keys is the most the call's form reads. A decline
	// says why the form cannot take them, an error why a page could not be
	// had.
	PrepareRows(li int, pos []int, keys int) (Decline, error)
	// Rows is how a call of rows binds block li's history, its page table
	// nseq sequences wide.
	Rows(li, nseq int) (HistoryBinding, error)
	// KeyStart is where block li's keys the row at pos reads start.
	KeyStart(li, pos int) int
	// Spent says block li's call over a prompt chunk's rows is done. A
	// history no later call reads (an input's: each block's keys are its own
	// call's) lets the block's pages go.
	Spent(li int)
}

// HistoryOf is what a session's calls read their history from: the
// history block li reads as it is at the call, which a relayout replaces --
// the session's, or the k/v of its own a block that keeps no history
// writes and reads within its call.
type HistoryOf interface{ History(li int) History }

// Prompt is a session's say over a linear block's summary as its prompt's
// rows run on the CPU device: whether a speculation step keeps each row's
// (Snaps, Snap), and the restore points the prompt seals it at (Points,
// Point, Seal).
type Prompt interface {
	Points() bool
	Point(pos int) bool
	Seal(li, slot, pos int)
}

// SessionBinder is a device that binds a session's view of it to the
// instance it runs for: prev is the session's view from an earlier lease
// (nil the first time), bound again in place, h its history and p its
// prompt. It says false where the device runs no blocks for the instance.
type SessionBinder interface {
	BindSession(prev LayerRunner, h HistoryOf, p Prompt) (LayerRunner, bool)
}
