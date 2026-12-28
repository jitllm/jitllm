package history

import "unsafe"

// Binding is a block's history as a call reads and writes it: its
// pages' keys and values, the page table, where the row's keys start and the
// positions a page holds.
type Binding struct {
	Keys, Values      unsafe.Pointer
	Pages             []uint32
	KeyStart, PagePos int
	// Slots is the pages a sequence's arena holds, at least 1: where a row
	// of sequence s finds its pages in the table.
	Slots int
	// Hists are the block's histories past its rows', history h at
	// Hists[h-1], where it keeps any.
	Hists []Hist
}

// Hist is one history of a block past its rows' as a call binds it:
// its entries' keys and values (nil where its values are its keys) and its
// page table.
type Hist struct {
	Keys, Values unsafe.Pointer
	Pages        []uint32
}
