package device

// SplitOut is a card's split of a streamed mixture block's step where its
// pages are: the selected experts its page space holds run there, the rest
// on the host (graph.SplitRouted), whose sum the card adds to its own
// before the rest of the block reads it (graph.SplitAdd), each row its own.
// The engine makes the buffers and the card grows them to its step's rows:
// the card fills Rows, Sel, Picks, Row and Ran and asks Rest for Sum, each
// row's run of each end to end. Sel is the card's selection, Picks the
// experts the host runs in its place, a pick the card runs given one the
// host runs; Row is what the experts read, then the host's mask over the
// picks (1 where the host runs the pick). Ran says which rows the host
// runs: a row whose every pick the space holds is the card's alone, its Sum
// not written. Hits and Misses count the experts each side runs of the
// step.
type SplitOut struct {
	Rows         int
	Sel, Picks   []uint32
	Row, Sum     []float32
	Ran          []bool
	Hits, Misses int
	Rest         SplitOther
}

// SplitOther runs on another device the experts a card left to it of
// block li's split step, writing each row's sum to out.Sum. agreed is
// false where that device's own selection of a row differs from the
// card's: the card then runs the step whole and reads no sum.
type SplitOther interface {
	SplitRest(li int, out *SplitOut) (agreed bool, err error)
}
