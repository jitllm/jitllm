package device

// Routed is one call of mixture block Li over N rows, as its experts are
// paged in: each row's position (Pos) and its K picks (Picks, row after
// row, exactly the selection the experts' codes read); the rows the code
// making the router's product read (In, Width floats a row) and that
// product as its kernel phase left it (Out, E a row), each nil where the
// form holds none. Step says a decode step's call rather than a prompt's.
// The slices are the device's own, valid only during the call.
type Routed struct {
	Li, N, K, Width, E int
	Step               bool
	Pos, Picks         []uint32
	In, Out            []float32
}
