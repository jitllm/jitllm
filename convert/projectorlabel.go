package convert

import "strconv"

// Projector names how a tower's rows become the language model's: Name is the
// converter's label for it (its key in convert/projectors.json), and Code the
// number a container written before the label carried in its place, which the
// converter's library names.
//
// It is the CONVERTER's label and lives here. The container holds no such
// field: a run carries the statement its blocks run, and what a reader needs
// is that statement, never the name of the family it came from. A model whose
// run states nothing is refused by what it lacks ("the container states no
// graphs for its N blocks"), which says what to do about it; a name would only
// say which code to go and look for.
type Projector struct {
	Name string
	Code uint16
}

func (p Projector) String() string {
	switch {
	case p.Name != "":
		return p.Name
	case p.Code != 0:
		return "projector code " + strconv.FormatUint(uint64(p.Code), 10)
	}
	return "no projector"
}
