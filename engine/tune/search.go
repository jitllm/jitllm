package tune

import (
	"encoding/json"
	"strconv"
)

// Search is a tuner's search over one knob's settings, its timings the
// engine's: the engine runs its work at Setting, times it and hands the
// seconds to Observe, so a search never times anything itself, and one
// written in Go and one carried with a model as a script are the same to
// the engine. Settle ends the search at setting v, false where v is not
// one of its settings.
type Search interface {
	Setting() int
	Observe(seconds float64)
	Settled() bool
	Best() int
	Settle(v int) bool
}

// setting is a search's answer as an entry holds it.
type setting struct {
	Setting int `json:"setting"`
}

// Resume settles s at the answer e holds under k, and reports whether e
// held one s takes; a nil e holds none.
func Resume(e Entries, k Key, s Search) bool {
	if e == nil {
		return false
	}
	b, ok := e.Load(k)
	if !ok {
		return false
	}
	var v setting
	if json.Unmarshal(b, &v) != nil {
		return false
	}
	return s.Settle(v.Setting)
}

// Keep saves s's answer under k in e, once s settled; a nil e keeps
// nothing.
func Keep(e Entries, k Key, s Search) error {
	if e == nil || !s.Settled() {
		return nil
	}
	return e.Save(k, []byte(`{"setting":`+strconv.Itoa(s.Best())+`}`))
}
