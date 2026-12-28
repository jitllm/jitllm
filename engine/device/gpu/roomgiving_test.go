package gpu

import "testing"

// TestDroppingACacheIsAskedWhatItGivesBack: a card whose budget a cache fills
// to the brim has no room for a history's growth as it stands, and the room
// of the cache once it goes. dropCaches asked room(n) of the card with the
// cache still charged -- room(0) once n was covered by the cache's bytes --
// and so refused to give a cache back when the card was within its slack of
// its budget, the case a cache sized to fill the budget is in as soon as
// anything else charges beside it: the growth failed and the tier carried on
// without its graphs. Each case states the card against both questions, so
// the old one is the violation: it refuses what the new one grants.
func TestDroppingACacheIsAskedWhatItGivesBack(t *testing.T) {
	const limit, space = 1000, 300
	for _, tc := range []struct {
		name       string
		used, need uint64
		want, old  bool
	}{
		{"inside the budget with room to spare", 600, 100, true, true},
		{"at the budget", 1000, 100, true, true},
		{"over the budget by a little", 1001, 100, true, false},
		{"the need is more than the cache gives", 999, 400, false, false},
		{"over the budget by more than the cache holds", 1400, 100, false, false},
	} {
		g := &devTier{devShared: &devShared{Config: &Config{}, limit: limit}, devSess: &devSess{}}
		g.pool = NewPool("test", limit)
		g.used = tc.used
		g.pool.take(tc.used)
		if got := g.roomGiving(tc.need, space); got != tc.want {
			t.Errorf("%s: roomGiving(%d, %d) with %d of %d used = %v, want %v", tc.name, tc.need, space, tc.used, limit, got, tc.want)
		}
		if got := g.room(tc.need - min(tc.need, space)); got != tc.old {
			t.Errorf("%s: the old question room(n-b) = %v, want %v: the case does not tell the two questions apart as stated", tc.name, got, tc.old)
		}
	}
}
