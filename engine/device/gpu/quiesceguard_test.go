package gpu

import "testing"

func TestQuiesceInsideASubmissionIsRefusedNotWaited(t *testing.T) {
	for name, set := range map[string]func(*devTier){
		"submission": func(g *devTier) { g.inSub = true },
		"prologue":   func(g *devTier) { g.prologueHeld = true },
	} {
		g := &devTier{devShared: &devShared{Config: &Config{}}, devSess: &devSess{}, Stats: &Stats{}}
		set(g)
		g.quiesce()
		if g.LastErr == "" {
			t.Errorf("quiesce inside a %s recorded no error", name)
		}
	}
}
