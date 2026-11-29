package server

import "testing"

// TestPromptChoiceFollowsTheMeasurement drives the prompt arm with costs
// of its own: it measures both arms, runs the cheaper, gives the other a step
// after a run that grows with how far behind it is, and follows a flip.
func TestPromptChoiceFollowsTheMeasurement(t *testing.T) {
	c := newPromptChoice(JointMeasured)
	cost := [2]float64{1000, 250} // joint, apart: ns a prompt token
	run := func(steps int) (apart int) {
		for range steps {
			a := c.apart()
			if a {
				apart++
				c.observe(true, cost[1])
			} else {
				c.observe(false, cost[0])
			}
		}
		return apart
	}
	if !c.apart() {
		t.Fatal("the first prompt step did not measure the apart arm")
	}
	run(2)
	if c.seen[0] == 0 || c.seen[1] == 0 {
		t.Fatalf("two steps measured %v, want both arms", c.seen)
	}
	const steps = 400
	apart := run(steps)
	// Four times dearer: one joint step a run of 32 apart.
	if want := steps * 32 / 33; apart < want-2 || apart == steps {
		t.Fatalf("%d of %d steps ran apart with apart four times cheaper, want about %d and some joint", apart, steps, want)
	}
	cost = [2]float64{250, 1000}
	run(4 * promptReprobeMost)
	if apart := run(steps); apart > steps/4 {
		t.Fatalf("%d of %d steps ran apart after joint became four times cheaper", apart, steps)
	}
	cost = [2]float64{500, 500}
	run(4 * promptReprobeMost)
	if apart := run(steps); apart < steps/16 || apart > steps-steps/16 {
		t.Fatalf("%d of %d steps ran apart with the arms alike: the dearer one was never measured again", apart, steps)
	}

	for _, m := range []struct {
		mode  JointSteps
		apart bool
	}{{JointAlways, false}, {JointNever, true}} {
		c := newPromptChoice(m.mode)
		for i := range 64 {
			if a := c.apart(); a != m.apart {
				t.Fatalf("mode %d step %d ran apart %v", m.mode, i, a)
			}
			c.observe(m.apart, cost[0])
		}
	}
}
