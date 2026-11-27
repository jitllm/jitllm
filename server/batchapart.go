package server

import "time"

// A prompt chunk can run two ways beside the decoding rows. As rows of the
// joint step it shares the step's read of the weights, but a ragged step's
// attention is a sequence a row: each of the chunk's rows reads its whole
// history alone, so a chunk of k rows at s positions reads about k*s
// positions. Apart, as its session's own prefill (a one-run engine.StepRuns,
// as a pipelined chunk runs), it pays a read of the weights of its own and
// attends as a prompt does, its rows sharing each block of history. On a V100
// (Llama 3.1 8B, 2k-token prompts) a joint step carried about 50 prompt rows
// in 65 ms where the prompt alone runs 128 in 47; the joint arm's cost grows
// with the history and the apart arm's does not, so neither wins everywhere.
//
// promptChoice measures both in situ: each arm's time a prompt token added to
// its step, a moving average per arm, the cheaper run and the other measured
// again after a run of prompt steps (reprobe), since the histories the chunks
// attend grow under it. Config.PromptSteps pins an arm.
type promptChoice struct {
	mode JointSteps
	// cost is each arm's moving time per prompt token, in nanoseconds: joint
	// [0], apart [1]; seen how many steps measured it.
	cost [2]float64
	seen [2]int
	// steps counts the prompt steps since the cheaper arm last gave way.
	steps int
}

const (
	// promptReprobe is the prompt steps the cheaper arm runs before the other
	// runs one where the two measure alike: a lost step every eight bounds a
	// wrong arm's cost and follows the histories' growth within a prompt.
	promptReprobe = 8
	// promptReprobeMost bounds the steps between two probes: a prompt of
	// 2k tokens is a few dozen steps, and the arms' costs move with each
	// history it starts.
	promptReprobeMost = 48
	// promptAlpha is how fast an arm's cost forgets.
	promptAlpha = 0.25
	// apartStart is the apart budget before anything is measured, against
	// its prefill chunk: a chunk apart pays a read of the weights, and a
	// handful of tokens would price the arm by that read alone.
	apartStart = 4
)

func newPromptChoice(mode JointSteps) *promptChoice { return &promptChoice{mode: mode} }

// apart says whether this step's prompt chunks run apart.
func (c *promptChoice) apart() bool {
	switch c.mode {
	case JointAlways:
		return false
	case JointNever:
		return true
	}
	switch {
	case c.seen[1] == 0:
		return true
	case c.seen[0] == 0:
		return false
	}
	cheap := c.cost[1] < c.cost[0]
	if c.steps >= c.reprobe() {
		return !cheap
	}
	return cheap
}

// reprobe is the prompt steps the cheaper arm runs before the other runs one:
// promptReprobe times how many times dearer the other measured, at most
// promptReprobeMost, so an arm far behind costs as little as one near it.
func (c *promptChoice) reprobe() int {
	lo, hi := min(c.cost[0], c.cost[1]), max(c.cost[0], c.cost[1])
	if lo <= 0 {
		return promptReprobe
	}
	return int(min(promptReprobe*hi/lo, promptReprobeMost))
}

// observe takes a prompt step's arm and the time its prompt tokens added to it,
// per token.
func (c *promptChoice) observe(apart bool, perToken float64) {
	incumbent := c.seen[0] > 0 && c.seen[1] > 0 && apart == (c.cost[1] < c.cost[0])
	a := 0
	if apart {
		a = 1
	}
	if c.seen[a] == 0 {
		c.cost[a] = perToken
	} else {
		c.cost[a] += promptAlpha * (perToken - c.cost[a])
	}
	c.seen[a]++
	if incumbent {
		c.steps++
	} else {
		c.steps = 0
	}
}

// prompting reports whether an admitted row is still feeding its prompt.
func (lp *stepLoop) prompting() bool {
	for _, r := range lp.rows {
		if r.prompting() {
			return true
		}
	}
	return false
}

// observePrompt takes a step's time d: its decoding rows and the prompt
// tokens it carried, apart or in the joint step. A step apart times its
// chunks alone (stepLoop.apartNs), so the rest of it is a decode step,
// measured as one for both budgets; a joint step's prompt tokens cost what
// it took past a decode step.
func (lp *stepLoop) observePrompt(apart bool, decoding, prompt int, d time.Duration) {
	if apart {
		if decoding > 0 {
			lp.apartBudget.noteDecode(d - lp.apartNs)
		}
		lp.apartBudget.observe(decoding, prompt, d)
		lp.budget.observe(decoding, 0, d-lp.apartNs)
	} else {
		lp.budget.observe(decoding, prompt, d)
		if prompt == 0 {
			lp.apartBudget.observe(decoding, 0, d)
		}
	}
	if prompt == 0 {
		return
	}
	added := float64(d)
	switch {
	case apart:
		added = float64(lp.apartNs)
	case decoding > 0:
		added -= lp.budget.decodeStep()
	}
	lp.promptArm.observe(apart, max(added, 0)/float64(prompt))
}
