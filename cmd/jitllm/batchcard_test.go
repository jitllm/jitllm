package main

import (
	"regexp"
	"strconv"
	"strings"
	"testing"
	"time"
)

// reBatchSteps is batchCmd's step count: the counter that says whether the
// sequences stepped together or one after another.
func reBatchSteps() *regexp.Regexp {
	return regexp.MustCompile(`\((\d+) steps, the prompt in chunks\)`)
}

// TestBatchStepsItsSessionsTogetherOnTheCard holds `jitllm batch` to what it
// is for: its sequences decode as one ragged step across them, on the card.
// The device forms a ragged step's per-row head only for a caller that states
// a step width (gpu.Config.StepRows, devTier.rowsHeld), and a card told none
// declines the step -- so the command is held to the step COUNT it prints,
// not to having run: seqs sequences of n tokens take about n steps together
// and seqs*n one at a time.
//
// VIOLATION SIGNATURE. Pass 0 for openDevices' step rows in batchCmd, as it
// did, and the command fails on the card with "the composed sample at N rows
// was not formed at placement ... a step composes nothing".
func TestBatchStepsItsSessionsTogetherOnTheCard(t *testing.T) {
	path := modelPath(t, "stories15M-q8_0.jlm")
	const seqs, n = 4, 8
	stdout, stderr, err := capture(t, func() error {
		return batchCmd([]string{"-devices", "gpu:0", "-batch", strconv.Itoa(seqs), "-n", strconv.Itoa(n),
			path, "The capital of France is"})
	})
	if err != nil && (strings.Contains(err.Error(), "opened none") || strings.Contains(err.Error(), "batch needs a device")) {
		t.Skipf("NO DEVICE: batch could not open -devices gpu:0 (%v) -- this gate proved nothing", err)
	}
	if err != nil {
		t.Fatalf("batch on the card: %v\n%s\n%s", err, stdout, stderr)
	}
	m := reBatchSteps().FindStringSubmatch(stdout)
	if m == nil {
		t.Fatalf("batch printed no step count:\n%s", stdout)
	}
	steps, cerr := strconv.Atoi(m[1])
	if cerr != nil || steps <= 0 {
		t.Fatalf("batch printed %q steps: %v", m[1], cerr)
	}
	// Half of one-at-a-time: the bound separates "the rows stepped together"
	// from "each sequence stepped alone" without pinning the admission's own
	// step count, which the prompt's chunks move.
	if steps*2 > seqs*n {
		t.Errorf("%d sequences of %d tokens took %d steps on the card: the rows did not step together (%d would be one at a time)",
			seqs, n, steps, seqs*n)
	}
	t.Logf("%d sequences of %d tokens in %d steps on the card", seqs, n, steps)
}

// TestSpeedStepsItsSessionsTogetherOnTheCard guards the second statement:
// `jitllm speed -sessions` decodes its sessions together (engine.Step, a
// ragged step across them) while every other arm of the command steps one
// session, so the width is stated for -sessions and withheld otherwise. The
// count that says the rows stepped together is TestBatchStepsItsSessions-
// TogetherOnTheCard's; what this holds is that the joint arm RAN -- on a card
// told no width it cannot, and the command dies.
//
// VIOLATION SIGNATURE. Pass 0 for openDevices' step rows in speedCmd, as it
// did, and this fails with "the composed sample at N rows was not formed at
// placement ... a step composes nothing".
func TestSpeedStepsItsSessionsTogetherOnTheCard(t *testing.T) {
	path := modelPath(t, "stories15M-q8_0.jlm")
	stdout, stderr, err := capture(t, func() error {
		return speedCmd(time.Now(), []string{"-devices", "gpu:0", "-p", "8", "-n", "4", "-r", "1", "-sessions", "2", path})
	})
	if err != nil && strings.Contains(err.Error(), "opened none") {
		t.Skipf("NO DEVICE: speed could not open -devices gpu:0 (%v) -- this gate proved nothing", err)
	}
	if err != nil {
		t.Fatalf("speed -sessions on the card: %v\n%s\n%s", err, stdout, stderr)
	}
	// Both arms report, so the output names the joint one; an arm that never
	// ran prints no rate for itself.
	for _, want := range []string{"one after another", "together"} {
		if !strings.Contains(stdout, want) {
			t.Errorf("speed -sessions printed no %q arm:\n%s", want, stdout)
		}
	}
}
