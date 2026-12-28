package composer_test

import (
	"slices"
	"testing"

	"github.com/jitllm/jitllm/composer"
	"github.com/jitllm/jitllm/format/jlm"
)

// TestDecodeSplitFollowsTheDevice forms a Llama-3.1-8B block's decode on a
// V100's statement and on a card of a fifth its resident threads: q, k and
// v, split into different segments, take one workgroup width and run as one
// launch on both; the projections' workgroups follow the device's resident
// threads (Split.Fill), so the smaller card's are narrower.
func TestDecodeSplitFollowsTheDevice(t *testing.T) {
	formats := map[jlm.Role]jlm.Type{}
	for _, r := range []jlm.Role{jlm.RoleAttnQ, jlm.RoleAttnK, jlm.RoleAttnV, jlm.RoleAttnOut, jlm.RoleFFNGate, jlm.RoleFFNUp} {
		formats[r] = jlm.TypeQ4S
	}
	formats[jlm.RoleFFNDown] = jlm.TypeQ6S
	formats[jlm.RoleAttnNorm], formats[jlm.RoleFFNNorm] = jlm.TypeF32, jlm.TypeF32
	type launch struct{ groups, group int }
	// pair is the gate/up pair's launch: two sums of one activation formed
	// as one kernel (ContractPairs), one a block, and the launch the third
	// arm below is read on.
	var pair launch
	form := func(d composer.Device) []launch {
		t.Helper()
		_, codes, err := composer.Default().Form(composer.Request{Graph: blockOf(4096, 32, 8, 128, 14336), Formats: formats,
			Step: composer.Step{Rows: 1, Page: 64, Keys: 1024, ActWindow: 32, Seqs: 1}, Device: d,
			History: composer.History{Keys: composer.Pool{ByDim: true}, Values: composer.Pool{Half: true}}})
		if err != nil {
			t.Fatal(err)
		}
		var out []launch
		pair = launch{}
		for _, c := range codes {
			if !slices.Contains(c.Passes, "split") {
				continue
			}
			out = append(out, launch{c.Groups, c.GPU.Group[0]})
			if slices.Contains(c.Passes, "contractpairs") {
				pair = launch{c.Groups, c.GPU.Group[0]}
			}
		}
		return out
	}
	v100 := composer.Device{Kind: composer.DeviceGPU, Slots: 80 * 2048, Lanes: 32, Units: 80, ExactDiv: true, Regs: 32, Shared: 96 << 10, GroupShared: 96 << 10}
	small := v100
	small.Slots, small.Units = 20*1536, 20
	// q's 4096 rows in 16 segments, k's and v's 1024 each in 32, at 512
	// threads: 128 + 32 + 32 workgroups.
	want := []launch{{256, 512}, {128, 512}, {448, 256}, {128, 896}}
	big, little := form(v100), form(small)
	if !slices.Equal(big, want) {
		t.Fatalf("V100: projections launch %v, want %v", big, want)
	}
	if len(little) != len(big) {
		t.Fatalf("small card: %d split launches, V100 %d", len(little), len(big))
	}
	for i := range big {
		if little[i].group*little[i].groups > big[i].group*big[i].groups {
			t.Fatalf("launch %d runs %v on the small card, %v on the V100: not the device's", i, little[i], big[i])
		}
	}
	if slices.Equal(little, big) {
		t.Fatalf("both cards launch %v: the split does not follow the device", big)
	}
	t.Logf("V100 %v, small card %v", big, little)

	// The third arm is the Metal shape: an M4's 10 GPU cores. Metal states
	// no resident threads at all (mtlDev.Slots is 0 -- it states the cores
	// and not their threads), so the tier resolves the count from the
	// card's own profile, else its multiprocessors times the threads
	// archs.json states one holds, 10 x 1024 for the apple family
	// (devTier.residentThreads). Neither arm above reads that path: the
	// "small card" arm's Slots is literally 20*1536, which is exactly
	// noProfileSlots, the constant a device stating none falls back to -- so
	// the two are numerically one arm and the fallback has never been
	// compared against anything.
	//
	// The launch read here is the gate/up pair's, a split of the contract
	// kinds with no Fill: the arms above leave it at one launch for every
	// device, 16x apart in resident threads, because that split's segments
	// were sized from a constant rather than from the card in front of it.
	const appleUnitThreads = 1024
	apple := v100
	apple.Slots, apple.Units = 10*appleUnitThreads, 10
	core10 := form(apple)
	applePair := pair
	form(v100)
	bigPair := pair
	t.Logf("gate/up pair: %v on 10 cores' %d threads, %v on the V100's %d; the 10-core card's split launches %v",
		applePair, apple.Slots, bigPair, v100.Slots, core10)
	if applePair == (launch{}) || bigPair == (launch{}) {
		t.Fatalf("no gate/up pair was split: 10 cores %v, V100 %v", applePair, bigPair)
	}
	if applePair == bigPair {
		t.Fatalf("the gate/up pair launches %v on a card of %d resident threads and on one of %d: its segments are sized from a constant, not from the device",
			applePair, apple.Slots, v100.Slots)
	}
	if applePair.groups*applePair.group > bigPair.groups*bigPair.group {
		t.Fatalf("the gate/up pair runs %v on 10 cores' %d threads and %v on %d: not the device's",
			applePair, apple.Slots, bigPair, v100.Slots)
	}
}
