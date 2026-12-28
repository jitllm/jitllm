package composer_test

import (
	"slices"
	"testing"

	"github.com/jitllm/jitllm/composer"
	"github.com/jitllm/jitllm/engine/cost"
	"github.com/jitllm/jitllm/format/jlm"
)

// TestPrologueAdmitsWhatALaunchCosts forms Llama-3.1-8B's and
// Llama-3.2-1B's decode blocks on the V100's probe row: the 8B's down
// projection runs its activation apart, every one of its workgroups
// recomputing 14336 products costing more than the launch it saves; its o
// projection, and the 1B's down, take theirs in. A device that measured no
// launch takes every prologue.
func TestPrologueAdmitsWhatALaunchCosts(t *testing.T) {
	// What a V100's driver states of it -- its compute capability, its
	// multiprocessors, the threads they hold resident and its memory clock
	// over its bus -- is what pairs it with the table's measurement of that
	// hardware (cost.Row). Its name is not asked for, and would pair a
	// different part of the same name with this row.
	p := cost.Of(cost.Stated{API: "ptx", Arch: "sm_70", Kind: composer.DeviceGPU, GroupShared: 48 << 10,
		Units: 80, Slots: 80 * 2048, Lanes: 32, Partitions: 4, ClockHz: 1.53e9,
		MemClockHz: 877e6, MemBusBits: 4096})
	if p.Source != "probe" {
		t.Fatalf("the V100 is priced from %q, and this gate needs the measured row: a derivation states no launch", p.Source)
	}
	v100 := composer.Device{Kind: composer.DeviceGPU, GroupShared: 48 << 10, Slots: 80 * 2048, Lanes: 32, Units: 80, ExactDiv: true, Regs: 32, Launch: p.Device.LaunchWords()}
	formats := map[jlm.Role]jlm.Type{}
	for _, r := range []jlm.Role{jlm.RoleAttnQ, jlm.RoleAttnK, jlm.RoleAttnV, jlm.RoleAttnOut, jlm.RoleFFNGate, jlm.RoleFFNUp} {
		formats[r] = jlm.TypeQ4S
	}
	formats[jlm.RoleFFNDown] = jlm.TypeQ6S
	formats[jlm.RoleAttnNorm], formats[jlm.RoleFFNNorm] = jlm.TypeF32, jlm.TypeF32
	inside := func(d composer.Device, embd, heads, kv, dim, ffn int, role jlm.Role) bool {
		t.Helper()
		_, codes, err := composer.Default().Form(composer.Request{Graph: blockOf(embd, heads, kv, dim, ffn), Formats: formats,
			Step: composer.Step{Rows: 1, Page: 64, Keys: 1024, ActWindow: 32, Seqs: 1}, Device: d,
			History: composer.History{Keys: composer.Pool{ByDim: true}, Values: composer.Pool{Half: true}}})
		if err != nil {
			t.Fatal(err)
		}
		for _, c := range codes {
			for _, b := range c.Binds {
				if b.Operand.Kind == composer.OperandWeight && b.Operand.Role == role {
					return slices.Contains(c.Passes, "prologue")
				}
			}
		}
		t.Fatalf("no kernel reads %v", role)
		return false
	}
	free := v100
	free.Launch = 0
	for _, c := range []struct {
		name                      string
		embd, heads, kv, dim, ffn int
		role                      jlm.Role
		want                      bool
	}{
		{"8B down", 4096, 32, 8, 128, 14336, jlm.RoleFFNDown, false},
		{"8B o", 4096, 32, 8, 128, 14336, jlm.RoleAttnOut, true},
		{"1B down", 2048, 32, 8, 64, 8192, jlm.RoleFFNDown, true},
	} {
		if got := inside(v100, c.embd, c.heads, c.kv, c.dim, c.ffn, c.role); got != c.want {
			t.Errorf("%s on the V100 (%d words a launch): prologue %v, want %v", c.name, v100.Launch, got, c.want)
		}
		if !inside(free, c.embd, c.heads, c.kv, c.dim, c.ffn, c.role) {
			t.Errorf("%s with no launch measured: no prologue", c.name)
		}
	}
}
