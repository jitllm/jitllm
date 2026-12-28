package backend

import (
	"strings"
	"testing"

	"github.com/jitllm/jitllm/composer/ir"
	"github.com/jitllm/jitllm/internal/testdevices"
)

// sharedProbe is a kernel of one workgroup of 64 declaring n words of
// workgroup memory, each thread writing its word and reading its
// neighbour's.
func sharedProbe(t *testing.T, n int) *ir.Kernel {
	t.Helper()
	b := ir.New("shared_probe", [3]int{64, 1, 1})
	out := b.Param("out", ir.U32)
	sh := b.Shared("s", ir.U32, n)
	i := b.TID()
	b.Store(sh, i, i, 0)
	b.Barrier()
	b.Store(out, i, b.Load(ir.U32, sh, b.Rem(ir.U32, b.Add(ir.U32, i, b.Const(ir.U32, 1)), b.Const(ir.U32, 64)), 0), 0)
	k, err := b.Done()
	if err != nil {
		t.Fatal(err)
	}
	return k
}

// TestAWorkgroupPastItsMemoryIsRefused compiles, on every device that
// states the workgroup memory one workgroup may declare, a kernel at that
// figure and one a word past it. The first compiles; the second is refused
// by name at compile, where a driver would otherwise build the pipeline
// and lose the device at its first dispatch (VK_ERROR_DEVICE_LOST on a
// V100 under Vulkan).
func TestAWorkgroupPastItsMemoryIsRefused(t *testing.T) {
	devs := OpenForTest()
	if len(devs) == 0 {
		testdevices.NoCard(t, "no GPU on this host")
	}
	checked := 0
	for _, d := range devs {
		defer d.Close()
		most := GroupShared(d)
		if most == 0 {
			t.Logf("%s states no workgroup memory a workgroup may declare", d.API())
			continue
		}
		t.Run(d.API(), func(t *testing.T) {
			k, err := d.Compile(sharedProbe(t, most/4))
			if err != nil {
				t.Fatalf("a kernel at the device's %d bytes: %v", most, err)
			}
			k.Close()
			if k, err := d.Compile(sharedProbe(t, most/4+1)); err == nil {
				k.Close()
				t.Fatalf("a kernel of %d bytes, past the device's %d, compiled", most+4, most)
			} else if !strings.Contains(err.Error(), "workgroup memory") && !strings.Contains(err.Error(), "threadgroup memory") {
				t.Fatalf("a kernel past the device's workgroup memory was refused for another reason: %v", err)
			}
		})
		checked++
	}
	if checked == 0 {
		t.Fatal("no device states its workgroup memory: the gate proved nothing")
	}
}
