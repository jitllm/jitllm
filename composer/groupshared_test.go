package composer_test

import (
	"math"
	"strings"
	"testing"

	"github.com/jitllm/jitllm/composer"
	"github.com/jitllm/jitllm/composer/ir"
	"github.com/jitllm/jitllm/graph"
)

// vulkanFloorShared is maxComputeSharedMemorySize on a device that reports the
// Vulkan specification's floor -- an integrated GPU. It is under the profile's
// own 32 KiB figure, so a form sized by the profile alone does not fit it.
const vulkanFloorShared = 16384

// sharedDeclared is the workgroup memory one workgroup of c declares: the
// arrays its lowered code names, four bytes a word.
func sharedDeclared(c composer.Code) int {
	n := 0
	if c.GPU == nil {
		return 0
	}
	for _, o := range c.GPU.Ops {
		if o.Kind == ir.OpShared {
			n += 4 * int(o.Imm)
		}
	}
	return n
}

// formAttention forms a decode step's attention for dev at head shape sh.
func formAttention(dev composer.Device, sh [3]int, keys int) ([]composer.Code, error) {
	b := graph.New()
	k, v := b.In("k", sh[1]*sh[2]), b.In("v", sh[1]*sh[2])
	n := b.KVAppend(k, v, 0)
	q := b.In("q", sh[0]*sh[2])
	b.Out(b.Attend(q, n, graph.Attrs{NHead: sh[0], NKVHead: sh[1], HeadDim: sh[2], Scale: 1 / math.Sqrt(float64(sh[2]))}))
	_, codes, err := composer.Default().Form(composer.Request{Graph: b.G, Step: composer.Step{Rows: 1, Page: 64, Keys: keys},
		Device: dev, History: composer.History{Keys: composer.Pool{ByDim: true}, Values: composer.Pool{Half: true}}})
	return codes, err
}

// TestAFormIsSizedByTheWorkgroupMemoryTheDeviceStates holds a decode step's
// forms to the bytes one workgroup of the device may declare, and runs the
// violation beside it in the same process: a device stating a unit's 96 KiB
// declares past what the floor device states.
//
// The gate counts, rather than concluding from a successful call: the
// violation arm must declare more than the floor device allows -- otherwise
// the profile's figure already fits every device and this proves nothing --
// and the stated arm must either fit or be refused naming the figure. A
// device stating a wide workgroup is formed as before, so the bound bites
// only where the device is small. A device stating no figure, and a unit's
// pool alone, is refused by name: a unit's pool bounds no single workgroup
// (Vulkan's maxComputeSharedMemorySize is 48 KiB on a V100, whose unit holds
// 96), so it is no stand-in for one.
func TestAFormIsSizedByTheWorkgroupMemoryTheDeviceStates(t *testing.T) {
	base := composer.Device{Kind: composer.DeviceGPU, Slots: 80 * 2048, Lanes: 32, Units: 80, ExactDiv: true, Regs: 32}
	unit, floor, wide := base, base, base
	unit.Shared = 96 << 10
	floor.GroupShared = vulkanFloorShared
	wide.GroupShared = 48 << 10
	roomy := base
	roomy.GroupShared = 96 << 10
	over, held, refused, formed, unstated := 0, 0, 0, 0, 0
	for _, sh := range [][3]int{{16, 8, 128}, {8, 2, 256}} {
		for _, d := range []composer.Device{base, unit} {
			_, err := formAttention(d, sh, 40960)
			if err == nil || !strings.Contains(err.Error(), "states none a workgroup may declare") {
				t.Errorf("%dq%dkv%dd: a device stating no workgroup's memory (a unit's %d bytes) formed, or was refused without naming it: %v",
					sh[0], sh[1], sh[2], d.Shared, err)
				continue
			}
			unstated++
		}
		loose, err := formAttention(roomy, sh, 40960)
		if err != nil {
			t.Fatalf("%dq%dkv%dd: a device stating 96 KiB a workgroup would not form: %v", sh[0], sh[1], sh[2], err)
		}
		most := 0
		for _, c := range loose {
			if n := sharedDeclared(c); n > most {
				most = n
			}
			if sharedDeclared(c) > vulkanFloorShared {
				over++
			}
		}
		t.Logf("%dq%dkv%dd: at 96 KiB, the widest workgroup declares %d bytes", sh[0], sh[1], sh[2], most)

		tight, err := formAttention(floor, sh, 40960)
		switch {
		case err != nil && strings.Contains(err.Error(), "workgroup memory"):
			refused++
			t.Logf("%dq%dkv%dd: at %d bytes a workgroup the form is refused by name: %v", sh[0], sh[1], sh[2], vulkanFloorShared, err)
		case err != nil:
			t.Fatalf("%dq%dkv%dd: at %d bytes a workgroup: %v", sh[0], sh[1], sh[2], vulkanFloorShared, err)
		default:
			for _, c := range tight {
				if n := sharedDeclared(c); n > vulkanFloorShared {
					t.Errorf("%dq%dkv%dd: %s declares %d bytes of workgroup memory, past the %d the device states",
						sh[0], sh[1], sh[2], c.Name, n, vulkanFloorShared)
				}
				held++
			}
		}

		if _, err := formAttention(wide, sh, 40960); err != nil {
			t.Errorf("%dq%dkv%dd: a device stating 48 KiB a workgroup would not form: %v", sh[0], sh[1], sh[2], err)
		} else {
			formed++
		}
	}
	if over == 0 {
		t.Fatalf("no form of a device stating 96 KiB declared more than %d bytes: the figure is not load-bearing and this gate proved nothing", vulkanFloorShared)
	}
	if held == 0 && refused == 0 {
		t.Fatal("the stated arm neither held a form nor refused one: this gate proved nothing")
	}
	if formed == 0 {
		t.Fatal("no form was made for a device stating a wide workgroup: this gate proved nothing")
	}
	if unstated == 0 {
		t.Fatal("no device stating no workgroup's memory was refused: this gate proved nothing")
	}
	t.Logf("%d refused stating none; %d form(s) declared past the floor at 96 KiB; %d held and %d refused at the floor; %d formed at 48 KiB", unstated, over, held, refused, formed)
}
