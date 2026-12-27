package gpu

import (
	"fmt"
	"math"
	"strconv"
	"testing"

	"github.com/jitllm/jitllm/backend"
	"github.com/jitllm/jitllm/backend/vulkan"
	"github.com/jitllm/jitllm/composer/ir"
	"github.com/jitllm/jitllm/engine/device"
	"github.com/jitllm/jitllm/format/jlm"
	"github.com/jitllm/jitllm/graph"
	"github.com/jitllm/jitllm/internal/testdevices"
)

// realDevices opens every device on this host -- CUDA, Vulkan and Metal --
// one at a time, named.
//
// backend.Open() is the wrong list here: it returns one Vulkan device, the
// discrete-first pick, which hides an integrated GPU. The selection rule must
// hold on every device that can run a block.
func realDevices(t *testing.T) []backend.Device {
	t.Helper()
	var out []backend.Device
	if n, err := backend.CUDACount(); err == nil && n > 0 {
		for i := 0; i < n; i++ {
			if !testdevices.Has(t, "cuda", i) {
				continue
			}
			if d, err := backend.OpenCUDAWith(i, backend.Opts{Admit: testdevices.Admit()}); err == nil {
				out = append(out, d)
			}
		}
	}
	infos, err := backend.VulkanDevicesWith(backend.Opts{Admit: testdevices.Admit()})
	if err != nil {
		t.Logf("no Vulkan here: %v", err)
	}
	for _, in := range infos {
		if !in.Compute || !testdevices.Has(t, "vulkan", in.Index) {
			continue
		}
		if in.Software {
			t.Logf("vulkan:%d is %s, a software rasteriser and not a card: left out", in.Index, in.Name)
			continue
		}
		d, err := backend.OpenVulkanWith(strconv.Itoa(in.Index), unpinned())
		if err != nil {
			t.Logf("vulkan:%d would not open: %v", in.Index, err)
			continue
		}
		out = append(out, d)
	}
	// Metal is a real device too: without it every gate below skipped on
	// Apple Silicon as "no GPU on this host".
	if d, err := backend.OpenMetalWith(backend.Opts{Admit: testdevices.Admit(), Enumerating: true}); err == nil {
		out = append(out, d)
	}
	return out
}

// unpinned opens a Vulkan device with the required-subgroup-size path off.
func unpinned() backend.Opts {
	return backend.Opts{Vulkan: vulkan.Config{Subgroup: "off"}, Admit: testdevices.Admit()}
}

// qkPlan is a block with the per-head q/k norm, the second kernel in the
// subgroup-width class: its graph normalises each head of q and k before the
// rotary.
func qkPlan() *device.LayerPlan {
	p := fakePlan()
	b := graph.NewBlock(0)
	qd, kv := p.NHead*p.HeadDim, p.NKVHead*p.HeadDim
	x := b.In("x", p.NEmbd)
	n := b.Norm(x, jlm.RoleAttnNorm, p.RMSEps)
	q, k, v := b.MatVec(n, jlm.RoleAttnQ, qd), b.MatVec(n, jlm.RoleAttnK, kv), b.MatVec(n, jlm.RoleAttnV, kv)
	q, k = b.HeadNorm(q, jlm.RoleAttnQNorm, p.HeadDim, p.RMSEps), b.HeadNorm(k, jlm.RoleAttnKNorm, p.HeadDim, p.RMSEps)
	ra := graph.Attrs{HeadDim: p.HeadDim, NRot: p.NRot, Base: p.RopeBase, Layout: graph.RopeNorm}
	q = b.Emit(graph.OpRope, []graph.ValueID{q}, []graph.Result{{Name: "q.rope", Width: qd}}, nil, ra, nil, nil)[0]
	k = b.Emit(graph.OpRope, []graph.ValueID{k}, []graph.Result{{Name: "k.rope", Width: kv}}, nil, ra, nil, nil)[0]
	hist := graph.StateRef{State: graph.StateKV, Version: b.KVAppend(k, v, 0)}
	att := b.AttendOf(q, hist, graph.Attrs{NHead: p.NHead, NKVHead: p.NKVHead, HeadDim: p.HeadDim,
		Scale: 1 / math.Sqrt(float64(p.HeadDim))})
	x = b.Add(x, b.MatVec(att, jlm.RoleAttnOut, p.NEmbd))
	b.Out(swiGLU(b, p, x))
	p.Graph = b.G
	return p
}

func qkWeights(p *device.LayerPlan) *device.LayerWeights {
	w := blockWeights(p)
	qn, kn := make([]float32, p.HeadDim), make([]float32, p.HeadDim)
	for i := range qn {
		qn[i], kn[i] = 1, 1
	}
	w.Vectors = append(w.Vectors, jlm.RoleVector{Role: jlm.RoleAttnQNorm, V: qn}, jlm.RoleVector{Role: jlm.RoleAttnKNorm, V: kn})
	return w
}

// TestSubgroupSelectionIsByGuarantee: on every device, which kernel was chosen
// is checked against what the device promises. It asserts the choice, not the
// answer: a device can compute a correct softmax from an undefined-behaviour
// kernel by luck. Stats.Lanes (which the paged softmaxes take) and the head norm's width
// must all follow from the promise.
func TestSubgroupSelectionIsByGuarantee(t *testing.T) {
	devs := realDevices(t)
	if len(devs) == 0 {
		testdevices.NoCard(t, "no GPU on this host")
	}
	for _, d := range devs {
		d := d
		t.Run(fmt.Sprintf("%s/%s", d.API(), d.Name()), func(t *testing.T) {
			defer d.Close()
			wide, why := backend.GuaranteedLanes(d, ir.SubgroupLanes)
			want := 1
			if wide {
				want = ir.SubgroupLanes
			}
			t.Logf("promise: %d lanes (%s)", want, why)

			g, err := New([]Slot{{Dev: d, Bytes: 1 << 40}},
				WithDeviceTune(TuneOff), WithSubgroup("off"))
			if err != nil {
				t.Fatalf("New: %v", err)
			}
			defer g.Close()
			one := g.devs[0]
			p := qkPlan()
			if !one.PrepLayer(0, p, qkWeights(p)) {
				t.Fatalf("PrepLayer declined: %s", one.LastErr)
			}

			if one.Lanes != want {
				t.Fatalf("device promises %d lanes and the tier settled on %d (%s)",
					want, one.Lanes, one.LanesWhy)
			}
			// The block must also run: the scalar arm's launch geometry
			// differs, and getting it wrong leaves heads uncomputed rather
			// than erroring.
			x := make([]float32, p.NEmbd)
			cs := make([]float32, p.NRot)
			if !one.Layers(0, 1, 0, 1, x, device.RopeTables{cs}, nil) {
				t.Fatalf("Layers: %s", one.LastErr)
			}
			t.Logf("chose %d-lane kernels, block ran", one.Lanes)
		})
	}
}

// TestSelectionFollowsTheGuaranteeWhenPinningIsOff is the same gate with the
// required-subgroup-size path disabled. With pinning every device promises
// 32 and the test above cannot fail; without it NVIDIA (32/32 by construction)
// keeps the warp kernels and an Intel integrated GPU (8..32) drops to the scalar twins,
// with the model running on both.
func TestSelectionFollowsTheGuaranteeWhenPinningIsOff(t *testing.T) {
	// The subgroup answer is baked into a device at open, so it is opened
	// unpinned rather than configured afterwards.
	infos, err := backend.VulkanDevicesWith(backend.Opts{Admit: testdevices.Admit()})
	if err != nil {
		t.Skipf("no Vulkan here: %v", err)
	}
	seen := map[int]int{}
	for _, in := range infos {
		if !in.Compute || !testdevices.Has(t, "vulkan", in.Index) {
			continue
		}
		if in.Software {
			t.Logf("vulkan:%d is %s, a software rasteriser and not a card: left out", in.Index, in.Name)
			continue
		}
		d, err := backend.OpenVulkanWith(strconv.Itoa(in.Index), unpinned())
		if err != nil {
			t.Logf("vulkan:%d would not open: %v", in.Index, err)
			continue
		}
		func() {
			defer d.Close()
			wide, why := backend.GuaranteedLanes(d, ir.SubgroupLanes)
			want := 1
			if wide {
				want = ir.SubgroupLanes
			}
			g, err := New([]Slot{{Dev: d, Bytes: 1 << 40}}, WithDeviceTune(TuneOff))
			if err != nil {
				t.Fatalf("New: %v", err)
			}
			defer g.Close()
			one := g.devs[0]
			p := qkPlan()
			if !one.PrepLayer(0, p, qkWeights(p)) {
				t.Fatalf("%s: PrepLayer declined: %s", d.Name(), one.LastErr)
			}
			if one.Lanes != want {
				t.Fatalf("%s: unpinned promise is %d lanes; tier=%d (%s)", d.Name(), want, one.Lanes, why)
			}
			x := make([]float32, p.NEmbd)
			cs := make([]float32, p.NRot)
			if !one.Layers(0, 1, 0, 1, x, device.RopeTables{cs}, nil) {
				t.Fatalf("%s: Layers: %s", d.Name(), one.LastErr)
			}
			seen[want]++
			t.Logf("%-45s unpinned -> %d lanes (%s)", d.Name(), want, why)
		}()
	}
	if len(seen) == 0 {
		t.Skip("no Vulkan device opened")
	}
	if seen[1] == 0 || seen[ir.SubgroupLanes] == 0 {
		t.Logf("NOTE: with pinning off this box produced %v; the gate needs one device of "+
			"each kind to distinguish a rule from a constant", seen)
	}
}
