package gpu

import (
	"fmt"
	"strconv"
	"strings"
	"testing"

	"github.com/jitllm/jitllm/backend"
	"github.com/jitllm/jitllm/backend/vulkan"
	"github.com/jitllm/jitllm/internal/testdevices"
	"github.com/jitllm/jitllm/sched"
)

// fakeHost stands three CUDA cards and a Vulkan list behind the backend
// constructors openEntries calls: the Vulkan list is the first two CUDA cards
// again (one physical device under two APIs), an integrated GPU, and a
// software rasteriser. It returns every device the spec opened, so a gate can
// check that nothing was opened twice or left open.
func fakeHost(t *testing.T) (*[]*fakeDev, *hostBackends) {
	t.Helper()
	var opened []*fakeDev
	cards := []string{card0, card1, "00112233445566778899aabbccddeeff"}
	b := realBackends()
	b.cudaCount = func() (int, error) { return len(cards), nil }
	b.openCUDA = func(ord int, _ backend.Opts) (backend.Device, error) {
		if ord < 0 || ord >= len(cards) {
			return nil, fmt.Errorf("fake: no CUDA device %d", ord)
		}
		d := &fakeDev{name: fmt.Sprintf("#%d %s (sm_70)", ord, model), api: "ptx", uuid: cards[ord],
			free: boxCardFree, total: boxCardTotal}
		opened = append(opened, d)
		return ordFake{d, ord}, nil
	}
	infos := []vulkan.Info{
		{Index: 0, Name: model, Compute: true},
		{Index: 1, Name: model, Compute: true},
		{Index: 2, Name: "Intel(R) Iris(R) Xe Graphics", Compute: true, Unified: true},
		{Index: 3, Name: "llvmpipe", Compute: true, Software: true},
	}
	vkUUID := []string{cards[0], cards[1], "aaaabbbbccccddddeeeeffff00001111", ""}
	b.vulkanDevices = func(backend.Opts) ([]vulkan.Info, error) { return infos, nil }
	b.openVulkan = func(sel string, _ backend.Opts) (backend.Device, error) {
		i := 0 // "" picks the first, as the backend picks its best
		if sel != "" {
			n, err := strconv.Atoi(sel)
			if err != nil || n < 0 || n >= len(infos) {
				return nil, fmt.Errorf("fake: no Vulkan device %q", sel)
			}
			i = n
		}
		d := &fakeDev{name: infos[i].Name, api: "spirv", uuid: vkUUID[i], free: boxCardFree, total: boxCardTotal}
		opened = append(opened, d)
		return ordFake{d, i}, nil
	}
	b.openMetal = func(backend.Opts) (backend.Device, error) { return nil, fmt.Errorf("fake: no Metal") }
	return &opened, &b
}

// withBackends opens the spec's devices through b instead of the backends.
func withBackends(b *hostBackends) Option { return func(o *openOpts) { o.back = b } }

// TestABareBackendNameIsEveryDeviceOfIt: `cuda` is every CUDA card, `vulkan`
// every Vulkan GPU, and a bare `gpu` every GPU after one card under two APIs
// is merged -- while `cuda:1` and `vulkan:2` each pin exactly one. The count
// is what is asserted: with a bare name resolving to one device, `cuda` opens one card of three and fails here. (`gpu:N` indexes
// backend.Open's list, which this fake host does not stand behind.)
func TestABareBackendNameIsEveryDeviceOfIt(t *testing.T) {
	cases := []struct {
		spec  string
		want  int
		names []string // the placement names, or nil to skip the check
	}{
		{"cuda", 3, []string{"", "", ""}},
		{"cuda:1", 1, []string{"cuda:1"}},
		{"cuda=3G", 3, nil},
		{"vulkan", 3, nil}, // the software rasteriser is left out
		{"vulkan:2", 1, []string{"vulkan:2"}},
		{"gpu", 4, nil}, // three CUDA cards and the iGPU; the Vulkan twins merge
		{"all", 4, nil},
		{"cuda:0,vulkan:2", 2, []string{"cuda:0", "vulkan:2"}},
	}
	for _, tc := range cases {
		t.Run(tc.spec, func(t *testing.T) {
			opened, b := fakeHost(t)
			es, err := ParseDevices(tc.spec)
			if err != nil {
				t.Fatal(err)
			}
			o := openOpts{spec: tc.spec, kb: knobs{tune: TuneOff}, back: b}
			devs, asks, names, _, err := openEntries(es, o)
			if err != nil {
				t.Fatal(err)
			}
			if len(devs) != tc.want {
				t.Fatalf("-devices %s resolved to %d device(s), want %d: %v", tc.spec, len(devs), tc.want, labels(devs))
			}
			if tc.names != nil {
				for i, n := range tc.names {
					if names[i] != n {
						t.Fatalf("-devices %s: device %d is named %q, want %q (names %q)", tc.spec, i, names[i], n, names)
					}
				}
			}
			if tc.spec == "cuda=3G" {
				for i, a := range asks {
					if a != sched.Bytes(3<<30) {
						t.Fatalf("cuda=3G gave device %d a budget of %v, want 3 GiB on every card", i, a)
					}
				}
			}
			if err := noDuplicates(devs, tc.spec); err != nil {
				t.Fatal(err)
			}
			// What the spec did not keep is closed, and what it kept is not.
			kept := map[*fakeDev]bool{}
			for _, d := range devs {
				kept[d.(ordFake).fakeDev] = true
			}
			for _, d := range *opened {
				if kept[d] != (d.closed == 0) {
					t.Fatalf("-devices %s: %s [%s] kept=%v closed %d time(s)", tc.spec, d.name, d.api, kept[d], d.closed)
				}
			}
		})
	}
}

// TestAPlacementNamesTheCardDevicesNamed: the one card a bare `cuda` opens is
// the device a placement naming cuda, CUDA, ptx or cuda:0 finds, as is the
// card `cuda:0` opens; `vulkan:1`'s is found as vulkan:1 and spirv:1. A name
// -devices gave no device is refused.
func TestAPlacementNamesTheCardDevicesNamed(t *testing.T) {
	for _, tc := range []struct {
		spec  string
		names []string
	}{
		{"cuda", []string{"cuda", "CUDA", "ptx", "cuda:0", "PTX:0"}},
		{"cuda:0", []string{"cuda", "cuda:0", "ptx:0"}},
		{"vulkan:1", []string{"vulkan:1", "spirv:1"}},
	} {
		t.Run(tc.spec, func(t *testing.T) {
			_, b := fakeHost(t)
			b.cudaCount = func() (int, error) { return 1, nil }
			g, err := OpenWith(WithAdmit(testdevices.Admit()), WithDevices(tc.spec), WithHostBudget(boxHost), WithDeviceTune(TuneOff), withBackends(b))
			if err != nil {
				t.Fatalf("-devices %s: %v", tc.spec, err)
			}
			defer g.Close()
			if len(g.devs) != 1 {
				t.Fatalf("-devices %s opened %d devices on a host of one CUDA card, want 1", tc.spec, len(g.devs))
			}
			for _, n := range tc.names {
				d, err := g.device(n)
				switch {
				case err != nil:
					t.Fatalf("-devices %s: a placement naming %q: %v", tc.spec, n, err)
				case d != g.devs[0]:
					t.Fatalf("-devices %s: a placement naming %q found %q, not the device opened", tc.spec, n, d.name)
				}
			}
			if _, err := g.device("cuda:1"); err == nil {
				t.Fatalf("-devices %s: a placement naming cuda:1 found a device", tc.spec)
			}
			t.Logf("-devices %s: %q found as %q", tc.spec, g.devs[0].name, tc.names)
		})
	}
}

// ordFake is a fake with the ordinal a real CUDA or Vulkan device reports,
// which is what tells two cards of one name apart (noDuplicates).
type ordFake struct {
	*fakeDev
	ord int
}

func (d ordFake) Ordinal() int { return d.ord }

func labels(devs []backend.Device) []string {
	out := make([]string, len(devs))
	for i, d := range devs {
		out[i] = d.Name() + " [" + d.API() + "]"
	}
	return out
}

// TestHardwareIsOneKeyPerPhysicalDevice: whatever spec opened a device, its
// Hardware key is the physical device's, so a caller keying on it (the
// server's device gates) sees `cuda` and `cuda:1` share card 1 and nothing
// else, and card 1 reached through Vulkan as the same card. A device with no
// identity falls back to its backend and ordinal, which still tells it apart.
func TestHardwareIsOneKeyPerPhysicalDevice(t *testing.T) {
	keys := func(spec string) []Hardware {
		t.Helper()
		_, b := fakeHost(t)
		g, err := OpenWith(WithAdmit(testdevices.Admit()), WithDevices(spec), WithHostBudget(boxHost), WithDeviceTune(TuneOff), withBackends(b))
		if err != nil {
			t.Fatalf("-devices %s: %v", spec, err)
		}
		defer g.Close()
		return g.Hardware()
	}
	every := keys("cuda")
	one := keys("cuda:1")
	vk := keys("vulkan:1")
	igpu := keys("vulkan:2")
	soft := keys("vulkan:3")
	t.Logf("cuda %v | cuda:1 %v | vulkan:1 %v | vulkan:2 %v | vulkan:3 %v", every, one, vk, igpu, soft)

	if len(every) != 3 || len(one) != 1 {
		t.Fatalf("cuda opened %d device(s) and cuda:1 %d; want 3 and 1", len(every), len(one))
	}
	seen := map[string]bool{}
	for _, h := range every {
		if seen[h.Key] {
			t.Fatalf("two of cuda's three cards share key %q: %v", h.Key, every)
		}
		seen[h.Key] = true
	}
	if !seen[one[0].Key] {
		t.Fatalf("cuda:1's key %q is none of cuda's %v: two specs reaching card 1 would not "+
			"share its gate", one[0].Key, every)
	}
	if one[0].Key != "uuid:"+card1 || one[0].Ref != "cuda:1" || one[0].Name != "cuda:1" {
		t.Fatalf("cuda:1 is %+v, want key uuid:%s, ref cuda:1, name cuda:1", one[0], card1)
	}
	if vk[0].Key != one[0].Key || vk[0].Ref != "vulkan:1" {
		t.Fatalf("card 1 under Vulkan is %+v, and under CUDA %+v: one card is one key", vk[0], one[0])
	}
	if seen[igpu[0].Key] {
		t.Fatalf("the integrated GPU's key %q is one of the CUDA cards'", igpu[0].Key)
	}
	if soft[0].Key != "vulkan:3" {
		t.Fatalf("a device with no identity has key %q, want its backend and ordinal vulkan:3", soft[0].Key)
	}
}

// TestAutoOffersEveryCardOfItsBackend: auto keeps the device it measured best
// and adds every other card of that backend, so a model that does not fit
// one card is placed on the next instead of paging through the first. It
// adds no card of another backend (a card CUDA_VISIBLE_DEVICES hid is still
// in Vulkan's list), no device whose memory is the host's, and opens no card
// twice; every candidate it does not keep is closed.
func TestAutoOffersEveryCardOfItsBackend(t *testing.T) {
	cases := []struct {
		name  string
		host  func(b *hostBackends)
		want  []string
		apiOf string
	}{
		{"cuda", func(b *hostBackends) {}, []string{"#0 ", "#1 ", "#2 "}, "ptx"},
		{"vulkan", func(b *hostBackends) {
			b.cudaCount = func() (int, error) { return 0, fmt.Errorf("fake: no CUDA driver") }
			b.openCUDA = func(int, backend.Opts) (backend.Device, error) { return nil, fmt.Errorf("fake: no CUDA driver") }
		}, []string{model, model}, "spirv"},
		{"unified", func(b *hostBackends) {
			b.cudaCount = func() (int, error) { return 0, fmt.Errorf("fake: no CUDA driver") }
			b.openCUDA = func(int, backend.Opts) (backend.Device, error) { return nil, fmt.Errorf("fake: no CUDA driver") }
			open := b.openVulkan
			b.openVulkan = func(string, backend.Opts) (backend.Device, error) { return open("2", backend.Opts{}) }
		}, []string{"Intel(R) Iris(R) Xe Graphics"}, "spirv"},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			opened, b := fakeHost(t)
			vk := b.openVulkan
			b.openVulkan = func(sel string, o backend.Opts) (backend.Device, error) {
				d, err := vk(sel, o)
				if err == nil && d.Name() == "Intel(R) Iris(R) Xe Graphics" {
					d.(ordFake).unified = true
				}
				return d, err
			}
			tc.host(b)
			b.openEach = func(o backend.Opts) ([]backend.Device, []error) {
				var out []backend.Device
				if d, err := b.openCUDA(0, o); err == nil {
					out = append(out, d)
				}
				if d, err := b.openVulkan("", o); err == nil {
					out = append(out, d)
				}
				return out, nil
			}
			es, err := ParseDevices("auto")
			if err != nil {
				t.Fatal(err)
			}
			devs, _, _, _, err := openEntries(es, openOpts{spec: "auto", kb: knobs{tune: TuneOff}, back: b})
			if err != nil {
				t.Fatal(err)
			}
			t.Logf("auto resolved to %v", labels(devs))
			if len(devs) != len(tc.want) {
				t.Fatalf("auto resolved to %d device(s), want %d: %v", len(devs), len(tc.want), labels(devs))
			}
			for i, d := range devs {
				if d.API() != tc.apiOf || !strings.HasPrefix(d.Name(), tc.want[i]) || unified(d) && len(devs) > 1 {
					t.Fatalf("auto's device %d is %s [%s], want %q [%s]: %v", i, d.Name(), d.API(), tc.want[i], tc.apiOf, labels(devs))
				}
			}
			if err := noDuplicates(devs, "auto"); err != nil {
				t.Fatal(err)
			}
			kept := map[*fakeDev]bool{}
			for _, d := range devs {
				kept[d.(ordFake).fakeDev] = true
			}
			for _, d := range *opened {
				if kept[d] != (d.closed == 0) || d.closed > 1 {
					t.Fatalf("auto: %s [%s] kept=%v closed %d time(s)", d.name, d.api, kept[d], d.closed)
				}
			}
		})
	}
}

// TestAPlacementNamesADeviceAutoOpened: a device opened by a bare backend or
// by auto has no name of its -devices entry, and a placement still names it
// by its backend and ordinal: a tier opened by `cuda` over three cards finds
// cuda:0, cuda:1 and cuda:2, and one opened by `auto` finds every card auto
// kept, by the name -devices cuda:N would have given it. A name no device
// has is still refused, and the refusal lists the names there are.
//
// VIOLATION SIGNATURE. Resolving by the -devices entry's name alone refuses
// every one: `tier: no device named "cuda:0" is attached (named devices: [])`.
func TestAPlacementNamesADeviceAutoOpened(t *testing.T) {
	for _, spec := range []string{"cuda", "auto"} {
		t.Run(spec, func(t *testing.T) {
			_, b := fakeHost(t)
			b.openEach = func(o backend.Opts) ([]backend.Device, []error) {
				d, err := b.openCUDA(0, o)
				if err != nil {
					return nil, []error{err}
				}
				return []backend.Device{d}, nil
			}
			g, err := OpenWith(WithAdmit(testdevices.Admit()), WithDevices(spec), WithHostBudget(boxHost), WithDeviceTune(TuneOff), withBackends(b))
			if err != nil {
				t.Fatalf("-devices %s: %v", spec, err)
			}
			defer g.Close()
			if len(g.devs) < 2 {
				t.Fatalf("-devices %s opened %d device(s); the gate needs several to tell them apart", spec, len(g.devs))
			}
			for i, d := range g.devs {
				want := "cuda:" + strconv.Itoa(ordinalOf(d.dev))
				got, err := g.device(want)
				if err != nil {
					t.Fatalf("device %d of -devices %s: %v", i, spec, err)
				}
				if got != d {
					t.Fatalf("%s resolved to device %d of -devices %s, want %d", want, got.ord, spec, i)
				}
			}
			_, err = g.device("cuda:7")
			if err == nil || !strings.Contains(err.Error(), "cuda:0") {
				t.Fatalf("cuda:7 on -devices %s: %v, want a refusal listing the devices there are", spec, err)
			}
			t.Logf("-devices %s: %d devices named by backend and ordinal; cuda:7 refused: %v", spec, len(g.devs), err)
		})
	}
}
