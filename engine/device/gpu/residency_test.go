package gpu

import (
	"testing"

	"github.com/jitllm/jitllm/backend"
	"github.com/jitllm/jitllm/composer"
	"github.com/jitllm/jitllm/engine/cost"
	"github.com/jitllm/jitllm/engine/tune"
	"github.com/jitllm/jitllm/internal/testdevices"
	"github.com/jitllm/jitllm/internal/testmodels"
)

// coreDev is a card whose runtime reports no residency, as Metal's does not
// and as a Vulkan driver without a core-count extension does not: it states
// its cores and its architecture, and nothing else about the threads they
// hold.
type coreDev struct {
	fakeDev
	slots, cores int
	arch         string
}

func (d *coreDev) Slots() int           { return d.slots }
func (d *coreDev) Multiprocessors() int { return d.cores }
func (d *coreDev) Arch() string         { return d.arch }

// TestTheTierResolvesAResidencyNoRuntimeReports holds the count the
// composer sizes a split's segments and a launch's wave against
// (composer.Device.Slots) to the device in front of it where its runtime
// reports none: the card's own profile first -- the probe measured the
// residency on a device that states none -- then its multiprocessors times
// the threads archs.json documents one holding. A 0 handed to the composer
// is what the split, the flash split, the prologue's wave, the lowering's
// residency and Siblings' join each read as "ask the device nothing", and
// the split then sizes from a constant that is one card's own count
// (noProfileSlots, an RTX 3050 Ti's).
func TestTheTierResolvesAResidencyNoRuntimeReports(t *testing.T) {
	tier := func(d backend.Device, p func(backend.Device) (cost.Profile, bool)) *devTier {
		return &devTier{devShared: &devShared{Config: &Config{Profile: p}, dev: d}}
	}
	measured := func(slots int) func(backend.Device) (cost.Profile, bool) {
		return func(backend.Device) (cost.Profile, bool) {
			return cost.Profile{Source: "probe", Device: cost.Device{Device: composer.Device{Slots: slots}}}, true
		}
	}
	// An Apple GPU: 10 cores, and archs.json's msl entry states one
	// maximal threadgroup a core.
	apple := &coreDev{fakeDev: fakeDev{api: "msl"}, cores: 10, arch: "apple"}
	// A card whose runtime does report its residency: neither the profile
	// nor the architecture is asked at all.
	v100 := &coreDev{fakeDev: fakeDev{api: "ptx"}, slots: 80 * 2048, cores: 80, arch: "sm_70"}

	for _, c := range []struct {
		name string
		d    backend.Device
		p    func(backend.Device) (cost.Profile, bool)
		want int
	}{
		{"the card's measured profile", apple, measured(81920), 81920},
		{"its cores times its architecture's threads", apple, nil, 10 * 1024},
		{"a profile that measured nothing", apple, measured(0), 10 * 1024},
		{"an architecture nothing describes", &coreDev{fakeDev: fakeDev{api: "msl"}, cores: 10}, nil, 0},
		{"a card stating no cores either", &coreDev{fakeDev: fakeDev{api: "msl"}, arch: "apple"}, nil, 0},
		{"a runtime that reports its own", v100, measured(1), 80 * 2048},
		{"an 80-unit sm_70 reporting none", &coreDev{fakeDev: fakeDev{api: "ptx"}, cores: 80, arch: "sm_70"}, nil, 80 * 2048},
	} {
		t.Run(c.name, func(t *testing.T) {
			if got := tier(c.d, c.p).residentThreads(); got != c.want {
				t.Fatalf("the composer is told the card holds %d threads resident, want %d", got, c.want)
			}
		})
	}

	// And the answer reaches the composer, which is the whole point: 0
	// slots is what every pass above reads as "ask the device nothing".
	if got := tier(apple, nil).statedDevice(32).Slots; got != 10*1024 {
		t.Fatalf("statedDevice gives the composer %d slots for a 10-core card whose architecture states 1024 a core", got)
	}
}

// TestEveryCardStatesItsResidency holds the claim that lets the composer keep
// a default for forming without a profile (composer's noProfileSlots): every
// card the tier opens that states its cores states a resident-thread count
// too, through the profile source a served tier is given (the tune store's
// Card), so no served form is sized against the default. The violation is a
// card whose runtime, profile and architecture state none, and it must
// resolve to 0.
//
// A card stating no cores at all is the claim's one exception, and the gate
// names it rather than passing over it: a paravirtual device, or a Vulkan
// driver carrying no core-count extension, has nothing for the architecture's
// threads a core to multiply, and the composer's default is what it gets
// (RULE 11e names that default's source). A host whose every device is one of
// those proves the claim on nothing, which is a missing card and not a pass.
func TestEveryCardStatesItsResidency(t *testing.T) {
	devs := backend.OpenWith(backend.Opts{Admit: testdevices.Admit()})
	if len(devs) == 0 {
		testdevices.NoCard(t, "no GPU backend on this host: the gate runs on one")
	}
	stated := 0
	for _, d := range devs {
		defer d.Close()
		tier := &devTier{devShared: &devShared{Config: &Config{Profile: (*tune.Store)(nil).Card}, dev: d}}
		// What each card stated, on every run and whether it passes or not.
		// Reading this back from a red lane took a bisect of the gate's own
		// history and a run on a second machine, because a count alone does
		// not say which of the three sources answered.
		l := backend.LimitsOf(d)
		t.Logf("%s (%s) arch=%q units=%d slots=%d lanes=%d groupThreads=%d unitThreads=%d -> %d resident threads",
			d.Name(), d.API(), l.Arch, l.Units, d.Slots(), l.Lanes, l.GroupThreads, l.UnitThreads, tier.residentThreads())
		switch got := tier.residentThreads(); {
		case got > 0:
			stated++
			// A positive count is not the claim. Where the architecture is
			// unnamed the profile still derives one, from the lane width
			// rather than the threads a core holds: an M4 reads 320 that
			// way against the 10240 its family documents, a 32-fold
			// difference in what the composer is told and one a
			// greater-than-zero test cannot see. So a card that states
			// cores must name an architecture archs.json describes.
			a, ok := d.(backend.Architected)
			if !ok || units(d) == 0 {
				break
			}
			if _, err := backend.ArchOf(d.API(), a.Arch()); err != nil {
				t.Errorf("%s (%s) states %d cores and is told it holds %d resident threads, but names no architecture: %v -- the count is a fallback, not the card's",
					d.Name(), d.API(), units(d), got, err)
			}
		case units(d) == 0:
			t.Logf("%s (%s) states no cores, so the composer sizes its splits against its default", d.Name(), d.API())
		default:
			t.Errorf("%s (%s) states %d cores and is told it holds %d resident threads: the composer would size its splits against its default", d.Name(), d.API(), units(d), got)
		}
	}
	bare := &devTier{devShared: &devShared{Config: &Config{}, dev: &coreDev{fakeDev: fakeDev{api: "msl"}}}}
	if got := bare.residentThreads(); got != 0 {
		t.Fatalf("a card stating nothing resolved %d resident threads: the gate cannot see a card that states none", got)
	}
	// Last, so the violation above runs on a host of paravirtual cards too.
	if stated == 0 {
		testmodels.Missing(t, "no device here states its cores, so none of them can state its residency")
	}
}
