package tune

import (
	"encoding/json"
	"fmt"
	"io"
	"math"
	"reflect"
	"runtime"
	"strconv"
	"sync"
	"sync/atomic"

	"github.com/jitllm/jitllm/backend"
	"github.com/jitllm/jitllm/composer"
	"github.com/jitllm/jitllm/engine/cost"
	"github.com/jitllm/jitllm/engine/device/cpu"
	"github.com/jitllm/jitllm/engine/probe"
	"github.com/jitllm/jitllm/sched"
)

// Store is a machine's measurements: its Entries, and how it measures a
// device it holds no profile of. A device is measured once (Measure), by the
// probe scripts/genhardware runs, and its profile is what the estimator
// prices it with from then on (Host, Card), ahead of the hardware table's
// row of its model; a device the store holds none of is priced from the
// table. A nil *Store keeps nothing and measures nothing: every profile is
// the table's. A Store is safe for concurrent use, and one serves every
// model and tier of a process.
type Store struct {
	e       Entries
	where   string
	measure bool
	log     io.Writer
	host    func(*cpu.Target) (cost.Device, error)
	card    func(backend.Device) (cost.Device, error)
	rate    func(backend.Device) (float64, error)
	name    func() (string, error)
	// mu holds one measurement at a time: the host's probe never runs
	// beside the cards', whose launches it would slow.
	mu     sync.Mutex
	probes atomic.Int64
	// hostOnly is WithHostOnly's.
	hostOnly bool
	// unnamed is the measurement of a host that names no model: it has no
	// key a later start could read it by, so the process keeps it.
	unnamed atomic.Pointer[cost.Profile]
}

// Exclusive is Entries other processes share, whose measurements take
// turns across them: Exclusive holds the others' off until the function it
// returns is called. A Store measures under it, so two processes starting
// on one machine do not measure it at once, each slowing the other's
// probes, and the second reads what the first measured.
type Exclusive interface {
	Exclusive() (func(), error)
}

// Option configures a Store.
type Option func(*Store)

// WithMeasure sets whether the store measures a device it holds no profile
// of (Measure); off, it reads what it holds and measures nothing. On by
// default.
func WithMeasure(on bool) Option { return func(s *Store) { s.measure = on } }

// WithHostOnly measures only a host CPU the hardware table holds no row of,
// which nothing else prices. A card is priced from its row or the derivation
// of what it states (Card), and no load waits for a card's probe.
func WithHostOnly() Option { return func(s *Store) { s.hostOnly = true } }

// WithLog is where the store says it is measuring the machine, a line
// before each measurement; nil (the default) says nothing.
func WithLog(w io.Writer) Option { return func(s *Store) { s.log = w } }

// WithProbes measures the host with host and a card with card in place of
// the probes: a gate's measurements, counted and fixed.
func WithProbes(host func(*cpu.Target) (cost.Device, error), card func(backend.Device) (cost.Device, error)) Option {
	return func(s *Store) { s.host, s.card = host, card }
}

// WithReadRate measures the rate a card's memory serves with rate in place
// of the probe's read: a gate's measurement, counted and fixed.
func WithReadRate(rate func(backend.Device) (float64, error)) Option {
	return func(s *Store) { s.rate = rate }
}

// WithHostName names the host's CPU model with name in place of the
// operating system's answer: a gate's other machine.
func WithHostName(name func() (string, error)) Option { return func(s *Store) { s.name = name } }

// Open is the store kept in directory dir (OpenFile).
func Open(dir string, opts ...Option) (*Store, error) {
	f, err := OpenFile(dir)
	if err != nil {
		return nil, err
	}
	return New(f, opts...), nil
}

// New is the store over entries e.
func New(e Entries, opts ...Option) *Store {
	s := &Store{e: e, where: "memory", measure: true, host: probe.HostOn, card: probe.GPU, rate: readRate, name: probe.HostName}
	if f, ok := e.(*File); ok {
		s.where = f.Path()
	}
	for _, o := range opts {
		o(s)
	}
	return s
}

// Entries is what the store keeps, for a tuner's answers; nil for a nil
// store.
func (s *Store) Entries() Entries {
	if s == nil {
		return nil
	}
	return s.e
}

// Where names where the store keeps its entries.
func (s *Store) Where() string {
	if s == nil {
		return "nowhere"
	}
	return s.where
}

// Probes is how many devices the store has measured.
func (s *Store) Probes() int64 {
	if s == nil {
		return 0
	}
	return s.probes.Load()
}

// profileTuner and profileRev key a device's profile; the revision moves
// when the probe measures a field differently.
const (
	profileTuner = "profile"
	profileRev   = 1
)

// hostOf is the CPU t states' profile's key, and its model.
func (s *Store) hostOf(t *cpu.Target) (Key, string, bool) {
	return s.hostKey(t, profileTuner, profileRev, "")
}

// HostKey is tuner's key, at revision rev and shape shape, for an answer
// measured on the CPU t states: its model, its architecture, its
// instruction set and the workers its probe measures with; false where the
// host does not name its model, and then nothing of it is kept. A nil t is
// the host's default CPU.
func (s *Store) HostKey(t *cpu.Target, tuner string, rev int, shape string) (Key, bool) {
	k, _, ok := s.hostKey(t, tuner, rev, shape)
	return k, ok
}

func (s *Store) hostKey(t *cpu.Target, tuner string, rev int, shape string) (Key, string, bool) {
	if s == nil {
		return Key{}, "", false
	}
	name, err := s.name()
	if err != nil || name == "" {
		return Key{}, "", false
	}
	if t == nil {
		t = cpu.New()
	}
	dev := "cpu|" + name + "|" + runtime.GOARCH + "|isa=" + strconv.FormatUint(uint64(t.ISA()), 16) +
		"|workers=" + strconv.Itoa(max(1, len(sched.PCores())))
	return Key{Tuner: tuner, Rev: rev, Device: dev, Shape: shape}, name, true
}

// memoryTuner and memoryRev key the rate a card's memory serves, measured on
// this machine. It is kept under the card's UUID alone -- no API, no driver
// -- because one physical device under two backends is one device and the
// rate its memory serves is the card's, not the API's: a card the CUDA
// backend measured answers the Vulkan backend's view of the same card, whose
// runtime states no memory clock and no bus at all.
const (
	memoryTuner = "memory"
	memoryRev   = 1
)

// cardOf is card d's profile's key.
func cardOf(d backend.Device) (Key, bool) { return CardKey(d, profileTuner, profileRev, "") }

// memoryOf is the key the rate card d's memory serves is kept under: its
// UUID, under no API and no driver, so every backend's view of one card
// reads the one measurement. False where the backend states no identity.
func memoryOf(d backend.Device) (Key, bool) {
	id := backend.IdentityOf(d)
	if !id.Known() {
		return Key{}, false
	}
	return Key{Tuner: memoryTuner, Rev: memoryRev, Device: "card|" + id.Key}, true
}

// CardKey is tuner's key, at revision rev and shape shape, for an answer
// measured on card d: its backend and UUID, and its driver; false where the
// backend states either not, and then nothing of the card is kept.
func CardKey(d backend.Device, tuner string, rev int, shape string) (Key, bool) {
	id := backend.IdentityOf(d)
	dr, ok := d.(backend.Driven)
	if !id.Known() || !ok || dr.DriverVersion() == "" {
		return Key{}, false
	}
	return Key{Tuner: tuner, Rev: rev, Device: d.API() + "|" + id.Key, Driver: dr.DriverVersion(), Shape: shape}, true
}

// Host is the profile the CPU t states is priced with: the store's
// measurement of it, else the table's row of its model; false where neither
// holds one. A nil t is the host's default CPU.
func (s *Store) Host(t *cpu.Target) (cost.Profile, bool) {
	if s == nil {
		return tableHost()
	}
	k, name, ok := s.hostOf(t)
	if !ok {
		if p := s.unnamed.Load(); p != nil {
			return *p, true
		}
		return cost.Profile{}, false
	}
	if p, ok := s.saved(k, composer.DeviceCPU); ok {
		p.Name, p.API = name, runtime.GOARCH
		return p, true
	}
	return cost.Known(name, runtime.GOARCH)
}

// tableHost is the table's row of this host's model.
func tableHost() (cost.Profile, bool) {
	name, err := probe.HostName()
	if err != nil {
		return cost.Profile{}, false
	}
	return cost.Known(name, runtime.GOARCH)
}

// Card is the profile card d is priced with, in this order, and never a
// refusal: this store's own measurement of THIS device, keyed by its
// identity (CardKey, the device UUID -- never its name, which two identical
// cards share); else the table's measurement of the hardware d states it is
// (cost.Row); else the derivation from what its runtime and its
// architecture's vendor state of it (cost.Derive); and where that derivation
// had to stand a figure in because nothing states this device's memory rate,
// the rate measured on this machine for the same card under any backend,
// measured here once if nothing has (memoryRate).
//
// Profile.Source says which, so a caller can tell a measurement from a
// documented figure from one standing in. It is false only where the profile
// that came out of all of that is not a sound one of a card (Sound) -- a
// device that states no subgroup, no residency and no memory rate, on a host
// the table holds no row of either -- and a caller then measures the device
// its own way rather than pricing it from nothing.
//
// Card itself runs nothing on the device and takes no lock: it reads what
// Measure left, and Measure is what measures, at device open.
func (s *Store) Card(d backend.Device) (cost.Profile, bool) {
	if s != nil {
		if k, ok := cardOf(d); ok {
			if p, ok := s.saved(k, composer.DeviceGPU); ok {
				p.Name, p.API = probe.GPUName(d), d.API()
				return statesGroupShared(p, d), true
			}
		}
	}
	st := s.stated(d)
	p := statesGroupShared(cost.Of(st), d)
	if !p.Derived() || st.MemoryStated() {
		return p, Sound(p.Device, composer.DeviceGPU)
	}
	if r, ok := s.memoryRate(d); ok {
		p = p.Measured(r, "its memory read on this machine")
	}
	return p, Sound(p.Device, composer.DeviceGPU)
}

// statesGroupShared is p with the workgroup memory one workgroup of d may
// declare where p records none: a table row or a saved profile measured
// before the figure was recorded prices forms the tier would not make.
func statesGroupShared(p cost.Profile, d backend.Device) cost.Profile {
	if p.Device.GroupShared == 0 {
		p.Device.GroupShared = backend.GroupShared(d)
	}
	return p
}

// memoryRate is the rate card d's memory serves as this machine measured it,
// under d's UUID and whichever backend measured it (memoryOf). It is what
// answers a device whose runtime states no memory clock and no bus; Measure
// is what puts it there.
func (s *Store) memoryRate(d backend.Device) (float64, bool) {
	if s == nil {
		return 0, false
	}
	k, ok := memoryOf(d)
	if !ok {
		return 0, false
	}
	return s.savedRate(k)
}

// Unstated names the figures nothing states of card d and only a measurement
// gives (cost.Stated.Unstated): what a derivation of it stands in for. Empty
// where its runtime and its architecture state every figure the derivation
// reads.
func (s *Store) Unstated(d backend.Device) []string { return s.stated(d).Unstated() }

// savedRate is the memory rate kept under k, where it is a finite positive
// one.
func (s *Store) savedRate(k Key) (float64, bool) {
	b, ok := s.e.Load(k)
	if !ok {
		return 0, false
	}
	var r float64
	if json.Unmarshal(b, &r) != nil || !(r > 0) || math.IsInf(r, 0) {
		return 0, false
	}
	return r, true
}

// keepRate keeps the rate card d's memory serves under its UUID, so another
// backend's view of the same card reads it rather than measuring again.
func (s *Store) keepRate(d backend.Device, rate float64) {
	k, ok := memoryOf(d)
	if !ok || !(rate > 0) || math.IsInf(rate, 0) {
		return
	}
	if b, err := json.Marshal(rate); err == nil {
		s.e.Save(k, b)
	}
}

// stated is what card d states of itself, with the host's profile for a
// device whose memory is the host's.
func (s *Store) stated(d backend.Device) cost.Stated {
	var host *cost.Device
	if p, ok := s.Host(nil); ok {
		host = &p.Device
	}
	return probe.Stated(d, host)
}

// saved is the profile under k, where it is one of a device of kind: an
// entry that does not decode, of another kind, or with a number that is
// not finite and positive where a measurement is, is none.
func (s *Store) saved(k Key, kind composer.DeviceKind) (cost.Profile, bool) {
	b, ok := s.e.Load(k)
	if !ok {
		return cost.Profile{}, false
	}
	var p cost.Profile
	if json.Unmarshal(b, &p) != nil || !Sound(p.Device, kind) {
		return cost.Profile{}, false
	}
	p.Source = "probe"
	return p, true
}

// Sound reports d is a measurement of a device of kind: its kind, slots and
// lanes stated, its memory's rate positive, and every number finite and not
// negative.
func Sound(d cost.Device, kind composer.DeviceKind) bool {
	if d.Kind != kind || d.Slots < 1 || d.Lanes < 1 || !(d.Bandwidth > 0) {
		return false
	}
	return finite(reflect.ValueOf(d))
}

// finite reports every float in v is finite and not negative.
func finite(v reflect.Value) bool {
	switch v.Kind() {
	case reflect.Float32, reflect.Float64:
		f := v.Float()
		return !math.IsNaN(f) && !math.IsInf(f, 0) && f >= 0
	case reflect.Struct:
		for i := range v.NumField() {
			if !finite(v.Field(i)) {
				return false
			}
		}
	case reflect.Array:
		for i := range v.Len() {
			if !finite(v.Index(i)) {
				return false
			}
		}
	}
	return true
}

// Measure measures, and saves, the profile of each device the store holds
// none of: the CPU t states, where t is not nil, then every card of cards
// at once, each on a goroutine of its own, since a card's probe runs on it
// alone. again measures every one whether the store holds it or not. A
// store that does not measure (WithMeasure) measures nothing. The error is
// the first a probe or a save met; every device measured is saved whatever
// another's probe did.
func (s *Store) Measure(t *cpu.Target, cards []backend.Device, again bool) error {
	if s == nil || !s.measure {
		return nil
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	if x, ok := s.e.(Exclusive); ok {
		if done, err := x.Exclusive(); err == nil {
			defer done()
		}
	}
	var first error
	keep := func(err error) {
		if first == nil && err != nil {
			first = err
		}
	}
	if t != nil {
		keep(s.measureHost(t, again))
	}
	type job struct {
		k Key
		d backend.Device
	}
	var jobs []job
	for _, d := range cards {
		k, ok := cardOf(d)
		if !ok || (s.hostOnly && !again) {
			continue
		}
		if _, have := s.saved(k, composer.DeviceGPU); again || !have {
			jobs = append(jobs, job{k, d})
		}
	}
	if len(jobs) == 0 {
		if first != nil && s.log != nil {
			fmt.Fprintf(s.log, "jitllm: %v; the host is priced from the hardware table\n", first)
		}
		return first
	}
	// One card reached through two backends is measured once a backend,
	// one after the other: two probes on one card would each slow the
	// other's.
	byCard := map[string][]int{}
	var cardOrder []string
	for i, j := range jobs {
		id := backend.IdentityOf(j.d).Key
		if _, ok := byCard[id]; !ok {
			cardOrder = append(cardOrder, id)
		}
		byCard[id] = append(byCard[id], i)
	}
	s.say(strconv.Itoa(len(cardOrder)) + " card(s) at once")
	errs := make([]error, len(jobs))
	var wg sync.WaitGroup
	for _, id := range cardOrder {
		wg.Go(func() {
			for _, i := range byCard[id] {
				j := jobs[i]
				d, err := s.card(j.d)
				s.probes.Add(1)
				if err == nil {
					err = s.save(j.k, cost.Profile{Name: probe.GPUName(j.d), API: j.d.API(), Arch: backend.LimitsOf(j.d).Arch, Source: "probe", Device: d}, composer.DeviceGPU)
					// The rate this card's memory serves is the card's, not
					// this backend's: it answers another backend's view of
					// the same card, whose runtime may state no memory
					// clock and no bus at all (Card).
					s.keepRate(j.d, d.Bandwidth)
				} else if _, kept := s.memoryRate(j.d); again || !kept {
					// The card's probe did not run, and the rate its memory
					// serves is the one figure a derivation of a card whose
					// runtime states no memory clock cannot state at all
					// (cost.Stated.MemoryStated): measure that much, so the
					// card is priced from a measurement of itself rather
					// than from a figure standing in. A rate already kept
					// is read once: read at every start, it prices the card,
					// and every key made of its profile, differently each run.
					if r, e := s.rate(j.d); e == nil {
						s.probes.Add(1)
						s.keepRate(j.d, r)
					}
				}
				errs[i] = err
			}
		})
	}
	wg.Wait()
	for _, err := range errs {
		keep(err)
	}
	if first != nil && s.log != nil {
		fmt.Fprintf(s.log, "jitllm: %v; what it measured is priced from the hardware table\n", first)
	}
	return first
}

// measureHost is Measure's measurement of the CPU t states.
func (s *Store) measureHost(t *cpu.Target, again bool) error {
	k, name, named := s.hostOf(t)
	if named {
		if _, have := s.saved(k, composer.DeviceCPU); have && !again {
			return nil
		}
		if _, known := cost.Known(name, runtime.GOARCH); known && s.hostOnly && !again {
			return nil
		}
	} else {
		if s.unnamed.Load() != nil && !again {
			return nil
		}
		name = runtime.GOOS + "/" + runtime.GOARCH + " host"
	}
	s.say("the host's " + name)
	d, err := s.host(t)
	s.probes.Add(1)
	if err != nil {
		return err
	}
	p := cost.Profile{Name: name, API: runtime.GOARCH, Source: "probe", Device: d}
	if named {
		return s.save(k, p, composer.DeviceCPU)
	}
	if !Sound(d, composer.DeviceCPU) {
		return fmt.Errorf("tune: the probe of %s measured no sound profile", name)
	}
	s.unnamed.Store(&p)
	return nil
}

// save keeps profile p under k, where it is a sound measurement of a device
// of kind.
func (s *Store) save(k Key, p cost.Profile, kind composer.DeviceKind) error {
	if !Sound(p.Device, kind) {
		return fmt.Errorf("tune: the probe of %s measured no sound profile", p.Name)
	}
	b, err := json.Marshal(p)
	if err != nil {
		return err
	}
	return s.e.Save(k, b)
}

// memorySet is the read the rate a card's memory serves is measured over:
// past any card's last cache, and short against opening the device.
const memorySet = 256 << 20

// readRate is the rate card d's memory serves, as the probe reads it.
func readRate(d backend.Device) (float64, error) { return probe.ReadRate(d, memorySet, 3) }

// say tells the log what is measured.
func (s *Store) say(what string) {
	if s.log != nil {
		fmt.Fprintf(s.log, "jitllm: measuring this machine once, for the estimator and the tuners: %s; saved to %s\n", what, s.where)
	}
}
