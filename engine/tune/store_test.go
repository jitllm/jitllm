package tune_test

import (
	"bytes"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"strconv"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/jitllm/jitllm/backend"
	"github.com/jitllm/jitllm/composer"
	"github.com/jitllm/jitllm/engine/cost"
	"github.com/jitllm/jitllm/engine/device/cpu"
	"github.com/jitllm/jitllm/engine/tune"
	"github.com/jitllm/jitllm/internal/filelock"
)

// card is a card as the store sees one: its model, backend, UUID and driver,
// and what its runtime states of the hardware -- its architecture, its
// multiprocessors and the threads it holds resident, which is what the
// estimator pairs it with a profile by (cost.Stated).
type card struct {
	backend.Device
	name, api, uuid, driver, arch string
	units, slots                  int
	// clock, memClock and bus are what its runtime states of its clocks and
	// its memory bus, 0 where it states none.
	clock, memClock float64
	bus             int
}

func (c card) Name() string                         { return c.name }
func (c card) API() string                          { return c.api }
func (c card) Slots() int                           { return c.slots }
func (c card) Multiprocessors() int                 { return c.units }
func (c card) Arch() string                         { return c.arch }
func (c card) GuaranteedLanes(w int) (bool, string) { return w == 32, "a test card runs 32 lanes" }
func (c card) ClockHz() float64                     { return c.clock }
func (c card) MemoryClockHz() float64               { return c.memClock }
func (c card) MemoryBusBits() int                   { return c.bus }
func (c card) Identity() backend.Identity {
	if c.uuid == "" {
		return backend.Identity{Source: "test: no UUID"}
	}
	return backend.Identity{Key: "uuid:" + c.uuid, Source: "test"}
}
func (c card) DriverVersion() string { return c.driver }

// tableCard is a card the compiled-in table holds a row of, and v100 what
// its driver states of it: the row is paired with a device by these, never
// by the name.
const tableCard = "Tesla V100-SXM2-16GB"

func v100(uuid, driver string) card {
	return card{name: tableCard, api: "ptx", uuid: uuid, driver: driver, arch: "sm_70", units: 80, slots: 163840}
}

// tableHost is a host of this architecture the table holds a row of.
func tableHost() string {
	if runtime.GOARCH == "arm64" {
		return "Apple M4"
	}
	return "Intel(R) Xeon(R) CPU E5-2680 v4 @ 2.40GHz"
}

// counted is a store over e whose probes are counted and measure fixed
// profiles, host bandwidth bw and card bandwidth 10*bw, its host named name.
func counted(e tune.Entries, name string, bw float64, opts ...tune.Option) (*tune.Store, *[2]int) {
	var mu sync.Mutex
	n := new([2]int)
	host := func(*cpu.Target) (cost.Device, error) {
		mu.Lock()
		n[0]++
		mu.Unlock()
		return cost.Device{Device: composer.Device{Kind: composer.DeviceCPU, Slots: 6, Lanes: 8}, Bandwidth: bw, Launch: 1e-7}, nil
	}
	gpu := func(backend.Device) (cost.Device, error) {
		mu.Lock()
		n[1]++
		mu.Unlock()
		return cost.Device{Device: composer.Device{Kind: composer.DeviceGPU, Slots: 80, Lanes: 32}, Bandwidth: 10 * bw, Launch: 4e-6}, nil
	}
	o := append([]tune.Option{tune.WithProbes(host, gpu), tune.WithHostName(func() (string, error) { return name, nil })}, opts...)
	return tune.New(e, o...), n
}

// TestStoreRoundTrips holds a saved entry to coming back from the file as
// saved, in this process and in another store over the same directory; an
// entry of the same tuner, device and shape under another driver to
// replacing it; and a key or value no reader would take to being refused.
func TestStoreRoundTrips(t *testing.T) {
	dir := t.TempDir()
	f, err := tune.OpenFile(dir)
	if err != nil {
		t.Fatal(err)
	}
	k := tune.Key{Tuner: "t", Rev: 1, Device: "cpu|x", Driver: "d1", Shape: "s"}
	if err := f.Save(k, []byte(`{"setting":4}`)); err != nil {
		t.Fatal(err)
	}
	other := tune.Key{Tuner: "u", Rev: 1, Device: "cpu|x"}
	if err := f.Save(other, []byte(`[1,2]`)); err != nil {
		t.Fatal(err)
	}
	g, err := tune.OpenFile(dir)
	if err != nil {
		t.Fatal(err)
	}
	for _, s := range []tune.Entries{f, g} {
		if v, ok := s.Load(k); !ok || string(v) != `{"setting":4}` {
			t.Fatalf("loaded %q %v, want the saved setting", v, ok)
		}
		if v, ok := s.Load(other); !ok || string(v) != `[1,2]` {
			t.Fatalf("loaded %q %v, want the other entry", v, ok)
		}
	}
	k2 := k
	k2.Driver = "d2"
	if _, ok := g.Load(k2); ok {
		t.Fatal("an entry of another driver was read")
	}
	if err := g.Save(k2, []byte(`{"setting":8}`)); err != nil {
		t.Fatal(err)
	}
	h, err := tune.OpenFile(dir)
	if err != nil {
		t.Fatal(err)
	}
	if _, ok := h.Load(k); ok {
		t.Fatal("the entry of the old driver survived its replacement")
	}
	if v, ok := h.Load(k2); !ok || string(v) != `{"setting":8}` {
		t.Fatalf("loaded %q %v, want the new driver's setting", v, ok)
	}
	if _, ok := h.Load(other); !ok {
		t.Fatal("another tuner's entry was lost")
	}
	for _, bad := range []struct {
		k tune.Key
		v string
	}{{tune.Key{Device: "x"}, `1`}, {tune.Key{Tuner: "t"}, `1`}, {k, `{`}, {tune.Key{Tuner: "t", Device: string(make([]byte, 600))}, `1`}} {
		if err := h.Save(bad.k, []byte(bad.v)); err == nil {
			t.Fatalf("saved %+v %q", bad.k, bad.v)
		}
	}
	m := tune.NewMemory()
	if err := m.Save(k, []byte(`1`)); err != nil {
		t.Fatal(err)
	}
	if err := m.Save(k2, []byte(`2`)); err != nil {
		t.Fatal(err)
	}
	if _, ok := m.Load(k); ok {
		t.Fatal("memory kept the replaced entry")
	}
}

// TestASecondStartMeasuresNothing measures a host and two cards into a
// directory, then opens the directory again, as the next process does: the
// second store prices each device from what the first saved and probes
// nothing. A store told not to measure measures nothing, and one told to
// measure again measures every device.
func TestASecondStartMeasuresNothing(t *testing.T) {
	dir := t.TempDir()
	cards := []backend.Device{v100("aa", "cuda13000"), v100("bb", "cuda13000")}
	var log bytes.Buffer
	f, err := tune.OpenFile(dir)
	if err != nil {
		t.Fatal(err)
	}
	s, n := counted(f, tableHost(), 1e9, tune.WithLog(&log))
	if err := s.Measure(cpu.New(), cards, false); err != nil {
		t.Fatal(err)
	}
	if *n != [2]int{1, 2} || s.Probes() != 3 {
		t.Fatalf("the first start probed %v (%d), want the host and two cards", *n, s.Probes())
	}
	if !bytes.Contains(log.Bytes(), []byte("2 card(s)")) || !bytes.Contains(log.Bytes(), []byte(f.Path())) {
		t.Fatalf("the first start said %q", log.String())
	}
	g, err := tune.OpenFile(dir)
	if err != nil {
		t.Fatal(err)
	}
	s2, n2 := counted(g, tableHost(), 2e9)
	if err := s2.Measure(cpu.New(), cards, false); err != nil {
		t.Fatal(err)
	}
	if *n2 != [2]int{} || s2.Probes() != 0 {
		t.Fatalf("the second start probed %v", *n2)
	}
	if p, ok := s2.Host(nil); !ok || p.Device.Bandwidth != 1e9 || p.Name != tableHost() || p.Source != "probe" {
		t.Fatalf("the second start prices the host from %+v %v, want the first's measurement", p, ok)
	}
	for _, c := range cards {
		if p, ok := s2.Card(c); !ok || p.Device.Bandwidth != 1e10 || p.API != "ptx" {
			t.Fatalf("the second start prices a card from %+v %v", p, ok)
		}
	}
	off, n3 := counted(tune.NewMemory(), tableHost(), 1e9, tune.WithMeasure(false))
	if err := off.Measure(cpu.New(), cards, false); err != nil || *n3 != [2]int{} {
		t.Fatalf("a store that does not measure probed %v (%v)", *n3, err)
	}
	if err := s2.Measure(cpu.New(), cards, true); err != nil || *n2 != [2]int{1, 2} {
		t.Fatalf("measuring again probed %v (%v)", *n2, err)
	}
}

// TestAnotherDeviceOrDriverMeasuresAgain holds an entry to the device and
// driver it was measured on: a card of another UUID, the same card under
// another driver, and a host of another model, tier or worker count are
// measured, and a card whose backend states no UUID or driver is neither
// measured nor read.
func TestAnotherDeviceOrDriverMeasuresAgain(t *testing.T) {
	e := tune.NewMemory()
	s, n := counted(e, tableHost(), 1e9)
	a := v100("aa", "cuda13000")
	if err := s.Measure(cpu.New(), []backend.Device{a}, false); err != nil || *n != [2]int{1, 1} {
		t.Fatalf("probed %v (%v)", *n, err)
	}
	b := a
	b.uuid = "bb"
	c := a
	c.driver = "cuda13010"
	for _, d := range []card{b, c} {
		if p, ok := s.Card(d); !ok || p.Device.Bandwidth == 1e10 {
			t.Fatalf("%+v is priced from another card's measurement: %+v", d, p)
		}
	}
	if err := s.Measure(nil, []backend.Device{b, c}, false); err != nil || *n != [2]int{1, 3} {
		t.Fatalf("another card and another driver probed %v, want two more (%v)", *n, err)
	}
	if err := s.Measure(nil, []backend.Device{b, c}, false); err != nil || *n != [2]int{1, 3} {
		t.Fatalf("measured cards probed again: %v", *n)
	}
	// c is a's card under its new driver: its measurement replaced a's.
	if p, ok := s.Card(a); !ok || p.Device.Bandwidth == 1e10 {
		t.Fatalf("the card under its old driver is still priced from %+v", p.Device)
	}
	other, n2 := counted(e, "Another CPU", 1e9)
	if err := other.Measure(cpu.New(), nil, false); err != nil || *n2 != [2]int{1, 0} {
		t.Fatalf("a host of another model probed %v (%v)", *n2, err)
	}
	if sse := cpu.New(cpu.AtTier(cpu.TierSSE)); sse.ISA() != cpu.New().ISA() {
		if err := s.Measure(sse, nil, false); err != nil || n[0] != 2 {
			t.Fatalf("the host at another tier probed %v (%v)", *n, err)
		}
	}
	before := *n
	nameless := a
	nameless.uuid = ""
	if err := s.Measure(nil, []backend.Device{nameless}, false); err != nil || *n != before {
		t.Fatalf("a card with no identity probed %v", *n)
	}
	if p, ok := s.Card(nameless); !ok || p.Device.Bandwidth == 1e10 {
		t.Fatalf("a card with no identity is priced from %+v", p)
	}
}

// TestAnUnsoundEntryIsMeasuredAgain holds a profile that does not decode, is
// of another kind of device, or carries a number no probe measures, to
// being priced from the table and measured again.
func TestAnUnsoundEntryIsMeasuredAgain(t *testing.T) {
	a := v100("aa", "cuda13000")
	k := tune.Key{Tuner: "profile", Rev: 1, Device: "ptx|uuid:aa", Driver: "cuda13000"}
	for _, v := range []string{
		`[]`,
		`{"Device":{"Kind":1,"Slots":6,"Lanes":8,"Bandwidth":1e9}}`,
		`{"Device":{"Kind":0,"Slots":80,"Lanes":32,"Bandwidth":-1}}`,
		`{"Device":{"Kind":0,"Slots":80,"Lanes":32,"Bandwidth":1e9,"Launch":-1e-6}}`,
		`{"Device":{"Kind":0,"Slots":0,"Lanes":32,"Bandwidth":1e9}}`,
		`{"Device":{"Kind":0,"Slots":80,"Lanes":32}}`,
	} {
		e := tune.NewMemory()
		if err := e.Save(k, []byte(v)); err != nil {
			t.Fatal(err)
		}
		s, n := counted(e, tableHost(), 1e9)
		want, _ := cost.Known(tableCard, "ptx")
		if p, ok := s.Card(a); !ok || p.Device != want.Device {
			t.Fatalf("%s: priced from %+v, want the table's row", v, p.Device)
		}
		if err := s.Measure(nil, []backend.Device{a}, false); err != nil || *n != [2]int{0, 1} {
			t.Fatalf("%s: probed %v, want the card measured again (%v)", v, *n, err)
		}
	}
	ok := `{"Device":{"Kind":0,"Slots":80,"Lanes":32,"Bandwidth":1e9}}`
	e := tune.NewMemory()
	if err := e.Save(k, []byte(ok)); err != nil {
		t.Fatal(err)
	}
	s, n := counted(e, tableHost(), 1e9)
	if p, found := s.Card(a); !found || p.Device.Bandwidth != 1e9 {
		t.Fatalf("a sound entry was not read: %+v", p)
	}
	if err := s.Measure(nil, []backend.Device{a}, false); err != nil || *n != [2]int{} {
		t.Fatalf("a sound entry was measured again: %v", *n)
	}
}

// TestACorruptFileIsReadAsEmpty holds a file that is not JSON, of another
// version, longer than the store reads, or cut short, to reading as no
// entries, and the next save to replacing it with one that reads back.
func TestACorruptFileIsReadAsEmpty(t *testing.T) {
	k := tune.Key{Tuner: "t", Device: "cpu|x"}
	for name, body := range map[string][]byte{
		"garbage":   []byte("\x00\xffnot json"),
		"version":   []byte(`{"version":2,"entries":[{"key":{"tuner":"t","rev":0,"device":"cpu|x"},"value":1}]}`),
		"truncated": []byte(`{"version":1,"entries":[{"key":{"tuner":"t","rev":0,"device":"cpu|x"},"value":1`),
		"long":      append([]byte(`{"version":1,"entries":[],"pad":"`), append(bytes.Repeat([]byte("x"), 5<<20), `"}`...)...),
	} {
		dir := t.TempDir()
		if err := os.WriteFile(filepath.Join(dir, "tune.json"), body, 0o644); err != nil {
			t.Fatal(err)
		}
		f, err := tune.OpenFile(dir)
		if err != nil {
			t.Fatal(err)
		}
		if v, ok := f.Load(k); ok {
			t.Fatalf("%s: read %q", name, v)
		}
		if err := f.Save(k, []byte(`7`)); err != nil {
			t.Fatalf("%s: %v", name, err)
		}
		g, err := tune.OpenFile(dir)
		if err != nil {
			t.Fatal(err)
		}
		if v, ok := g.Load(k); !ok || string(v) != "7" {
			t.Fatalf("%s: after the save read %q %v", name, v, ok)
		}
	}
	dir := t.TempDir()
	good := `{"version":1,"entries":[{"key":{"tuner":"t","rev":0,"device":"cpu|x"},"value":1},{"key":{"tuner":"","device":"y"},"value":2},{"key":{"tuner":"t","rev":0,"device":"cpu|x","driver":"z"},"value":3}]}`
	if err := os.WriteFile(filepath.Join(dir, "tune.json"), []byte(good), 0o644); err != nil {
		t.Fatal(err)
	}
	f, err := tune.OpenFile(dir)
	if err != nil {
		t.Fatal(err)
	}
	k3 := k
	k3.Driver = "z"
	if _, ok := f.Load(k); ok {
		t.Fatal("of two entries of one slot the earlier was kept")
	}
	if v, ok := f.Load(k3); !ok || string(v) != "3" {
		t.Fatalf("read %q %v, want the later entry of the slot", v, ok)
	}
}

// writerEnv names the directory a writer process saves into, and its
// index.
const writerEnv = "JITLLM_TUNE_TEST_WRITER"

// TestConcurrentWritersKeepEveryEntry has eight processes and eight stores
// in this one save to one directory at once, each forty entries of its own:
// every entry of every writer reads back, a reader of the file's bytes
// beside them (readBeside) finds it whole every time it is there, and a
// store opened over and over beside them reads each entry as saved.
func TestConcurrentWritersKeepEveryEntry(t *testing.T) {
	if v := os.Getenv(writerEnv); v != "" {
		dir, i, ok := cutWriter(v)
		if !ok {
			t.Fatalf("writer %q", v)
		}
		if err := write(dir, i); err != nil {
			t.Fatal(err)
		}
		return
	}
	dir := t.TempDir()
	const procs, inproc = 8, 8
	var wg sync.WaitGroup
	errs := make([]error, procs+inproc)
	for i := range procs {
		wg.Go(func() {
			cmd := exec.Command(os.Args[0], "-test.run=^TestConcurrentWritersKeepEveryEntry$")
			cmd.Env = append(os.Environ(), writerEnv+"="+dir+"|"+strconv.Itoa(i))
			if out, err := cmd.CombinedOutput(); err != nil {
				errs[i] = fmt.Errorf("%v: %s", err, out)
			}
		})
	}
	for i := range inproc {
		wg.Go(func() { errs[procs+i] = write(dir, procs+i) })
	}
	stop := make(chan struct{})
	var reads, torn int
	read := make(chan struct{})
	go func() {
		defer close(read)
		for {
			select {
			case <-stop:
				return
			default:
			}
			b, err := readBeside(dir)
			if err != nil {
				continue
			}
			reads++
			if !json.Valid(b) {
				torn++
			}
		}
	}()
	var loads, wrong int
	loaded := make(chan struct{})
	go func() {
		defer close(loaded)
		for {
			select {
			case <-stop:
				return
			default:
			}
			f, err := tune.OpenFile(dir)
			if err != nil {
				continue
			}
			loads++
			if v, ok := f.Load(writerKey(procs, 0)); ok && string(v) != "0" {
				wrong++
			}
		}
	}()
	wg.Wait()
	close(stop)
	<-read
	<-loaded
	if err := errors.Join(errs...); err != nil {
		t.Fatal(err)
	}
	if loads == 0 || wrong > 0 {
		t.Fatalf("a store beside the writers read a wrong entry %d times in %d loads", wrong, loads)
	}
	if reads == 0 || torn > 0 {
		t.Fatalf("a reader beside the writers found the file torn %d times in %d reads", torn, reads)
	}
	t.Logf("%d reads and %d loads beside the writers, every one whole", reads, loads)
	f, err := tune.OpenFile(dir)
	if err != nil {
		t.Fatal(err)
	}
	for i := range procs + inproc {
		for j := range 40 {
			if v, ok := f.Load(writerKey(i, j)); !ok || string(v) != strconv.Itoa(j) {
				t.Fatalf("writer %d's entry %d read %q %v", i, j, v, ok)
			}
		}
	}
	left, err := filepath.Glob(filepath.Join(dir, "*.tmp"))
	if err != nil || len(left) != 0 {
		t.Fatalf("temporary files left: %v %v", left, err)
	}
}

// readBeside is the file's bytes, read holding no lock, so a writer that
// replaced it in place would be seen torn. On Windows the reader takes the
// readers' lock, as File.Load does: there a handle open to read refuses the
// writers' rename over the file.
func readBeside(dir string) ([]byte, error) {
	if runtime.GOOS != "windows" {
		return os.ReadFile(filepath.Join(dir, "tune.json"))
	}
	lk, err := os.OpenFile(filepath.Join(dir, "tune.lock"), os.O_CREATE|os.O_RDWR, 0o644)
	if err != nil {
		return nil, err
	}
	defer lk.Close()
	if err := filelock.RLock(lk); err != nil {
		return nil, err
	}
	defer filelock.Unlock(lk)
	return os.ReadFile(filepath.Join(dir, "tune.json"))
}

func cutWriter(v string) (string, int, bool) {
	i := bytes.LastIndexByte([]byte(v), '|')
	if i < 0 {
		return "", 0, false
	}
	n, err := strconv.Atoi(v[i+1:])
	return v[:i], n, err == nil
}

func writerKey(i, j int) tune.Key {
	return tune.Key{Tuner: "w", Device: "w" + strconv.Itoa(i), Shape: strconv.Itoa(j)}
}

// write saves writer i's forty entries, each through a store of its own and
// read back at once, as many tuners of one process and of others do.
func write(dir string, i int) error {
	for j := range 40 {
		f, err := tune.OpenFile(dir)
		if err != nil {
			return err
		}
		if err := f.Save(writerKey(i, j), []byte(strconv.Itoa(j))); err != nil {
			return err
		}
		if _, ok := f.Load(writerKey(i, j)); !ok {
			return fmt.Errorf("writer %d lost its entry %d at once", i, j)
		}
	}
	return nil
}

// measureEnv names the directory a measuring process measures into.
const measureEnv = "JITLLM_TUNE_TEST_MEASURER"

// TestStartsAtOnceMeasureOnce starts six processes on one store at once,
// each measuring the host and two cards whose probes take a while: the
// machine is measured once between them, the others reading what it
// saved.
func TestStartsAtOnceMeasureOnce(t *testing.T) {
	cards := []backend.Device{v100("aa", "cuda13000"), v100("bb", "cuda13000")}
	if dir := os.Getenv(measureEnv); dir != "" {
		f, err := tune.OpenFile(dir)
		if err != nil {
			t.Fatal(err)
		}
		slow := func() { time.Sleep(200 * time.Millisecond) }
		var mu sync.Mutex
		var n [2]int
		s := tune.New(f, tune.WithHostName(func() (string, error) { return tableHost(), nil }), tune.WithProbes(
			func(*cpu.Target) (cost.Device, error) {
				slow()
				mu.Lock()
				n[0]++
				mu.Unlock()
				return cost.Device{Device: composer.Device{Kind: composer.DeviceCPU, Slots: 6, Lanes: 8}, Bandwidth: 1e9}, nil
			},
			func(backend.Device) (cost.Device, error) {
				slow()
				mu.Lock()
				n[1]++
				mu.Unlock()
				return cost.Device{Device: composer.Device{Kind: composer.DeviceGPU, Slots: 80, Lanes: 32}, Bandwidth: 1e10}, nil
			}))
		if err := s.Measure(cpu.New(), cards, false); err != nil {
			t.Fatal(err)
		}
		fmt.Printf("probed %d %d\n", n[0], n[1])
		return
	}
	dir := t.TempDir()
	const procs = 6
	outs := make([][]byte, procs)
	errs := make([]error, procs)
	var wg sync.WaitGroup
	for i := range procs {
		wg.Go(func() {
			cmd := exec.Command(os.Args[0], "-test.run=^TestStartsAtOnceMeasureOnce$", "-test.v")
			cmd.Env = append(os.Environ(), measureEnv+"="+dir)
			outs[i], errs[i] = cmd.CombinedOutput()
		})
	}
	wg.Wait()
	var host, gpus int
	for i := range procs {
		if errs[i] != nil {
			t.Fatalf("process %d: %v: %s", i, errs[i], outs[i])
		}
		var h, g int
		at := bytes.Index(outs[i], []byte("probed "))
		if at < 0 {
			t.Fatalf("process %d said %s", i, outs[i])
		}
		if _, err := fmt.Sscanf(string(outs[i][at:]), "probed %d %d", &h, &g); err != nil {
			t.Fatal(err)
		}
		host, gpus = host+h, gpus+g
	}
	if host != 1 || gpus != 2 {
		t.Fatalf("six starts at once probed the host %d times and the cards %d, want once and once each", host, gpus)
	}
}

// TestACardOfNoRowIsDerived holds a card whose product name is in no row of
// the hardware table to being priced from what its runtime and its
// architecture state of it, and this store's own measurement of that very
// card -- kept under its identity, the device UUID -- to beating the
// derivation. Two cards of one name are priced apart where they state
// different hardware: the name pairs nothing.
func TestACardOfNoRowIsDerived(t *testing.T) {
	e := tune.NewMemory()
	s, n := counted(e, tableHost(), 1e9)
	// 47 multiprocessors: a part no row of the table holds, so this is a card
	// the table has nothing of rather than one of its cards relabelled.
	unknown := card{name: "a card nothing has measured", api: "ptx", uuid: "cc", driver: "cuda13000",
		arch: "sm_90", units: 47, slots: 47 * 2048, clock: 1.98e9, memClock: 2.619e9, bus: 5120}
	if _, ok := cost.Known(unknown.name, "ptx"); ok {
		t.Fatal("the table holds a row of a name this gate needs it not to")
	}
	p, ok := s.Card(unknown)
	if !ok || !p.Derived() {
		t.Fatalf("priced from %+v %v, want a derivation", p.Source, ok)
	}
	if p.Device.Slots != 47*2048 || p.Device.Units != 47 || p.Device.Bandwidth != 2.619e9*5120/8*2 {
		t.Fatalf("derived %d slots, %d units, %.0f GB/s", p.Device.Slots, p.Device.Units, p.Device.Bandwidth/1e9)
	}
	if un := s.Unstated(unknown); len(un) > 0 {
		t.Fatalf("a card stating its clocks and its bus reports %v as unstated", un)
	}
	// A smaller part of the same name and architecture is priced apart.
	half := unknown
	half.units, half.slots, half.uuid = 23, 23*2048, "dd"
	q, ok := s.Card(half)
	if !ok || q.Device.Slots == p.Device.Slots || q.Device.Rates[cost.ClassFloat].Total == p.Device.Rates[cost.ClassFloat].Total {
		t.Fatalf("two differently sized parts of one name are priced alike: %+v", q.Device)
	}
	// This card measured is this card's profile, ahead of any derivation.
	if err := s.Measure(nil, []backend.Device{unknown}, false); err != nil || *n != [2]int{0, 1} {
		t.Fatalf("probed %v (%v)", *n, err)
	}
	if p, ok := s.Card(unknown); !ok || p.Source != "probe" || p.Device.Bandwidth != 1e10 {
		t.Fatalf("after measuring, priced from %+v %v", p, ok)
	}
	if p, ok := s.Card(half); !ok || !p.Derived() {
		t.Fatalf("the other card took the measured one's profile: %+v %v", p, ok)
	}
}

// TestACardStatingNoMemoryRateIsMeasured holds the chain to answering a card
// whose runtime states no memory clock and no bus -- a discrete card under
// Vulkan, which states neither in core Vulkan nor in either vendor extension
// -- rather than refusing it. The rate is MEASURED, at the one place the
// store measures (Measure, which runs at device open), and kept under the
// card's UUID with no API and no driver, so the Vulkan view of a card the
// CUDA backend already measured reads that measurement instead of measuring
// again: one physical device under two backends is one device, and the rate
// its memory serves is the card's.
//
// Card itself runs nothing on the device: it reads what Measure left, and
// where nothing has measured the card it still prices it, from the figure
// standing in. The violations: a refusal, a rate of zero the estimate would
// read as free, and the entry keyed per API, which makes the second backend
// measure the same card again.
func TestACardStatingNoMemoryRateIsMeasured(t *testing.T) {
	// What a discrete card states through Vulkan: its units, the threads it
	// holds resident and its subgroup, and no architecture, no clock, no
	// memory clock and no bus at all.
	bare := card{name: "a card under an API that states no clocks", api: "spirv", uuid: "ee", driver: "v1", units: 40, slots: 40960}
	// A store whose card probe fails and whose read succeeds: the card the
	// probe's forms do not run on is still a card whose memory can be read.
	var reads int
	e := tune.NewMemory()
	s, _ := counted(e, tableHost(), 1e9,
		tune.WithProbes(func(*cpu.Target) (cost.Device, error) {
			return cost.Device{Device: composer.Device{Kind: composer.DeviceCPU, Slots: 6, Lanes: 8}, Bandwidth: 1e9}, nil
		}, func(backend.Device) (cost.Device, error) {
			return cost.Device{}, errors.New("this card's probe does not run here")
		}),
		tune.WithReadRate(func(backend.Device) (float64, error) {
			reads++
			return 4.2e11, nil
		}))
	if un := s.Unstated(bare); len(un) != 1 || !strings.Contains(un[0], "memory rate") {
		t.Fatalf("a card stating no clock and no bus reports %v as unstated, want its memory rate alone", un)
	}
	// Before anything measured it, it is priced from the figure standing in
	// -- not refused.
	p, ok := s.Card(bare)
	if !ok || !strings.Contains(p.Source, "standing in") || !(p.Device.Bandwidth > 0) {
		t.Fatalf("before measuring: %g B/s from %q (%v); a device is priced, never refused", p.Device.Bandwidth, p.Source, ok)
	}
	if reads != 0 {
		t.Fatalf("Card measured the device %d times; Card reads what Measure left and runs nothing", reads)
	}
	// Measure is where it is measured, and the card probe failing is not the
	// end of it: the rate its memory serves is read instead.
	if err := s.Measure(nil, []backend.Device{bare}, false); err == nil {
		t.Fatal("the failing card probe was not reported")
	}
	if reads != 1 {
		t.Fatalf("the rate was read %d times, want once", reads)
	}
	p, ok = s.Card(bare)
	if !ok {
		t.Fatal("a card stating no memory rate was refused; jitllm does not refuse a device")
	}
	if p.Device.Bandwidth != 4.2e11 || !strings.Contains(p.Source, "read on this machine") {
		t.Fatalf("priced at %g B/s from %q, want the rate measured on this machine", p.Device.Bandwidth, p.Source)
	}
	if p.Device.Slots != 40960 || p.Device.Lanes != 32 {
		t.Fatalf("priced with %d slots and %d lanes, want what its runtime states", p.Device.Slots, p.Device.Lanes)
	}
	// The same card under another backend reads that one measurement.
	other := card{name: "the same card under another backend", api: "spirv", uuid: "ee", driver: "v2", units: 40, slots: 40960}
	if q, ok := s.Card(other); !ok || q.Device.Bandwidth != 4.2e11 || reads != 1 {
		t.Fatalf("another backend's view is priced at %g B/s after %d reads, want the one measurement", q.Device.Bandwidth, reads)
	}
	// The next start over the same store reads the rate it kept: a rate read
	// at every start prices the card differently run to run.
	if err := s.Measure(nil, []backend.Device{bare}, false); err == nil {
		t.Fatal("the failing card probe was not reported")
	}
	if reads != 1 {
		t.Fatalf("a second start read the rate again (%d reads); the store keeps it", reads)
	}
	if q, _ := s.Card(bare); q.Device != p.Device {
		t.Fatalf("the second start prices the card at %+v, the first at %+v", q.Device, p.Device)
	}
	if err := s.Measure(nil, []backend.Device{bare}, true); err == nil {
		t.Fatal("the failing card probe was not reported")
	}
	if reads != 2 {
		t.Fatalf("measuring again read the rate %d times in all, want twice", reads)
	}
	// And a card whose own probe DOES run leaves the rate its profile
	// measured under the same key, for the other backend's view of it.
	w := tune.NewMemory()
	u, n := counted(w, tableHost(), 1e9, tune.WithReadRate(func(backend.Device) (float64, error) {
		return 0, errors.New("no read is needed when the card's own probe ran")
	}))
	full := card{name: "the same card under CUDA", api: "ptx", uuid: "ff", driver: "cuda13000",
		arch: "sm_90", units: 47, slots: 47 * 2048, clock: 1.98e9, memClock: 2.619e9, bus: 5120}
	if err := u.Measure(nil, []backend.Device{full}, false); err != nil || *n != [2]int{0, 1} {
		t.Fatalf("probed %v (%v)", *n, err)
	}
	vk := card{name: "that card under Vulkan", api: "spirv", uuid: "ff", driver: "v1", units: 40, slots: 40960}
	r, ok := u.Card(vk)
	if !ok || r.Device.Bandwidth != 1e10 || !strings.Contains(r.Source, "read on this machine") {
		t.Fatalf("the Vulkan view reads %g B/s from %q, want the %g B/s the CUDA probe measured", r.Device.Bandwidth, r.Source, 1e10)
	}
	// A store that measures nothing still prices it, from what it states.
	off, _ := counted(tune.NewMemory(), tableHost(), 1e9, tune.WithMeasure(false))
	q, ok := off.Card(bare)
	if !ok || !(q.Device.Bandwidth > 0) {
		t.Fatalf("with measuring off, priced at %g B/s %v: a device must still be priced", q.Device.Bandwidth, ok)
	}
	if !strings.Contains(q.Source, "standing in") {
		t.Fatalf("with measuring off, priced from %q, want the figure standing in to say so", q.Source)
	}
}

// TestAHostOnlyStoreProbesNoCard: WithHostOnly measures an unlisted host and
// leaves a card no row describes on its derivation.
func TestAHostOnlyStoreProbesNoCard(t *testing.T) {
	s, n := counted(tune.NewMemory(), "a CPU no table row names", 1e9, tune.WithHostOnly())
	unknown := card{name: "a card nothing has measured", api: "ptx", uuid: "cc", driver: "cuda13000",
		arch: "sm_90", units: 47, slots: 47 * 2048, clock: 1.98e9, memClock: 2.619e9, bus: 5120}
	if err := s.Measure(cpu.New(), []backend.Device{unknown}, false); err != nil || *n != [2]int{1, 0} {
		t.Fatalf("probed %v (%v), want the host alone", *n, err)
	}
	if p, ok := s.Card(unknown); !ok || !p.Derived() {
		t.Fatalf("the card is priced from %q %v, want its derivation", p.Source, ok)
	}
}
