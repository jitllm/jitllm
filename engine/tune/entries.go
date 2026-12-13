// Package tune keeps what jitllm measures and tunes on a machine: each
// device's measured profile, the one the estimator prices that device with
// ahead of the compiled-in hardware table, and every tuner's answers, so the
// next start reads them rather than measuring again. An entry is keyed by
// the tuner that wrote it, the device it measured (its UUID, the CPU by its
// model, tier and workers), the driver it ran under and the shape it was
// measured at; an entry of another device, driver or revision is never read,
// and the next measurement replaces it.
package tune

import (
	"encoding/json"
	"maps"
	"slices"
	"sync"
)

// Key names one entry: Tuner the stable name of what measured it, Rev the
// revision of that measurement (a tuner whose measurement changes meaning
// bumps it), Device the hardware it measured, Driver the driver or runtime it
// ran under where that matters, and Shape the model or step shape its answer
// depends on, "" for an answer of the device alone.
type Key struct {
	Tuner  string `json:"tuner"`
	Rev    int    `json:"rev"`
	Device string `json:"device"`
	Driver string `json:"driver,omitempty"`
	Shape  string `json:"shape,omitempty"`
}

// maxField is the longest field a key holds.
const maxField = 512

// Valid reports that k names a tuner and a device, each field within
// maxField bytes.
func (k Key) Valid() bool {
	if k.Tuner == "" || k.Device == "" || k.Rev < 0 {
		return false
	}
	for _, s := range []string{k.Tuner, k.Device, k.Driver, k.Shape} {
		if len(s) > maxField {
			return false
		}
	}
	return true
}

// slot is the entry k replaces: the same tuner, device and shape under any
// revision and driver.
func (k Key) slot() Key {
	k.Rev, k.Driver = 0, ""
	return k
}

// Entries is what every tuner reads and writes its answers through, one
// written in Go or a script carried with a model alike: a value by its key,
// as the bytes the tuner encoded. Load is false for a key never saved, and
// for one saved under another revision or driver. Save replaces the entry of
// the same tuner, device and shape.
type Entries interface {
	Load(k Key) ([]byte, bool)
	Save(k Key, v []byte) error
}

// maxValue is the largest value an entry holds.
const maxValue = 64 << 10

// Memory is Entries held in this process alone.
type Memory struct {
	mu sync.Mutex
	m  map[Key][]byte
}

// NewMemory is an empty Memory.
func NewMemory() *Memory { return &Memory{m: map[Key][]byte{}} }

// Load is the value saved under k.
func (m *Memory) Load(k Key) ([]byte, bool) {
	m.mu.Lock()
	defer m.mu.Unlock()
	v, ok := m.m[k]
	return slices.Clone(v), ok
}

// Save keeps v under k in place of its slot's entry.
func (m *Memory) Save(k Key, v []byte) error {
	if err := check(k, v); err != nil {
		return err
	}
	m.mu.Lock()
	defer m.mu.Unlock()
	maps.DeleteFunc(m.m, func(o Key, _ []byte) bool { return o.slot() == k.slot() })
	m.m[k] = slices.Clone(v)
	return nil
}

// check refuses an entry no reader would take.
func check(k Key, v []byte) error {
	if !k.Valid() {
		return errKey
	}
	if len(v) > maxValue || !json.Valid(v) {
		return errValue
	}
	return nil
}

type entryError string

func (e entryError) Error() string { return string(e) }

const (
	errKey   entryError = "tune: an entry's key names no tuner or device, or a field longer than 512 bytes"
	errValue entryError = "tune: an entry's value is not JSON of at most 64 KiB"
)
