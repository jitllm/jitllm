package engine

import (
	"github.com/jitllm/jitllm/engine/device"
)

// What a device served an instance and formed for it is read by the
// device's name, the CPU's as a card's: the CPU's the instance keeps as it
// runs there, a card's the card keeps for every instance it serves.

// Account is what device dev kept of what it served the instance and formed
// for it (device.Account): nothing where no device of the instance is named dev.
func (s *Instance) Account(dev string) device.Account {
	if a, ok := s.exec.AccountOn(dev); ok {
		return a
	}
	for _, d := range [2]device.Card{s.ld, s.ldCand} {
		if d == nil {
			continue
		}
		if a, ok := d.AccountOn(dev); ok {
			return a
		}
	}
	return device.Account{}
}
