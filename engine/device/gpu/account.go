package gpu

import (
	"github.com/jitllm/jitllm/composer"
	"github.com/jitllm/jitllm/nn"
)

// AccountOn is what the card named dev kept (nn.Ledger): its own counters,
// which every instance it serves writes.
func (g *GPU) AccountOn(dev string) (nn.Account, bool) {
	for _, d := range g.devs {
		if d.name == dev {
			s := d.stats()
			a := nn.Account{Steps: s.Steps, Forms: s.BlockForms, Asks: int64(s.FormAsks), Composing: s.FormTook, FormErr: s.FormErr,
				Formed: int64(s.ComposerRuns), Loaded: int64(s.ComposerLoads)}
			d.mu.Lock()
			r := d.composer
			d.mu.Unlock()
			if r != nil {
				a.Passes = r.PassTimes()
			}
			return a, true
		}
	}
	return nn.Account{}, false
}

// DigestsOn is every form the card named dev formed, by its composer Key,
// as a hash of its codes (composer.Registry.Digests).
func (g *GPU) DigestsOn(dev string) (map[composer.Key]uint64, bool, error) {
	for _, d := range g.devs {
		if d.name == dev {
			d.mu.Lock()
			r := d.composer
			d.mu.Unlock()
			if r == nil {
				return nil, true, nil
			}
			m, err := r.Digests()
			return m, true, err
		}
	}
	return nil, false, nil
}

// AccountOn is the device's (GPU.AccountOn).
func (s *gpuSession) AccountOn(dev string) (nn.Account, bool) { return s.g.AccountOn(dev) }
