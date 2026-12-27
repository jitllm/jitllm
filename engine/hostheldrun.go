package engine

import (
	"slices"

	"github.com/jitllm/jitllm/engine/device"
)

// noSysSeen is a holding no device reports, so the next followSystem applies.
const noSysSeen = ^uint64(0)

// watchSystem makes d the device this instance counts against the system memory's budgets,
// letting the one it had go, and re-divides the page budget for the change.
func (s *Instance) watchSystem(d device.Card) {
	hr := d
	if s.pc != nil {
		s.pc.setReserver(s, hr)
	} else {
		s.sysRes = hr
	}
	// Whatever was last seen belonged to the old device.
	s.sysSeen = noSysSeen
	s.applyQuota()
}

// applyQuota hands this instance's page quota to its CPU device, with the
// device it attached and what that holds of the system's memory: the CPU
// device budgets the model's frames by every instance holding the model
// there (cpudev.Quota). An instance the root made shares the root's.
func (s *Instance) applyQuota() {
	var held uint64
	if s.sysRes != nil {
		held = s.sysRes.HostReserved()
	}
	s.exec.SetPageQuota(s.pageQuota.Load(), held)
}

// SetPageBudget is this instance's page quota, in bytes: what the model's
// frames on its CPU device may keep for it, and what caps the frames of the
// card it attached, 0 for unlimited. Paging does not turn on or off: a quota
// that holds every block simply never evicts. What the attached device holds
// of the host's memory comes off the CPU device's share, now and whenever
// placement moves it (followSystem). It returns the pages the CPU device's
// frames hold.
func (s *Instance) SetPageBudget(bytes uint64) int {
	if k := s.pageKeep; k != nil {
		k.asked.Store(bytes)
	}
	s.pageQuota.Store(bytes)
	if fb := s.ld; fb != nil && s.m.Container != nil {
		fb.SetFrameBudget(s.m.Container, bytes)
	}
	s.applyQuota()
	return s.fr.RetainedPages()
}

// PageBudget is this instance's page quota (SetPageBudget).
func (s *Instance) PageBudget() uint64 { return s.pageQuota.Load() }

// holdOn makes o the card the instance holds the model on, letting the one
// it held go: a device keeps what the model placed until the last instance
// holding it lets it go, and what the pages the prefix cache names there keep
// until each instance that let it go forgets it (forgetLeft).
func (s *Instance) holdOn(o device.Card) {
	if o == s.cardOwner {
		return
	}
	if s.cardOwner != nil {
		s.cardOwner.ReleaseModel(s.m.Id)
		s.released = append(s.released, s.cardOwner)
	}
	s.cardOwner = o
	if o == nil {
		return
	}
	o.HoldModel(s.m.Id)
	if i := slices.Index(s.released, o); i >= 0 {
		s.released = slices.Delete(s.released, i, i+1)
		o.ForgetModel(s.m.Id, nil)
	}
}

// forgetLeft tells every device the instance let go while it lived that it is
// closing (ForgetModel): what the pages the prefix cache
// names kept there goes once no instance holds the model and none that let
// it go lives, the pages handed to the store its sessions share first
// (kvHome).
func (s *Instance) forgetLeft() {
	for _, c := range s.released {
		if s.homeStore != nil {
			c.ForgetModel(s.m.Id, instHome{s})
		} else {
			c.ForgetModel(s.m.Id, nil)
		}
	}
	s.released = nil
}

// letGoCard is a closing instance's release of its card: the last gives the
// card back whole, the pages the prefix cache names there handed to the
// store its sessions share (kvHome) before they are freed.
func (s *Instance) letGoCard() {
	c := s.cardOwner
	s.cardOwner = nil
	switch {
	case c != nil && s.homeStore != nil:
		c.CloseModel(s.m.Id, instHome{s})
	case c != nil:
		c.CloseModel(s.m.Id, nil)
	}
}

// followSystem re-reads what the attached device holds of the system's memory and,
// when it moved, re-divides the two budgets that pay for it: this instance's
// expert residency and the model's pages. It runs after every placement call
// and at the end of every forward entry point (kvCheck), where a block moved by
// growth, relocation or a demotion has settled. Unchanged, it is one read.
func (s *Instance) followSystem() {
	if s.sysRes == nil {
		return
	}
	h := s.sysRes.HostReserved()
	if h == s.sysSeen {
		return
	}
	s.sysSeen = h
	s.applyMemBudget()
	s.applyQuota()
}
