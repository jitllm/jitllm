package server

import (
	"encoding/json"
	"fmt"
	"time"

	"github.com/jitllm/jitllm/composer"
	"github.com/jitllm/jitllm/engine"
	"github.com/jitllm/jitllm/engine/cost"
	"github.com/jitllm/jitllm/engine/tune"
)

// The model's price book (cost.Book): what a decode step costs with its
// first k blocks on its card, for every k, priced from the statement, from
// the IR its parts form where FormPrices formed it, and scaled by the
// decode steps the model was seen to run.

// book is lm's price book, made at its first use, its devices' scales
// starting where earlier runs on this machine left them (scaleKeys).
func (lm *LoadedModel) book() (*cost.Book, error) {
	lm.bookOnce.Do(func() {
		lm.bk, lm.bkErr = cost.NewBook(lm.m.Composing())
		if lm.bkErr == nil {
			lm.priorScales(lm.bk)
		}
	})
	return lm.bk, lm.bkErr
}

// scaleRev is the book scales' revision in the tune store.
const scaleRev = 1

// scaleKeys is the tune store's keys of lm's book's scales on its host and
// on its card, by the model's shape (tune.ModelShape), each with the
// device it is the scale of; none where the store or a device's identity
// is not known.
func (lm *LoadedModel) scaleKeys() ([]tune.Key, []cost.Device) {
	store := lm.cpu.Tune
	if store == nil {
		return nil, nil
	}
	host, card, hasCard, err := lm.pricedDevices()
	if err != nil {
		return nil, nil
	}
	shape := tune.ModelShape(lm.m.Container)
	var keys []tune.Key
	var devs []cost.Device
	if k, ok := store.HostKey(lm.cpu.Target, "book.scale", scaleRev, shape); ok {
		keys, devs = append(keys, k), append(devs, host)
	}
	if g := lm.gpuTier(); hasCard && g != nil {
		if k, ok := g.TuneKey(0, "book.scale", scaleRev, shape); ok {
			keys, devs = append(keys, k), append(devs, card)
		}
	}
	return keys, devs
}

// priorScales gives b the scales the tune store holds of lm's devices.
func (lm *LoadedModel) priorScales(b *cost.Book) {
	keys, devs := lm.scaleKeys()
	for i, k := range keys {
		v, ok := lm.cpu.Tune.Entries().Load(k)
		var sc cost.Scale
		if ok && json.Unmarshal(v, &sc) == nil {
			b.Prior(devs[i], sc)
		}
	}
}

// keepScales saves b's scales of lm's devices in the tune store, where its
// observed steps reached a power of two: a few writes early, fewer as the
// scales settle.
func (lm *LoadedModel) keepScales(b *cost.Book) {
	if n := b.Observed(); n&(n-1) != 0 {
		return
	}
	keys, devs := lm.scaleKeys()
	scales := b.Scales()
	for i, k := range keys {
		sc, ok := scales[devs[i]]
		if !ok {
			continue
		}
		if v, err := json.Marshal(sc); err == nil {
			// A save that fails leaves the next run to observe the scale
			// again; nothing here waits on it.
			lm.cpu.Tune.Entries().Save(k, v)
		}
	}
}

// pricedDevices is the profiles lm's host and its card are priced with
// (Profiles): card is false where the model has no one card in the
// table, and the error names a host the table holds no profile of.
func (lm *LoadedModel) pricedDevices() (host, card cost.Device, hasCard bool, err error) {
	ps := lm.Profiles()
	if ps[0].Profile == nil {
		return host, card, false, fmt.Errorf("server: no profile of the host %q in the hardware table (%s)", ps[0].Hardware, cost.HardwareCommand)
	}
	host = ps[0].Profile.Device
	if len(ps) == 2 && ps[1].Profile != nil {
		card, hasCard = ps[1].Profile.Device, true
	}
	return host, card, hasCard, nil
}

// PlacementPrices is model id's price of one decode step at keys positions
// of history with its first k blocks on its card and the rest on the CPU,
// for k from 0 to every block (one price, k = 0, for a model with no
// card): element k is the first k's, the head on the card with every
// block. It forms nothing and takes microseconds a placement; FormPrices
// makes it the formed kernels' price, and every decode step the model
// runs alone refines it.
func (e *Engine) PlacementPrices(id string, keys int) ([]cost.Price, error) {
	lm, err := e.Model(id)
	if err != nil {
		return nil, err
	}
	b, err := lm.book()
	if err != nil {
		return nil, err
	}
	host, card, hasCard, err := lm.pricedDevices()
	if err != nil {
		return nil, err
	}
	s := composer.Step{Rows: 1, Page: 64, Keys: max(1, keys)}
	if !hasCard {
		return []cost.Price{b.Price(b.FirstOn(0, false, host, host), s)}, nil
	}
	return b.EveryK(host, card, s), nil
}

// FormPrices forms each of model id's parts on its host and its card at a
// decode step of keys positions and keeps their kernels' price
// (cost.Book.Form): the composer's work, seconds for a model, done once
// for a model and device. Later PlacementPrices read it.
func (e *Engine) FormPrices(id string, keys int) error {
	lm, err := e.Model(id)
	if err != nil {
		return err
	}
	b, err := lm.book()
	if err != nil {
		return err
	}
	host, card, hasCard, err := lm.pricedDevices()
	if err != nil {
		return err
	}
	devs := []cost.Device{host}
	if hasCard {
		devs = append(devs, card)
	}
	return b.Form(composer.Default(), composer.Step{Rows: 1, Page: 64, Keys: max(1, keys)}, devs...)
}

// observedTokens is the fewest tokens a generate decodes for its rate to
// be noted in the price book.
const observedTokens = 16

// observe notes in lm's price book that a generate decoded n tokens one at
// a time in decode, its history ending at pos: a step at the middle of
// the run took decode over n, on the placement lm's instance holds.
func (lm *LoadedModel) observe(n, pos int, decode time.Duration) {
	if n < observedTokens || decode <= 0 {
		return
	}
	b, err := lm.book()
	if err != nil {
		return
	}
	host, card, hasCard, err := lm.pricedDevices()
	if err != nil {
		return
	}
	var k int
	var head bool
	lm.inst.With(func(in *engine.Instance) { k, head = in.GPULayers(), in.HeadOnDevice() })
	if k > 0 && !hasCard {
		return
	}
	s := composer.Step{Rows: 1, Page: 64, Keys: max(1, pos-n/2)}
	b.Observe(b.FirstOn(k, head && k > 0, host, card), s, decode.Seconds()/float64(n))
	lm.keepScales(b)
}
