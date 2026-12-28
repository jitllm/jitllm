package main

import (
	"fmt"
	"math"
	"sync"

	"github.com/jitllm/jitllm/convert/gguf"
	"github.com/jitllm/jitllm/format/quant"
)

// expertNorms is each expert's weight magnitude read from a GGUF: the root of
// the sum of the mean squares of its gate, up and down matrices (norms), or
// of its down matrix alone (down). It decodes every expert of the file, so it
// is for an offline study, not a converter.
func expertNorms(path string, m *model) (norms, down scores, err error) {
	f, err := gguf.Open(path)
	if err != nil {
		return nil, nil, err
	}
	defer f.Close()
	norms, down = make(scores, m.nBlocks), make(scores, m.nBlocks)
	for li := range norms {
		norms[li], down[li] = make([]float64, m.nExpert), make([]float64, m.nExpert)
	}
	var wg sync.WaitGroup
	errs := make(chan error, m.nBlocks)
	sem := make(chan struct{}, 24)
	for li := range m.nBlocks {
		wg.Add(1)
		sem <- struct{}{}
		go func() {
			defer wg.Done()
			defer func() { <-sem }()
			for _, name := range []string{"ffn_gate_exps.weight", "ffn_up_exps.weight", "ffn_down_exps.weight"} {
				t, ok := f.Layer(li, name)
				if !ok {
					if name == "ffn_gate_exps.weight" {
						return
					}
					errs <- fmt.Errorf("block %d has no %s", li, name)
					return
				}
				per := t.NBytes / uint64(m.nExpert)
				elems := t.Elems() / uint64(m.nExpert)
				buf := make([]float32, elems)
				src := f.Bytes(t)
				for e := range m.nExpert {
					if err := quant.Dequant32(t.Type, src[uint64(e)*per:uint64(e+1)*per], buf); err != nil {
						errs <- err
						return
					}
					var ss float64
					for _, x := range buf {
						ss += float64(x) * float64(x)
					}
					ms := ss / float64(len(buf))
					norms[li][e] += ms
					if name == "ffn_down_exps.weight" {
						down[li][e] = math.Sqrt(ms)
					}
				}
			}
			for e := range norms[li] {
				norms[li][e] = math.Sqrt(norms[li][e])
			}
		}()
	}
	wg.Wait()
	close(errs)
	if err := <-errs; err != nil {
		return nil, nil, err
	}
	return norms, down, nil
}
