package composer_test

import (
	"encoding/binary"
	"fmt"
	"math"
	"slices"
	"testing"

	"github.com/jitllm/jitllm/backend"
	"github.com/jitllm/jitllm/composer"
	"github.com/jitllm/jitllm/composer/ir"
	"github.com/jitllm/jitllm/graph"
	"github.com/jitllm/jitllm/internal/testdevices"
	"github.com/jitllm/jitllm/internal/testlock"
)

// runGPUValues launches codes on d over values given by name, each followed
// by guard poisoned words, and returns every value's words, the guards
// included.
func runGPUValues(d backend.Device, codes []composer.Code, g *graph.Graph, in map[string][]uint32, sizes map[string]int, guard int) (map[string][]uint32, error) {
	var kerns []backend.Kernel
	var bufs []backend.Buf
	defer func() {
		for _, k := range kerns {
			k.Close()
		}
		for _, b := range bufs {
			b.Free()
		}
	}()
	alloc := func(words []uint32) (backend.Buf, error) {
		b, err := d.Alloc(max(4*len(words), 4))
		if err != nil {
			return nil, err
		}
		bufs = append(bufs, b)
		p := make([]byte, 4*len(words))
		for i, v := range words {
			binary.LittleEndian.PutUint32(p[4*i:], v)
		}
		return b, b.Write(p)
	}
	vals := map[string]backend.Buf{}
	own := map[composer.Operand]backend.Buf{}
	for _, c := range codes {
		if c.GPU == nil {
			return nil, fmt.Errorf("%s has no GPU code", c.Name)
		}
		if !c.Band.Runs(0) {
			continue
		}
		k, err := d.Compile(c.GPU)
		if err != nil {
			return nil, fmt.Errorf("compiling %s: %w", c.Name, err)
		}
		kerns = append(kerns, k)
		args := make([]backend.Buf, len(c.Binds))
		for i, bd := range c.Binds {
			o := bd.Operand
			switch {
			case o.Kind == composer.OperandValue:
				name := g.Values[o.Value].Name
				b, ok := vals[name]
				if !ok {
					words := poisoned(sizes[name] + guard)
					copy(words, in[name])
					if b, err = alloc(words); err != nil {
						return nil, err
					}
					vals[name] = b
				}
				args[i] = b
			case bd.Words != nil || o.Kind == composer.OperandScratch:
				b, ok := own[o]
				if !ok {
					words := bd.Words
					if words == nil {
						words = poisoned(int(max(bd.Bytes, 4) / 4))
					}
					if b, err = alloc(words); err != nil {
						return nil, err
					}
					own[o] = b
				}
				args[i] = b
			default:
				return nil, fmt.Errorf("%s binds %+v, which this gate does not provide", c.Name, o)
			}
		}
		if err := k.Launch(c.Groups, c.GPU.Group[0], args...); err != nil {
			return nil, fmt.Errorf("launching %s: %w", c.Name, err)
		}
	}
	out := map[string][]uint32{}
	for name, b := range vals {
		raw := make([]byte, 4*(sizes[name]+guard))
		if err := b.Read(raw); err != nil {
			return nil, err
		}
		words := make([]uint32, sizes[name]+guard)
		for i := range words {
			words[i] = binary.LittleEndian.Uint32(raw[4*i:])
		}
		out[name] = words
	}
	return out, nil
}

// displaced counts the formed loads that read past their index by a
// constant (an immediate offset).
func displaced(codes []composer.Code) int {
	n := 0
	for _, c := range codes {
		for _, o := range c.GPU.Ops {
			if o.Kind == ir.OpLoad && o.Imm != 0 {
				n++
			}
		}
	}
	return n
}

// TestComposedGPUIndexKeepsTheConstantItSubtractsFrom executes, on every
// card present, a row map reading a float at 1 - min(word, 1): an index
// never below zero, written as it is and as the sum (0 - min(word, 1)) + 1,
// whose x wraps for every word above zero. A card may add a load's
// immediate offset to an address wider than the index (PTX's 64 bits), so
// the constant may move into it only where x cannot wrap: the sum's form
// is held to take no immediate. Each row is held to the float its word
// picks, at row counts from one through several workgroups, with poisoned
// guard words after every value; the words are 0, 1 and up to 2^32-1.
func TestComposedGPUIndexKeepsTheConstantItSubtractsFrom(t *testing.T) {
	testlock.GPU(t)
	devs := openDevices()
	if len(devs) == 0 {
		testdevices.NoCard(t, "no GPU backend on this host")
	}
	const guard = 64
	fs := []float32{0.5, 1.5}
	pattern := []uint32{0, 1, 5, 0, 2, 0, math.MaxUint32, 1 << 31}
	for _, d := range devs {
		defer d.Close()
		t.Run(d.API(), func(t *testing.T) {
			dev := gpuDevice(d)
			ran := 0
			for _, rows := range []int{1, 3, 6, 37, 300, 1025} {
				for _, sum := range []bool{false, true} {
					codes, g, err := composer.IndexSubtractsFromAConstant(dev, rows, sum)
					if err != nil {
						t.Fatalf("%d rows: %v", rows, err)
					}
					if !slices.ContainsFunc(codes, func(c composer.Code) bool { return slices.Contains(c.Passes, "affine") }) {
						t.Fatalf("%d rows: no code took the affine pass: the gate does not reach its offsets", rows)
					}
					words := make([]uint32, rows)
					for i := range words {
						words[i] = pattern[i%len(pattern)]
					}
					got, err := runGPUValues(d, codes, g, map[string][]uint32{"w": words, "f": {math.Float32bits(fs[0]), math.Float32bits(fs[1])}},
						map[string]int{"w": rows, "f": 2, "o": rows}, guard)
					if err != nil {
						t.Fatalf("%d rows: %v", rows, err)
					}
					for name, n := range map[string]int{"w": rows, "f": 2, "o": rows} {
						for i, v := range got[name][n:] {
							if v != guardWord {
								t.Fatalf("%d rows: %s's guard word %d is %#x", rows, name, i, v)
							}
						}
					}
					for i, wi := range words {
						want := math.Float32bits(fs[0])
						if wi == 0 {
							want = math.Float32bits(fs[1])
						}
						if got["o"][i] != want {
							t.Fatalf("%d rows (sum %v, %d loads displaced): row %d of word %#x is %#x, want %#x", rows, sum, displaced(codes), i, wi, got["o"][i], want)
						}
					}
					if n := displaced(codes); sum && n != 0 {
						t.Errorf("%d rows: the sum's load took an immediate offset over an index that wraps (%d loads displaced)", rows, n)
					}
					ran++
				}
			}
			if ran == 0 {
				t.Fatal("no row count ran")
			}
		})
	}
}
