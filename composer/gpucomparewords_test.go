package composer_test

import (
	"fmt"
	"github.com/jitllm/jitllm/internal/testdevices"
	"math"
	"testing"

	"github.com/jitllm/jitllm/composer"
	"github.com/jitllm/jitllm/internal/testlock"
)

// TestComposedGPUCompareWords forms composer.CompareWordsGraph on every
// device backend at every shape the CPU gate takes
// (TestComposedCPUCompareWords), over the same words straddling 2^31: each
// output word is its compares' bits as u32 words order, exactly as the CPU
// device's, and the words past the result untouched. A u32 compared signed
// parts from it on every word across 2^31.
func TestComposedGPUCompareWords(t *testing.T) {
	testlock.GPU(t)
	devs := openDevices()
	if len(devs) == 0 {
		testdevices.NoCard(t, "no GPU backend on this host: the gate proved nothing")
	}
	const guard = 64
	for _, d := range devs {
		defer d.Close()
		t.Run(d.API(), func(t *testing.T) {
			r := composer.Default()
			dev := gpuDevice(d)
			ran, parted := 0, 0
			for _, sh := range composer.CompareWordsShapes() {
				rows, width := sh[0], sh[1]
				name := fmt.Sprintf("%d rows of %d words", rows, width)
				g := composer.CompareWordsGraph(width)
				_, codes, err := r.Form(composer.Request{Graph: g, Step: composer.Step{Rows: rows, Page: 64, Keys: 1}, Device: dev})
				if err != nil {
					t.Errorf("%s: %v", name, err)
					continue
				}
				op, err := compileLone(d, codes)
				if err != nil {
					t.Errorf("%s: %v", name, err)
					continue
				}
				xs := composer.CompareWordsInput(rows * width)
				in := make([]float32, len(xs))
				for i, w := range xs {
					in[i] = math.Float32frombits(w)
				}
				res, tail, err := op.run(in, len(xs), guard, nil)
				op.close()
				if err != nil {
					t.Errorf("%s: %v", name, err)
					continue
				}
				for i, v := range tail {
					if v != guardWord {
						t.Errorf("%s: the guard word %d past the result was written", name, i)
						break
					}
				}
				bad := 0
				for i, x := range xs {
					got, want := math.Float32bits(res[i]), composer.CompareWordsWant(x, composer.CompareUnsigned)
					if got != want {
						bad++
						if bad <= 4 {
							t.Errorf("%s: word %d, %#x: bits %09b, want %09b", name, i, x, got, want)
						}
					}
					if want != composer.CompareWordsWant(x, composer.CompareSigned) {
						parted++
					}
				}
				if bad > 0 {
					t.Errorf("%s: %d of %d words' compares out of order", name, bad, len(xs))
					continue
				}
				ran++
			}
			if n := len(composer.CompareWordsShapes()); ran != n {
				t.Fatalf("%d of %d shapes held", ran, n)
			}
			if parted == 0 {
				t.Fatal("the signed order agrees with every word: the gate cannot see a signed compare")
			}
			t.Logf("%d shapes held to the u32 order; %d words part from the signed order", ran, parted)
		})
	}
}
