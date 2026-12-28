package composer

import (
	"fmt"
	"math"
	"math/bits"
	"math/rand"
	"testing"

	"github.com/jitllm/jitllm/format/jlm"
	"github.com/jitllm/jitllm/format/layout"
	"github.com/jitllm/jitllm/format/quant"
	"github.com/jitllm/jitllm/graph"
	"github.com/jitllm/jitllm/internal/oracle"
)

// TestComposedCPUBytesReadEachRowsScale executes MXFP4's int8 matvec, whose
// rows keep their E8M0 exponents four to a word, at every row count from 1
// through a few vectors and at one and four tokens, behind a guard, held to
// the oracle: each kernel reads the exponents as bytes (ByteWords), one a
// row, so the rows of a vector loop read consecutive bytes. With each
// exponent word's bytes reversed, so every row reads another's, it must
// not be right.
func TestComposedCPUBytesReadEachRowsScale(t *testing.T) {
	gateComposedCPUBytesReadEachRowsScale(t, hostArm())
}

func gateComposedCPUBytesReadEachRowsScale(t *testing.T, cpuOn cpuArm) {
	const k = 256
	rng := rand.New(rand.NewSource(11))
	q, _ := layout.QuantOf(quant.MXFP4)
	jt, _ := jlm.TypeOf(quant.MXFP4)
	r := withCPUInt8()
	right, read := 0, 0
	for rows := 1; rows <= 33; rows++ {
		if rows > 18 && rows%8 != 1 && rows%8 != 7 {
			continue
		}
		w := cpuTestWeights(quant.MXFP4, q, rows, k, rng)
		qs, d, sc, err := layout.PackWeights(q, w, rows, k)
		if err != nil {
			t.Fatalf("%d rows: %v", rows, err)
		}
		for _, tokens := range []int{1, 4} {
			name := fmt.Sprintf("%d rows/%d tokens", rows, tokens)
			x := make([]float32, tokens*k)
			for i := range x {
				x[i] = float32(rng.NormFloat64())
			}
			want := make([]float32, tokens*rows)
			if err := oracle.MatMul(want, quant.MXFP4, w, int8Row(x, 32), tokens, rows, k); err != nil {
				t.Fatal(err)
			}
			req := Request{
				Graph:   graph.MatVec(jlm.RoleOutput, rows, k),
				Formats: map[jlm.Role]jlm.Type{jlm.RoleOutput: jt},
				Step:    Step{Rows: tokens, Page: 64, Keys: 1, ActWindow: 32},
				Device:  Device{Kind: DeviceCPU, Slots: 1, Lanes: 8, ISA: uint64(cpuOn.tg.Features().ISA()), ExactDiv: true},
			}
			_, codes, err := r.Form(req)
			if err != nil {
				t.Errorf("%s: %v", name, err)
				continue
			}
			if ks, err := r.formKernels(req); err == nil && readsBytes(ks) {
				read++
			}
			got, err := runCPU(cpuOn, codes, x, tokens*rows, [3][]uint32{qs, d, sc})
			if err != nil {
				t.Errorf("%s: %v", name, err)
				continue
			}
			if e := cpuNMSE(got, want); math.IsNaN(e) || !(e < 1e-9) {
				t.Errorf("%s: NMSE %.3e against the oracle", name, e)
				continue
			}
			right++
			if rows == 1 {
				continue
			}
			swapped := make([]uint32, len(d))
			for i, v := range d {
				swapped[i] = bits.ReverseBytes32(v)
			}
			bad, err := runCPU(cpuOn, codes, x, tokens*rows, [3][]uint32{qs, swapped, sc})
			if err != nil {
				t.Errorf("%s: the violation did not run: %v", name, err)
			} else if e := cpuNMSE(bad, want); !(e > 1e-6) {
				t.Errorf("%s: with each exponent word's bytes reversed the NMSE is %.3e: the gate cannot see a row reading another's scale", name, e)
			}
		}
	}
	t.Logf("%d right, %d read their exponents as bytes", right, read)
	if right == 0 {
		t.Fatal("no MXFP4 matvec formed and ran: this gate proved nothing")
	}
	if read == 0 {
		t.Fatal("no MXFP4 matvec read its exponents as bytes (ByteWords): the gate never ran that load")
	}
}

// readsBytes reports whether a kernel reads a buffer as bytes.
func readsBytes(ks []*Kernel) bool {
	for _, k := range ks {
		for _, b := range k.Bufs {
			if b.Byte {
				return true
			}
		}
	}
	return false
}
