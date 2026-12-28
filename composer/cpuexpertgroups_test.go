package composer

import (
	"fmt"
	"math"
	"math/rand"
	"slices"
	"strings"
	"testing"
	"unsafe"

	"github.com/jitllm/jitllm/format/jlm"
	"github.com/jitllm/jitllm/format/layout"
	"github.com/jitllm/jitllm/format/quant"
	"github.com/jitllm/jitllm/graph"
	"github.com/jitllm/jitllm/internal/oracle"
)

// TestComposedCPUExpertsGroupedByExpert executes the expert matvec of a
// step of rows on the CPU, the pairs grouped by expert (expertGroupedInt8),
// at ragged weight rows, picks and call rows below the step's, behind a
// guard, held to the oracle: each kernel that reads the bank runs over the
// grouped rows, jammed (RowJam) where a tile divides the weight's rows, and
// the rows of a unit read one sheet; on a data cache whose sets repeat at
// the weight's row stride, none is jammed. With
// the bank's words moved by one, or one pick of the first row changed, it
// must not be right.
func TestComposedCPUExpertsGroupedByExpert(t *testing.T) {
	gateComposedCPUExpertsGroupedByExpert(t, hostArm())
}

func gateComposedCPUExpertsGroupedByExpert(t *testing.T, cpuOn cpuArm) {
	const K = 256
	rng := rand.New(rand.NewSource(17))
	ran, grouped, fitted, unjammed := 0, 0, 0, 0
	for _, sh := range []struct{ E, P, R, rows int }{{4, 2, 16, 13}, {8, 3, 24, 64}, {4, 1, 24, 9}, {8, 2, 32, 128}, {8, 6, 20, 64}} {
		for _, typ := range []quant.Type{quant.Q4_K, quant.Q8_0, quant.MXFP4, quant.IQ4_XS, quant.Q4_0} {
			q, _ := layout.QuantOf(typ)
			jt, _ := jlm.TypeOf(typ)
			E, P, R, rows := sh.E, sh.P, sh.R, sh.rows
			sheets := make([][]byte, E)
			var bank [3][]uint32
			for e := range sheets {
				sheets[e] = cpuTestWeights(typ, q, rows, K, rng)
				qs, d, sc, err := layout.PackWeights(q, sheets[e], rows, K)
				if err != nil {
					t.Fatal(err)
				}
				for i, p := range [3][]uint32{qs, d, sc} {
					bank[i] = append(bank[i], p...)
				}
			}
			for i := range bank {
				if len(bank[i]) == 0 {
					bank[i] = []uint32{0}
				}
			}
			b := graph.New()
			x := b.In("x", P*K)
			sel := b.In("sel", P)
			b.G.Values[sel].Elem = graph.ElemU32
			w := []graph.Binding{{Role: jlm.RoleExpGateBank, K: K, Rows: rows, Sheets: E}}
			y := b.Emit(graph.OpExpertMatVec, []graph.ValueID{x, sel}, []graph.Result{{Name: "y", Width: P * rows}}, w, graph.Attrs{}, nil, nil)
			b.Out(y[0])
			req := Request{Graph: b.G, Formats: map[jlm.Role]jlm.Type{jlm.RoleExpGateBank: jt},
				Step: Step{Rows: R, Page: 64, Keys: 1, ActWindow: 32}, Device: cpuDevice(cpuOn)}
			_, codes, err := Default().Form(req)
			if err != nil {
				t.Errorf("%v %+v: %v", typ, sh, err)
				continue
			}
			jammed := false
			for _, c := range codes {
				for _, bd := range c.Binds {
					if bd.Writes && (strings.HasSuffix(bd.Operand.Name, ".gdot") || strings.HasSuffix(bd.Operand.Name, ".grouped")) && slices.Contains(c.Passes, "rowjam") {
						jammed = true
					}
				}
			}
			// A weight of rows no tile divides is read whole by each call,
			// which no jam shares (Workers).
			if !jammed && rows%64 == 0 {
				t.Errorf("%v %+v: no kernel over the grouped rows was jammed", typ, sh)
				for _, c := range codes {
					t.Logf("  %s %v", c.Name, c.Passes)
				}
				continue
			}
			if jammed {
				grouped++
			}
			// Formed for a thread's instruction cache just below the largest
			// grouped kernel, and for one no kernel fits: no grouped kernel
			// is past it, and the second forms every row's pairs per row.
			forms := []groupedForm{{"", codes}}
			most := 0
			for _, c := range codes {
				if c.RowsAt != nil {
					most = max(most, len(c.CPU))
				}
			}
			for _, budget := range []int{most - 1, 1} {
				fq := req
				fq.Device.Code = budget
				_, fc, err := Default().Form(fq)
				if err != nil {
					t.Errorf("%v %+v at %d bytes of code: %v", typ, sh, budget, err)
					continue
				}
				still := false
				for _, c := range fc {
					if c.RowsAt == nil {
						continue
					}
					still = true
					if len(c.CPU) > budget {
						t.Errorf("%v %+v: %s is %d bytes of code, past the %d the cache holds", typ, sh, c.Name, len(c.CPU), budget)
					}
				}
				switch {
				case budget == 1 && still:
					t.Errorf("%v %+v: a cache no kernel fits still grouped the pairs", typ, sh)
				case budget > 1 && still:
					fitted++
				}
				forms = append(forms, groupedForm{fmt.Sprintf("/code %d", budget), fc})
			}
			// Formed for a data cache whose set the weight's rows are a
			// multiple of apart: no grouped kernel is jammed, and the form
			// still runs right.
			if jammed {
				aq := req
				aq.Device.DataSet, aq.Device.DataWays = rows*4, 8
				_, ac, err := Default().Form(aq)
				if err != nil {
					t.Errorf("%v %+v at a data set of %d bytes: %v", typ, sh, rows*4, err)
					continue
				}
				for _, c := range ac {
					for _, bd := range c.Binds {
						if bd.Writes && (strings.HasSuffix(bd.Operand.Name, ".gdot") || strings.HasSuffix(bd.Operand.Name, ".grouped")) && slices.Contains(c.Passes, "rowjam") {
							t.Errorf("%v %+v: %s jams rows %d bytes apart in a data cache whose sets repeat every %d", typ, sh, c.Name, rows*4, rows*4)
						}
					}
				}
				unjammed++
				forms = append(forms, groupedForm{fmt.Sprintf("/data set %d", rows*4), ac})
			}
			for _, f := range forms {
				codes := f.codes
				for _, k := range []int{R, R - 3, 5, 1} {
					name := fmt.Sprintf("%v/%d experts/%d picks/%d rows/%d of %d step rows%s", typ, E, P, rows, k, R, f.name)
					xs := make([]float32, R*P*K)
					for i := range xs {
						xs[i] = float32(rng.NormFloat64())
					}
					sels := make([]uint32, R*P)
					for i := range sels {
						sels[i] = uint32(rng.Intn(E - 1))
					}
					ref := int8Row(xs, 32)
					want := make([]float32, k*P*rows)
					for at := range k * P {
						if err := oracle.MatVec(want[at*rows:(at+1)*rows], typ, sheets[sels[at]], ref[at*K:(at+1)*K], rows, K); err != nil {
							t.Fatal(err)
						}
					}
					run := func(planes [3][]uint32, sels []uint32) []float32 {
						out := make([]uint32, R*P*rows+16)
						nan := math.Float32bits(float32(math.NaN()))
						for i := range out {
							out[i] = nan
						}
						_, err := runCPUBound(cpuOn, codes, xs, 1, planes, nil, func(o Operand) []uint32 {
							switch {
							case o.Kind == OperandValue && o.Value == sel:
								return sels
							case o.Kind == OperandValue && o.Value == y[0]:
								return out
							case o.Kind == OperandTable && o.Name == TableCall.op().Name:
								return []uint32{uint32(k)}
							}
							return nil
						})
						if err != nil {
							t.Fatalf("%s: %v", name, err)
						}
						for i, v := range out[R*P*rows:] {
							if v != nan {
								t.Fatalf("%s: the kernels wrote past the output's end, at element %d", name, i)
							}
						}
						return unsafe.Slice((*float32)(unsafe.Pointer(&out[0])), k*P*rows)
					}
					got := run(bank, sels)
					if e := cpuNMSE(got, want); math.IsNaN(e) || !(e < 1e-9) {
						t.Errorf("%s: NMSE %.3e against the oracle", name, e)
						continue
					}
					ran++
					moved := bank
					moved[0] = append(bank[0][1:len(bank[0]):len(bank[0])], bank[0][0])
					if e := cpuNMSE(run(moved, sels), want); !(e > 1e-6) {
						t.Errorf("%s: with the bank's words moved by one the NMSE is %.3e", name, e)
					}
					other := slices.Clone(sels)
					other[0] = uint32(E - 1)
					bad := run(bank, other)
					if e := cpuNMSE(bad[:rows], want[:rows]); !(e > 1e-6) {
						t.Errorf("%s: with the first row's first pick another expert its outputs are %.3e from the oracle's", name, e)
					}
				}
			}
		}
	}
	t.Logf("%d forms grouped and jammed, %d still grouped below their largest kernel's code, %d unjammed on an aliasing data cache, %d runs right", grouped, fitted, unjammed, ran)
	if ran == 0 || grouped == 0 || fitted == 0 || unjammed == 0 {
		t.Fatal("no grouped expert matvec formed, fitted and ran: this gate proved nothing")
	}
}

// groupedForm is a form's codes, named by what it was formed for.
type groupedForm struct {
	name  string
	codes []Code
}
