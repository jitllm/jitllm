package composer

import (
	"fmt"
	"runtime"
	"slices"
	"strings"
	"testing"

	"github.com/jitllm/jitllm/engine/device/cpu"
	"github.com/jitllm/jitllm/format/jlm"
	"github.com/jitllm/jitllm/format/quant"
	"github.com/jitllm/jitllm/graph"
)

// TestComposedCPUWeightReadsVectorize forms, for every packed type, the
// matvec and the expert matvec on each tier this host forms for (AVX2 and
// the SSE tier on amd64, arm64's), at one row and at a prompt chunk's
// rows, and fails where a kernel that reads the weight is left scalar:
// neither Vectorize nor Jam ran a loop across lanes (RowJam's rows alone
// are scalar code), or where a signed grid type's kernel negates its codes
// in its lanes rather than signing the input (Signs). A refused pass leaves
// a kernel that is right and many times slower, which no correctness gate
// sees.
func TestComposedCPUWeightReadsVectorize(t *testing.T) {
	arms := []struct {
		name string
		on   cpuArm
	}{{"host", hostArm()}}
	if runtime.GOARCH == "amd64" {
		arms = append(arms, struct {
			name string
			on   cpuArm
		}{"sse", cpuArm{tg: cpu.New(cpu.AtTier(cpu.TierSSE))}})
	}
	const k, rows, experts, picks = 2048, 512, 8, 2
	checked := 0
	var scalar []string
	for _, arm := range arms {
		for _, typ := range quant.PackedTypes() {
			jt, ok := jlm.TypeOf(typ)
			if !ok {
				continue
			}
			for _, expert := range []bool{false, true} {
				for _, at := range []int{1, nn512} {
					name := fmt.Sprintf("%s/%v/expert %v/%d rows", arm.name, typ, expert, at)
					req := vectorizeRequest(jt, expert, k, rows, experts, picks, at, cpuDevice(arm.on))
					_, codes, err := Default().Form(req)
					if err != nil {
						t.Errorf("%s: %v", name, err)
						continue
					}
					n := 0
					for _, c := range codes {
						if !readsTheWeight(c) {
							continue
						}
						n++
						if why := weightReadCriterion(typ)(c, at); why != "" {
							scalar = append(scalar, fmt.Sprintf("%s: %s %s (%s)", name, c.Name, why, strings.Join(c.Passes, ",")))
						}
					}
					if n == 0 {
						t.Errorf("%s: no kernel reads the weight", name)
					}
					checked += n
				}
			}
		}
	}
	for _, s := range scalar {
		t.Error(s)
	}
	t.Logf("%d weight-reading kernels, %d short of their type's criterion", checked, len(scalar))
	if checked == 0 {
		t.Fatal("no kernel read a weight: this gate proved nothing")
	}
}

// weightReadCriterion is what a weight-reading kernel of typ at step rows
// must have taken, as the reason it fails ("" where it passes): a type
// whose form needs more than lanes states its own.
func weightReadCriterion(typ quant.Type) func(c Code, rows int) string {
	jt, _ := jlm.TypeOf(typ)
	if l, ok := jlm.Layout(jt); ok && l.Grid != nil && l.Grid.Signs.Bits > 0 {
		return signsOnTheInput
	}
	return runsAcrossLanes
}

// signsOnTheInput fails a signed grid type's kernel that negates its codes
// a weight at a time, Jam's lanes or not: across lanes as words of bytes,
// the codes' signs are an add of bytes a word and the dot then takes their
// magnitudes apart again, where Signs makes them one byte sign of the input.
func signsOnTheInput(c Code, rows int) string {
	if why := runsAcrossLanes(c, rows); why != "" {
		return why
	}
	if !slices.Contains(c.Passes, "signs") {
		return "negates its codes a weight at a time"
	}
	return ""
}

// runsAcrossLanes fails a kernel neither Vectorize nor Jam ran across
// lanes: RowJam's rows alone are scalar code.
func runsAcrossLanes(c Code, rows int) string {
	if slices.Contains(c.Passes, "vectorize") || slices.Contains(c.Passes, "jam") {
		return ""
	}
	return "is scalar"
}

// nn512 is a prompt chunk's rows on the CPU (nn.MaxHostPrefillChunk).
const nn512 = 512

// vectorizeRequest is a matvec of a weight of jt, rows by k, or a mixture's
// expert matvec over experts such weights picking picks, at step rows.
func vectorizeRequest(jt jlm.Type, expert bool, k, rows, experts, picks, step int, dev Device) Request {
	if !expert {
		return Request{Graph: graph.MatVec(jlm.RoleOutput, rows, k), Formats: map[jlm.Role]jlm.Type{jlm.RoleOutput: jt},
			Step: Step{Rows: step, Page: 64, Keys: 1, ActWindow: 32}, Device: dev}
	}
	b := graph.New()
	x := b.In("x", picks*k)
	sel := b.In("sel", picks)
	b.G.Values[sel].Elem = graph.ElemU32
	w := []graph.Binding{{Role: jlm.RoleExpGateBank, K: k, Rows: rows, Sheets: experts}}
	y := b.Emit(graph.OpExpertMatVec, []graph.ValueID{x, sel}, []graph.Result{{Name: "y", Width: picks * rows}}, w, graph.Attrs{}, nil, nil)
	b.Out(y[0])
	return Request{Graph: b.G, Formats: map[jlm.Role]jlm.Type{jlm.RoleExpGateBank: jt},
		Step: Step{Rows: step, Page: 64, Keys: 1, ActWindow: 32}, Device: dev}
}

// readsTheWeight reports whether a code reads a weight's quants.
func readsTheWeight(c Code) bool {
	for _, a := range c.Args {
		if a.Operand.Kind == OperandWeight {
			return true
		}
	}
	return false
}
