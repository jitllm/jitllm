package composer

import (
	"slices"
	"testing"

	"github.com/jitllm/jitllm/format/jlm"
	"github.com/jitllm/jitllm/graph"
)

// TestRowJamSharesTheWeight forms a projection and a mixture's projection
// at a prompt's rows on the CPU. The projection's rows share its weight, and
// RowJam runs several of them a call; each row of the mixture reads the
// sheet its selection names, so a unit of its rows would read as many
// sheets apart as it holds rows, and RowJam leaves it a row a call.
func TestRowJamSharesTheWeight(t *testing.T) {
	const K, P, N, E, R = 256, 8, 512, 16, 64
	b := graph.New()
	x := b.In("x", K)
	b.Out(b.MatVec(x, jlm.RoleAttnQ, N))
	h := b.In("h", P*K)
	sel := b.In("sel", P)
	b.G.Values[sel].Elem = graph.ElemU32
	b.Out(b.Emit(graph.OpExpertMatVec, []graph.ValueID{h, sel}, []graph.Result{{Name: "y", Width: P * N}},
		[]graph.Binding{{Role: jlm.RoleExpDownBank, K: K, Rows: N, Sheets: E}}, graph.Attrs{}, nil, nil)[0])
	req := Request{Graph: b.G, Formats: map[jlm.Role]jlm.Type{jlm.RoleAttnQ: jlm.TypeQ4S, jlm.RoleExpDownBank: jlm.TypeQ4S},
		Step: Step{Rows: R, Page: 64, Keys: 1, ActWindow: 32}, Device: cpuDevice(hostArm())}
	ks, _, err := Default().FormKernels(req)
	if err != nil {
		t.Fatal(err)
	}
	jams := map[jlm.Role][]int{}
	for _, k := range ks {
		for _, bf := range k.Bufs {
			if r := bf.Operand.Role; bf.Operand.Kind == OperandWeight && !slices.Contains(jams[r], k.Jam) {
				jams[r] = append(jams[r], k.Jam)
			}
		}
	}
	if len(jams[jlm.RoleAttnQ]) == 0 || slices.Max(jams[jlm.RoleAttnQ]) < 2 {
		t.Fatalf("the projection's kernels run %v rows a call: RowJam never ran, so the gate cannot see it", jams[jlm.RoleAttnQ])
	}
	if len(jams[jlm.RoleExpDownBank]) == 0 || slices.Max(jams[jlm.RoleExpDownBank]) > 1 {
		t.Fatalf("the mixture's kernels run %v rows a call, each row reading a sheet of its own", jams[jlm.RoleExpDownBank])
	}
	t.Logf("rows a call: the projection %v, the mixture %v", jams[jlm.RoleAttnQ], jams[jlm.RoleExpDownBank])
}
