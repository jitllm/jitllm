package engine

import (
	"encoding/json"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/jitllm/jitllm/model"

	"github.com/jitllm/jitllm/convert"
	"github.com/jitllm/jitllm/format/jlm"
	"github.com/jitllm/jitllm/graph"
	"github.com/jitllm/jitllm/internal/testmodels"
)

// TestSafetensorsQ8MatchTransformers is TestSafetensorsMatchTransformers with
// convert.WithQ8: the same goldens, the same fixed ids, a bound for Q8_0
// instead of for float, and a check that the matrices really were quantized
// (a WithQ8 that quantized nothing would pass the float gate's bound too).
func TestSafetensorsQ8MatchTransformers(t *testing.T) {
	golds := testmodels.RefGlob(t, "testdata/golden/hf/*.json")
	if len(golds) == 0 {
		t.Fatal("no goldens -- run scripts/hfgold.py; this gate proved nothing")
	}
	var large []string
	for _, g := range golds {
		name := strings.TrimSuffix(filepath.Base(g), ".json")
		if hfGoldLarge(g) {
			large = append(large, name)
			continue
		}
		t.Run(name, func(t *testing.T) {
			dir := testmodels.Path(name)
			if _, err := os.Stat(filepath.Join(dir, "config.json")); err != nil {
				testmodels.Missing(t, "MODEL MISSING: %s (set JITLLM_MODELS to the model directory) -- this gate proved nothing", dir)
			}
			b, err := os.ReadFile(g)
			if err != nil {
				t.Fatal(err)
			}
			var gold struct {
				IDs []int32 `json:"ids"`
				Pos []struct {
					Head []float64 `json:"head"`
				} `json:"pos"`
			}
			if err := json.Unmarshal(b, &gold); err != nil {
				t.Fatal(err)
			}
			dst := filepath.Join(t.TempDir(), name+jlm.Ext)
			if _, err := convert.FromSafetensors(dir, dst, jlm.Fingerprint{Host: "test"}, convert.WithTextOnly(), convert.WithQ8()); err != nil {
				t.Fatalf("convert %s: %v", dir, err)
			}
			values := readAsValues(t, dst)
			f, err := jlm.Open(dst)
			if err != nil {
				t.Fatal(err)
			}
			q8, float := 0, 0
			for _, e := range f.Entries() {
				asValues := e.Block != jlm.DenseBlock && values[pageRole{int(e.Block), e.Role}]
				switch {
				case e.Type == jlm.TypeQ8 && asValues:
					t.Errorf("%v of page %d is Q8_0, and an op other than a matrix product reads it as its values", e.Role, e.Block)
				case e.Type == jlm.TypeQ8:
					q8++
				case jlm.Verbatim(e.Type) && e.NDim >= 2 && e.Dims[0]%32 == 0 && e.Role != jlm.RoleRouter && e.Role != jlm.RoleShRouter && !asValues:
					float++
				}
			}
			f.Close()
			if q8 == 0 && float == 0 {
				t.Skipf("no matrix here has k a multiple of 32, so there is nothing to quantize -- this gate proved nothing")
			}
			if q8 == 0 || float != 0 {
				t.Fatalf("WithQ8 left %d quantizable matrices float and quantized %d", float, q8)
			}
			// A position over the bound is excused only where some mixture
			// block chose other experts than the float container did, there or
			// at a position before it, whose rows it attends to: a top-k is the
			// one discontinuity a rounding may legitimately cross.
			q8Logits, q8Sel := runTraced(t, dst, gold.IDs)
			var fSel [][]string
			worst, over := 0.0, 0
			for p := range gold.IDs {
				var num, den float64
				for i, w := range gold.Pos[p].Head {
					d := float64(q8Logits[p][i]) - w
					num, den = num+d*d, den+w*w
				}
				nmse := num / den
				if math.IsNaN(nmse) || math.IsInf(nmse, 0) {
					t.Fatalf("pos %d: NMSE %v", p, nmse)
				}
				worst = max(worst, nmse)
				if nmse <= hfQ8NMSE {
					continue
				}
				over++
				if fSel == nil {
					fdst := filepath.Join(t.TempDir(), name+"-float"+jlm.Ext)
					if _, err := convert.FromSafetensors(dir, fdst, jlm.Fingerprint{Host: "test"}, convert.WithTextOnly()); err != nil {
						t.Fatalf("convert %s: %v", dir, err)
					}
					_, fSel = runTraced(t, fdst, gold.IDs)
				}
				flipped := ""
				for at := p; at >= 0 && flipped == ""; at-- {
					for l := range q8Sel[at] {
						if q8Sel[at][l] != fSel[at][l] {
							flipped += fmt.Sprintf(" pos %d block %d float %s, Q8 %s;", at, l, fSel[at][l], q8Sel[at][l])
						}
					}
				}
				if flipped == "" {
					t.Errorf("pos %d: NMSE %.3e against transformers (bound %.0e), and every mixture "+
						"block chose the float container's experts there and at every position before it, "+
						"so it is not a top-k flip", p, nmse, hfQ8NMSE)
					continue
				}
				t.Logf("pos %d: NMSE %.3e against transformers (bound %.0e), a top-k flip:%s",
					p, nmse, hfQ8NMSE, flipped)
			}
			t.Logf("%d matrices Q8_0, %d positions, worst NMSE %.2e, %d over the bound", q8, len(gold.IDs), worst, over)
		})
	}
	if len(large) > 0 {
		t.Logf("over 2 GiB, not swept (JITLLM_SLOW=1 admits them): %s", strings.Join(large, ", "))
	}
}

// runTraced decodes ids one at a time on the container at path, returning
// every position's logits and, per block, the experts its router selected
// ("" for a block with no mixture).
func runTraced(t *testing.T, path string, ids []int32) ([][]float32, [][]string) {
	t.Helper()
	instOpts := []Option{WithKVF16(false)}
	m, err := model.Open(path)
	if err != nil {
		t.Fatal(err)
	}
	defer m.Close()
	st := testInstance(t, m, len(ids)+1, instOpts...)
	defer st.Close()
	var logits [][]float32
	var sels [][]string
	for _, id := range ids {
		sel := make([]string, m.Cfg.NLayer)
		st.Trace(func(l int, n string, v []float32) {
			if n == "moe_topk" {
				sel[l] = fmt.Sprint(v)
			}
		})
		lg, err := st.Forward(id)
		st.Trace(nil)
		if err != nil {
			t.Fatal(err)
		}
		logits = append(logits, append([]float32(nil), lg...))
		sels = append(sels, sel)
	}
	return logits, sels
}

// hfQ8NMSE is measured: clean arms 4.4e-07 to 9.3e-03 (the random fixtures
// amplify rounding), while a stored scale 1.27x its codes reads 0.11 to 1.24.
// It catches a wrong layout, type or scale, not a rounding mode, and each of
// those moves every position. A mixture's top-k is discontinuous, so a
// position whose selection the rounding flipped is excused, and only that one:
// synth-glm4moe-hf's position 7 reads 1.47e-01 against 1.1e-03..3.1e-03
// elsewhere because block 2 picks experts [5 2] where the float path picks
// [5 0] -- expert 0's selection score (sigmoid plus bias) led expert 2's by
// 0.0298 in float and trails it by 0.0021 in Q8_0.
const hfQ8NMSE = 5e-2

type pageRole struct {
	page int
	role jlm.Role
}

// readAsValues is, by page and role, the block tensors the container at
// path binds to an op other than a matrix product.
func readAsValues(t *testing.T, path string) map[pageRole]bool {
	m, err := model.Open(path)
	if err != nil {
		t.Fatal(err)
	}
	defer m.Close()
	c, comp := m.Container.Config(), m.Composing()
	values := map[pageRole]bool{}
	for li := range c.Blocks.Of {
		g := comp.BlockGraph(li)
		if g == nil {
			t.Fatalf("block %d states no graph", li)
		}
		for _, o := range g.Ops {
			if o.Kind == graph.OpMatVec || o.Kind == graph.OpExpertMatVec {
				continue
			}
			for _, w := range o.Weight {
				values[pageRole{c.PageOf(li), w.Role}] = true
			}
		}
	}
	return values
}
