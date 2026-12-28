package engine

import (
	"testing"

	"github.com/jitllm/jitllm/graph"
	"github.com/jitllm/jitllm/internal/testmodels"
	"github.com/jitllm/jitllm/model"
)

// TestAHybridsKVCountsOnlyTheLayersThatKeepOne holds Instance.KVBytesPerToken
// to what a position actually costs: a recurrent layer keeps no history, so a
// hybrid's figure is its attending layers' alone and is strictly under what
// every layer would give.
//
// The violation this exists for SHIPPED, and nothing caught it because
// KVBytesPerToken had no test at all while the figure users read was computed
// inline beside it. The memory line multiplied the KV width by every layer,
// which on a model whose every fourth layer attends reads four times high --
// 158 GiB printed where 39.5 GiB was real, telling a reader to size a machine
// for four times the history it needs.
//
// The hybrid arm is the one that matters; the dense arm is its control, where
// every layer keeps a history and the two figures must agree. A fixture that
// is not the kind its arm is for fails rather than passing quietly: a hybrid
// arm run on a dense model would hold nothing.
func TestAHybridsKVCountsOnlyTheLayersThatKeepOne(t *testing.T) {
	for _, tc := range []struct {
		name   string
		hybrid bool
	}{
		{"synth-granitehybrid.gguf", true},
		{"stories260K.gguf", false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			m, err := model.Open(jlmOf(t, testmodels.Path(tc.name)))
			if err != nil {
				t.Fatal(err)
			}
			defer m.Close()
			if m.Cfg.Hybrid() != tc.hybrid {
				t.Fatalf("%s reports hybrid=%v, and this arm is for hybrid=%v: it would hold nothing",
					tc.name, m.Cfg.Hybrid(), tc.hybrid)
			}
			st := testInstance(t, m, 64)
			defer st.Close()
			got := st.KVBytesPerToken()
			// Per element, as the cache actually holds it. The shipped
			// default on amd64 is the f16 cache, so an arithmetic that
			// assumes four bytes reads twice high on every model -- which is
			// the SECOND half of the shipped bug: the memory line assumed
			// four bytes AND counted every layer.
			wide := 0
			switch k := st.KVType(); k {
			case graph.KVF32:
				wide = 4
			case graph.KVF16, graph.KVBF16:
				wide = 2
			default:
				t.Fatalf("%s holds its history as %v, whose bytes an element this gate does not state: it "+
					"would otherwise compare against arithmetic of its own invention", tc.name, k)
			}
			every := m.Cfg.KVDim() * wide * 2 * int(m.Cfg.NLayer)
			if got <= 0 {
				t.Fatalf("%s costs %d bytes a position: nothing was counted and this gate held nothing", tc.name, got)
			}
			switch {
			case tc.hybrid:
				if got >= every {
					t.Errorf("%s keeps a history in only some of its %d layers, and counts %d bytes a position -- "+
						"the %d every layer would give: a recurrent layer keeps no history a position",
						tc.name, m.Cfg.NLayer, got, every)
				}
			default:
				if got != every {
					t.Errorf("%s keeps a history in every one of its %d layers at %v and counts %d bytes a "+
						"position, not the %d its width and format give over every layer",
						tc.name, m.Cfg.NLayer, st.KVType(), got, every)
				}
			}
			t.Logf("%s: hybrid=%v, %v, %d bytes a position over %d layers, against %d if every layer kept one",
				tc.name, m.Cfg.Hybrid(), st.KVType(), got, m.Cfg.NLayer, every)
		})
	}
}
