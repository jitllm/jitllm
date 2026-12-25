package engine

import (
	"testing"

	"github.com/jitllm/jitllm/format/jlm"
	"github.com/jitllm/jitllm/internal/testmodels"
	"github.com/jitllm/jitllm/model"
)

// TestANGramTableIsReadByItsRows holds Model.BytesPerToken to what a token
// actually reads of an n-gram table: the table is a row lookup, never
// resident whole (jlm.RoleNGramTable), and a token gathers
// (NGram-1)*NGramHeadsPer of its rows.
//
// Counting it in full is not a rounding error. On Qwen4-35B-A3B the figure
// read 13.76 GiB a token for a model with about 3B active, of which 11.52 GiB
// was this one table -- and the roofline that `jitllm info` derives from it
// came out at 3.8 tok/s, BELOW a rate the engine measured at 8.04. A wall a
// measurement can walk through is worse than no wall, because RULE 1 asks
// every rate to be quoted as a fraction of one.
//
// The gate is the table against the rest: a token must read a small part of
// the table and all of the blocks, so BytesPerToken has to sit far below the
// spans' total and the gap has to be most of the table. Removing the
// RoleNGramTable arm in BytesPerToken puts the whole table back and fails
// the first check.
func TestANGramTableIsReadByItsRows(t *testing.T) {
	m, err := model.Open(jlmOf(t, testmodels.Path("synth-qwen4exp.gguf")))
	if err != nil {
		testmodels.Missing(t, "model not present: %v -- this gate proved nothing", err)
	}
	defer m.Close()
	cfg := m.Container.Config()
	if cfg == nil || cfg.NGram <= 1 {
		t.Fatalf("this fixture states no n-gram table (NGram=%v): the gate would hold nothing",
			cfg != nil && cfg.NGram > 1)
	}
	var table, row, spans uint64
	for i := range m.Container.Entries() {
		e := &m.Container.Entries()[i]
		qs, d, sc := m.Container.SpanLen(e)
		spans += qs + d + sc
		if e.Role == jlm.RoleNGramTable {
			table += qs + d + sc
			row = (qs + d + sc) / uint64(max(e.Rows(), 1))
		}
	}
	if table == 0 {
		t.Fatal("the container holds no n-gram table entry: the gate would hold nothing")
	}
	// An oracle over the same entries, written from what the ROLES document
	// rather than from BytesPerToken: a mixture reads NExpertUsed of NExpert
	// of a three-dimensional bank; the token embedding is one row, or the
	// whole plus a row when it is tied; the n-gram table is its gathered
	// rows. Equality is the gate.
	//
	// A bound on the total cannot isolate this arm on this fixture: the
	// mixture and embedding arms save about 64 MB where the whole n-gram
	// table is 262 KB, so any inequality is slack by two hundred times the
	// thing it is meant to catch. Equality is not: delete the n-gram arm in
	// model.BytesPerToken and the two differ by exactly table - row*rows.
	rows := (cfg.NGram - 1) * max(cfg.NGramHeadsPer, 1)
	var want uint64
	for i := range m.Container.Entries() {
		e := &m.Container.Entries()[i]
		qs, d, sc := m.Container.SpanLen(e)
		n := qs + d + sc
		if m.Cfg.MoE() && e.NDim == 3 {
			n = n / uint64(m.Cfg.NExpert) * uint64(m.Cfg.NExpertUsed)
		}
		switch e.Role {
		case jlm.RoleTokenEmbd:
			r := n / uint64(max(e.Rows(), 1))
			if m.Cfg.TiedEmbd {
				n += r
			} else {
				n = r
			}
		case jlm.RoleNGramTable:
			n = n / uint64(max(e.Rows(), 1)) * uint64(max(rows, 1))
		}
		want += n
	}
	per := m.BytesPerToken()
	t.Logf("n-gram table %d bytes of %d in spans, %d a row; a token gathers %d row(s); "+
		"BytesPerToken %d against the oracle's %d", table, spans, row, rows, per, want)
	if per != want {
		t.Errorf("a token reads %d bytes, the roles' own arithmetic says %d: a difference of %d, "+
			"against %d for the whole n-gram table less its %d gathered row(s)",
			per, want, int64(per)-int64(want), table, rows)
	}
	if per >= spans {
		t.Errorf("a token reads %d bytes of the %d the spans hold: the n-gram table is a row lookup "+
			"(%d bytes, %d row(s) a token) and is being counted whole", per, spans, table, rows)
	}
}
