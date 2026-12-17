package jlm

import (
	"strings"
	"testing"
)

// TestStatedRowGroupsRead holds a stated row grouping (TOpRowGroupSum,
// TOpRowGroupMean, TOpRowGroupSpread) to what the container may state: two
// values, no weights, a pool that states no row count, and a spread that
// states no group bound. An older reader refuses the codes by number.
func TestStatedRowGroupsRead(t *testing.T) {
	prog := func(op TowerOp) *Program { return &Program{NIn: 2, Ops: []TowerOp{op}, Out: 2} }
	for _, code := range []OpCode{TOpRowGroupSum, TOpRowGroupMean, TOpRowGroupSpread} {
		if err := prog(TowerOp{Code: code, In: []uint16{0, 1}}).valid("piece"); err != nil {
			t.Errorf("code %d: %v", code, err)
		}
		if code >= topCodes {
			t.Errorf("code %d is past the codes this build knows", code)
		}
	}
	for _, c := range []struct {
		name, want string
		op         TowerOp
	}{
		{"a pool into stated rows", "pools groups of at most", TowerOp{Code: TOpRowGroupSum, In: []uint16{0, 1}, Width: 3}},
		{"a pool bounded below zero", "pools groups of at most", TowerOp{Code: TOpRowGroupMean, In: []uint16{0, 1}, Span: -1}},
		{"a spread bounded at a group", "spreads groups of at most", TowerOp{Code: TOpRowGroupSpread, In: []uint16{0, 1}, Span: 4}},
		{"a pool of one value", "reads 1 values", TowerOp{Code: TOpRowGroupMean, In: []uint16{0}}},
		{"a pool binding a weight", "binds 1 weights", TowerOp{Code: TOpRowGroupSum, In: []uint16{0, 1}, Bind: []Role{RoleAttnNorm}}},
		{"a grouping over a grid", "states a grid", TowerOp{Code: TOpRowGroupSum, In: []uint16{0, 1}, GridW: 4}},
		{"a code past this build's", "does not know", TowerOp{Code: topCodes, In: []uint16{0, 1}}},
	} {
		if err := prog(c.op).valid("piece"); err == nil || !strings.Contains(err.Error(), c.want) {
			t.Errorf("%s: %v, want an error naming %q", c.name, err, c.want)
		}
	}
}
